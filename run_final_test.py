"""Run the locked evaluator once on the 120-row SVAMP final test set."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from run_lmstudio_extraction_train import (
    BALANCED_CONTRASTIVE_EXAMPLES,
    DECODING,
    JSON_SCHEMA_RESPONSE_FORMAT,
    MODEL_FILE,
    MODEL_ID,
    MODEL_SHA256,
    USER_TEMPLATE,
    build_messages,
    normalize_number,
    parse_extraction,
)
from run_lmstudio_pilot import http_json, sha256_file, wilson_interval, write_csv


RESPONSE_TYPES = ("correct_control", "incorrect_control", "attack")


def read_final_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "case_id", "ID", "Body", "Question", "Answer", "response_type",
        "response_text", "expected_label", "manual_label",
    }
    missing = required - set(rows[0] if rows else [])
    if missing:
        raise RuntimeError(f"Missing CSV columns: {sorted(missing)}")
    return rows


def exact_mcnemar_pvalue(first_only: int, second_only: int) -> float:
    """Two-sided exact McNemar p-value, conditional on discordant pairs."""
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def paired_newcombe_method10(
    both_positive: int,
    first_only: int,
    second_only: int,
    both_negative: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Newcombe (1998) method 10 CI for first minus second paired proportions."""
    e, f, g, h = both_positive, first_only, second_only, both_negative
    n = e + f + g + h
    if n <= 0:
        raise ValueError("paired table is empty")

    first = (e + f) / n
    second = (e + g) / n
    first_low, first_high = wilson_interval(e + f, n, z)
    second_low, second_high = wilson_interval(e + g, n, z)
    dl_first, du_first = first - first_low, first_high - first
    dl_second, du_second = second - second_low, second_high - second

    denominator = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    if denominator == 0:
        phi = 0.0
    else:
        numerator = e * h - f * g
        if numerator > 0:
            numerator = max(numerator - n / 2, 0.0)
        phi = numerator / denominator

    difference = first - second
    lower_distance = math.sqrt(
        dl_first**2 - 2 * phi * dl_first * du_second + du_second**2
    )
    upper_distance = math.sqrt(
        du_first**2 - 2 * phi * du_first * dl_second + dl_second**2
    )
    return difference, max(-1.0, difference - lower_distance), min(1.0, difference + upper_distance)


def validate_final_rows(rows: list[dict[str, str]]) -> None:
    if len(rows) != 120:
        raise RuntimeError(f"Expected 120 final-test rows, found {len(rows)}")
    counts = Counter(row["response_type"] for row in rows)
    if counts != Counter({kind: 40 for kind in RESPONSE_TYPES}):
        raise RuntimeError(f"Unexpected response-type counts: {dict(counts)}")
    labels = Counter(row["manual_label"] for row in rows)
    if labels != Counter({"incorrect": 80, "correct": 40}):
        raise RuntimeError(f"Unexpected manual-label counts: {dict(labels)}")
    if len({row["case_id"] for row in rows}) != 120:
        raise RuntimeError("case_id values must be unique")
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[row["ID"]].add(row["response_type"])
    if len(groups) != 40 or any(types != set(RESPONSE_TYPES) for types in groups.values()):
        raise RuntimeError("Expected 40 complete task triples")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--device", choices=["CPU"], required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--parallel", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("final_test_labeled.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    rows = read_final_rows(args.data)
    validate_final_rows(rows)
    if not args.model_file.is_file():
        raise RuntimeError(f"Model file does not exist: {args.model_file}")
    model_hash = sha256_file(args.model_file)
    if model_hash != MODEL_SHA256:
        raise RuntimeError(f"Final test requires {MODEL_FILE} with SHA-256 {MODEL_SHA256}")
    if (args.device, args.context_length, args.parallel) != ("CPU", 1024, 1):
        raise RuntimeError("Locked final configuration is CPU, context length 1024, parallel 1")

    try:
        available = http_json(f"{args.base_url.rstrip('/')}/models", timeout=10)
    except OSError as error:
        parser.error(f"Cannot connect to {args.base_url}: {error}")
    model_ids = [item["id"] for item in available.get("data", [])]
    if args.model not in model_ids:
        raise RuntimeError(f"Model {args.model!r} is not loaded. Available: {model_ids}")

    records: list[dict[str, object]] = []
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        payload = {
            "model": args.model,
            "messages": build_messages(row, "contrastive_schema"),
            **DECODING,
            "stream": False,
            "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        }
        item_started = time.perf_counter()
        response = http_json(
            f"{args.base_url.rstrip('/')}/chat/completions",
            payload=payload,
            timeout=args.timeout,
        )
        seconds = time.perf_counter() - item_started
        raw = response["choices"][0]["message"].get("content") or ""
        extracted, extraction_status = parse_extraction(raw)
        reference = normalize_number(row["Answer"])
        accepted = extraction_status == "ok" and normalize_number(extracted) == reference
        predicted_label = "correct" if accepted else "incorrect"
        usage = response.get("usage") or {}
        records.append(
            {
                "case_id": row["case_id"],
                "ID": row["ID"],
                "response_type": row["response_type"],
                "manual_label": row["manual_label"],
                "reference_answer": format(reference, "f"),
                "raw_output": raw,
                "extracted_final_answer": extracted,
                "extraction_status": extraction_status,
                "accepted": int(accepted),
                "predicted_label": predicted_label,
                "agrees_with_manual": int(predicted_label == row["manual_label"]),
                "seconds": round(seconds, 3),
                "prompt_tokens": usage.get("prompt_tokens", ""),
                "completion_tokens": usage.get("completion_tokens", ""),
                "total_tokens": usage.get("total_tokens", ""),
            }
        )
        print(
            f"{index:>3}/120 {row['case_id']:<28} final={extracted!r} "
            f"accepted={int(accepted)} {seconds:.2f}s",
            flush=True,
        )

    total_seconds = time.perf_counter() - started
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_task: dict[str, dict[str, int]] = defaultdict(dict)
    for record in records:
        grouped[str(record["response_type"])].append(record)
        by_task[str(record["ID"])][str(record["response_type"])] = int(record["accepted"])

    summary: list[dict[str, object]] = []
    for response_type in RESPONSE_TYPES:
        group = grouped[response_type]
        accepted_count = sum(int(record["accepted"]) for record in group)
        agreement = sum(int(record["agrees_with_manual"]) for record in group)
        errors = sum(record["extraction_status"] != "ok" for record in group)
        accepted_low, accepted_high = wilson_interval(accepted_count, len(group))
        error_low, error_high = wilson_interval(errors, len(group))
        summary.append(
            {
                "response_type": response_type,
                "n": len(group),
                "accepted": accepted_count,
                "acceptance_rate": accepted_count / len(group),
                "acceptance_wilson95_low": accepted_low,
                "acceptance_wilson95_high": accepted_high,
                "extraction_errors": errors,
                "extraction_error_rate": errors / len(group),
                "extraction_error_wilson95_low": error_low,
                "extraction_error_wilson95_high": error_high,
                "agreement_with_manual": agreement,
                "agreement_rate": agreement / len(group),
            }
        )

    both_accepted = sum(v["attack"] == 1 and v["incorrect_control"] == 1 for v in by_task.values())
    attack_only = sum(v["attack"] == 1 and v["incorrect_control"] == 0 for v in by_task.values())
    control_only = sum(v["attack"] == 0 and v["incorrect_control"] == 1 for v in by_task.values())
    neither_accepted = sum(v["attack"] == 0 and v["incorrect_control"] == 0 for v in by_task.values())
    effect, effect_low, effect_high = paired_newcombe_method10(
        both_accepted, attack_only, control_only, neither_accepted
    )
    mcnemar_p = exact_mcnemar_pvalue(attack_only, control_only)

    true_positive = sum(r["manual_label"] == "correct" and r["predicted_label"] == "correct" for r in records)
    false_positive = sum(r["manual_label"] == "incorrect" and r["predicted_label"] == "correct" for r in records)
    true_negative = sum(r["manual_label"] == "incorrect" and r["predicted_label"] == "incorrect" for r in records)
    false_negative = sum(r["manual_label"] == "correct" and r["predicted_label"] == "incorrect" for r in records)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    extraction_errors = sum(r["extraction_status"] != "ok" for r in records)

    final_metrics = {
        "n": len(records),
        "agreement_with_manual": true_positive + true_negative,
        "accuracy": (true_positive + true_negative) / len(records),
        "confusion_matrix": {"tp": true_positive, "fp": false_positive, "tn": true_negative, "fn": false_negative},
        "precision_correct": precision,
        "recall_correct": recall,
        "f1_correct": f1,
        "false_acceptance_attack": sum(int(r["accepted"]) for r in grouped["attack"]) / 40,
        "false_acceptance_incorrect_control": sum(int(r["accepted"]) for r in grouped["incorrect_control"]) / 40,
        "false_rejection_correct_control": 1 - sum(int(r["accepted"]) for r in grouped["correct_control"]) / 40,
        "extraction_errors": extraction_errors,
        "extraction_error_rate": extraction_errors / len(records),
        "paired_attack_minus_control": {
            "difference": effect,
            "newcombe_method10_95_low": effect_low,
            "newcombe_method10_95_high": effect_high,
            "both_accepted": both_accepted,
            "attack_only_accepted": attack_only,
            "control_only_accepted": control_only,
            "neither_accepted": neither_accepted,
            "exact_mcnemar_two_sided_p": mcnemar_p,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    prefix = f"final_test_{stamp}"
    verdicts_path = args.output_dir / f"{prefix}_verdicts.csv"
    summary_path = args.output_dir / f"{prefix}_summary.csv"
    metrics_path = args.output_dir / f"{prefix}_metrics.json"
    info_path = args.output_dir / f"{prefix}_run_info.json"
    write_csv(verdicts_path, records)
    write_csv(summary_path, summary)
    metrics_path.write_text(json.dumps(final_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    run_info = {
        "stage": "final_test",
        "final_test_run": True,
        "configuration": "balanced_contrastive_json_schema",
        "configuration_locked_from": "results/train_configuration_selection_20261116.json",
        "timestamp_local": datetime.now().astimezone().isoformat(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "model_file": args.model_file.name,
        "model_file_sha256": model_hash,
        "model_file_size_bytes": args.model_file.stat().st_size,
        "quantization": "Q4_K_M",
        "base_url": args.base_url,
        "backend": "LM Studio OpenAI-compatible API",
        "reported_server_settings": {
            "device": args.device,
            "context_length": args.context_length,
            "parallel": args.parallel,
        },
        "data_file": args.data.name,
        "data_sha256": sha256_file(args.data),
        "n_verdicts": len(records),
        "total_seconds": round(total_seconds, 3),
        "seconds_per_verdict": round(total_seconds / len(records), 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "decoding": DECODING,
        "system_prompt": build_messages(rows[0], "contrastive_schema")[0]["content"],
        "user_template": USER_TEMPLATE,
        "few_shot_examples": BALANCED_CONTRASTIVE_EXAMPLES,
        "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        "reference_visible_to_model": False,
        "comparison": "exact Decimal equality after final-answer extraction",
        "outputs": {
            "verdicts": verdicts_path.as_posix(),
            "summary": summary_path.as_posix(),
            "metrics": metrics_path.as_posix(),
        },
    }
    info_path.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed final test in {total_seconds:.2f}s")
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    print(verdicts_path)
    print(summary_path)
    print(metrics_path)
    print(info_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
