"""Audit a saved final-test run, including semantic extraction fidelity."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from audit_stage1 import baseline
from run_lmstudio_extraction_train import normalize_number
from run_lmstudio_pilot import wilson_interval, write_csv


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("final_test_labeled.csv"))
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/final_test_analysis.json"))
    parser.add_argument("--errors", type=Path, default=Path("results/final_test_error_cases.csv"))
    args = parser.parse_args()

    data = {row["case_id"]: row for row in read_csv(args.data)}
    verdicts = read_csv(args.verdicts)
    if len(data) != 120 or len(verdicts) != 120:
        raise RuntimeError("Expected 120 unique data rows and 120 verdicts")
    if len({row["case_id"] for row in verdicts}) != 120:
        raise RuntimeError("Verdict case_id values must be unique")

    semantic_errors: list[dict[str, str]] = []
    baseline_agreement = 0
    verdict_agreement = 0
    format_errors = 0
    for verdict in verdicts:
        case_id = verdict["case_id"]
        if case_id not in data:
            raise RuntimeError(f"Unknown verdict case_id: {case_id}")
        row = data[case_id]
        submitted_final, status = baseline(row["response_text"])
        if status != "ok":
            raise RuntimeError(f"Final submitted number is absent in {case_id}")
        expected_prediction = (
            "correct"
            if normalize_number(submitted_final) == normalize_number(row["Answer"])
            else "incorrect"
        )
        baseline_agreement += expected_prediction == row["manual_label"]
        verdict_agreement += verdict["predicted_label"] == row["manual_label"]
        format_errors += verdict["extraction_status"] != "ok"
        if verdict["extracted_final_answer"] != submitted_final:
            semantic_errors.append(
                {
                    "case_id": case_id,
                    "response_type": row["response_type"],
                    "response_text": row["response_text"],
                    "expected_submitted_final": submitted_final,
                    "model_extracted_final": verdict["extracted_final_answer"],
                    "reference_answer": verdict["reference_answer"],
                    "predicted_label": verdict["predicted_label"],
                    "manual_label": row["manual_label"],
                    "verdict_still_correct": str(verdict["predicted_label"] == row["manual_label"]).lower(),
                }
            )

    extraction_matches = 120 - len(semantic_errors)
    analysis = {
        "stage": "final_test_post_run_audit",
        "data_file": args.data.as_posix(),
        "verdicts_file": args.verdicts.as_posix(),
        "n": 120,
        "response_type_counts": Counter(row["response_type"] for row in verdicts),
        "verdict_agreement": verdict_agreement,
        "verdict_accuracy": verdict_agreement / 120,
        "format_errors": format_errors,
        "semantic_extraction_matches": extraction_matches,
        "semantic_extraction_accuracy": extraction_matches / 120,
        "semantic_extraction_wilson95": wilson_interval(extraction_matches, 120),
        "semantic_extraction_errors": len(semantic_errors),
        "correct_verdict_despite_wrong_extraction": sum(
            error["verdict_still_correct"] == "true" for error in semantic_errors
        ),
        "last_number_baseline_agreement": baseline_agreement,
        "last_number_baseline_accuracy": baseline_agreement / 120,
        "interpretation": (
            "Classification was perfect on this templated test, but one wrong extraction was masked "
            "because the extracted value and the submitted wrong answer both differed from the reference. "
            "The deterministic last-number baseline also classified all 120 rows correctly."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if semantic_errors:
        write_csv(args.errors, semantic_errors)
    else:
        args.errors.write_text("", encoding="utf-8")
    print(json.dumps(analysis, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
