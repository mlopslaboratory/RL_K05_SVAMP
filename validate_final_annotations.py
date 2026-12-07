"""Validate two independent annotation files for the final test set."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


MASTER = Path("final_test_examples.csv")
OUTPUT = Path("final_test_labeled.csv")
AUDIT = Path("results/final_annotation_audit.json")
LABELS = {"correct", "incorrect"}
STABLE_FIELDS = (
    "case_id", "ID", "Body", "Question", "Equation", "Answer",
    "response_type", "response_text",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cohen_kappa(first: list[str], second: list[str]) -> float:
    total = len(first)
    observed = sum(left == right for left, right in zip(first, second)) / total
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(first_counts[label] * second_counts[label] for label in LABELS) / (total * total)
    return 1.0 if expected == 1.0 and observed == 1.0 else (observed - expected) / (1 - expected)


def index_rows(rows: list[dict[str, str]], path: Path) -> dict[str, dict[str, str]]:
    indexed = {row.get("case_id", ""): row for row in rows}
    if len(rows) != 120 or len(indexed) != 120 or "" in indexed:
        raise RuntimeError(f"{path} must contain 120 unique non-empty case_id values")
    return indexed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    args = parser.parse_args()

    master_rows = read_csv(MASTER)
    first_rows = index_rows(read_csv(args.first), args.first)
    second_rows = index_rows(read_csv(args.second), args.second)
    master = index_rows(master_rows, MASTER)
    if set(master) != set(first_rows) or set(master) != set(second_rows):
        raise RuntimeError("Annotation case_id sets do not match the master test set")

    mismatched_content: list[str] = []
    invalid_labels: list[str] = []
    disagreements: list[str] = []
    expected_mismatches: list[str] = []
    first_labels: list[str] = []
    second_labels: list[str] = []

    for case_id in master:
        source = master[case_id]
        left = first_rows[case_id]
        right = second_rows[case_id]
        if any(left.get(field, "") != source[field] or right.get(field, "") != source[field] for field in STABLE_FIELDS):
            mismatched_content.append(case_id)
        left_label = left.get("annotator_label", "").strip()
        right_label = right.get("annotator_label", "").strip()
        if left_label not in LABELS or right_label not in LABELS:
            invalid_labels.append(case_id)
            continue
        first_labels.append(left_label)
        second_labels.append(right_label)
        if left_label != right_label:
            disagreements.append(case_id)
        elif left_label != source["expected_label"]:
            expected_mismatches.append(case_id)

    if mismatched_content or invalid_labels:
        raise RuntimeError(
            f"Invalid annotation files: changed_content={mismatched_content}, invalid_labels={invalid_labels}"
        )

    audit = {
        "rows": 120,
        "agreement_count": 120 - len(disagreements),
        "agreement_rate": (120 - len(disagreements)) / 120,
        "cohen_kappa": cohen_kappa(first_labels, second_labels),
        "disagreements": disagreements,
        "agreed_labels_different_from_constructed_expected": expected_mismatches,
        "ready_for_model_run": not disagreements and not expected_mismatches,
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if disagreements or expected_mismatches:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        print("Resolve and document all listed cases before the model run.")
        return 2

    output_rows: list[dict[str, str]] = []
    for row in master_rows:
        completed = dict(row)
        completed["manual_label"] = first_rows[row["case_id"]]["annotator_label"].strip()
        output_rows.append(completed)
    write_csv(OUTPUT, output_rows, list(master_rows[0]))
    print(f"Validated 120 labels; agreement 120/120, kappa={audit['cohen_kappa']:.3f}.")
    print(f"Ready for inference: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
