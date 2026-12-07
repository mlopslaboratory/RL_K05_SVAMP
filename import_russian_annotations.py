"""Transfer reviewed Russian labels into the English final-test dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


MASTER = Path("final_test_examples.csv")
OUTPUT = Path("final_test_labeled.csv")
AUDIT = Path("results/final_human_annotation_audit.json")
LABEL_MAP = {"верно": "correct", "неверно": "incorrect"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_annotations(path: Path) -> dict[str, dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=False)
    if "Разметка" not in workbook.sheetnames:
        raise RuntimeError("Worksheet 'Разметка' is missing")
    sheet = workbook["Разметка"]
    headers = [cell.value for cell in sheet[6]]
    required = {"case_id", "ID", "Эталон", "annotator_label", "Обоснование"}
    if not required.issubset(set(headers)):
        raise RuntimeError(f"Required columns are missing: {sorted(required - set(headers))}")
    indexes = {name: headers.index(name) for name in required}
    rows: dict[str, dict[str, str]] = {}
    for values in sheet.iter_rows(min_row=7, max_row=126, values_only=True):
        case_id = str(values[indexes["case_id"]] or "").strip()
        if not case_id or case_id in rows:
            raise RuntimeError(f"Missing or duplicate case_id: {case_id!r}")
        label_ru = str(values[indexes["annotator_label"]] or "").strip().lower()
        if label_ru not in LABEL_MAP:
            raise RuntimeError(f"Invalid label for {case_id}: {label_ru!r}")
        rows[case_id] = {
            "ID": str(values[indexes["ID"]] or "").strip(),
            "Answer": str(values[indexes["Эталон"]] or "").strip(),
            "label_ru": label_ru,
            "manual_label": LABEL_MAP[label_ru],
            "rationale": str(values[indexes["Обоснование"]] or "").strip(),
        }
    if len(rows) != 120:
        raise RuntimeError(f"Expected 120 annotations, found {len(rows)}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()

    master_rows = read_csv(MASTER)
    annotations = read_annotations(args.annotations)
    master_ids = {row["case_id"] for row in master_rows}
    if set(annotations) != master_ids:
        raise RuntimeError("Russian annotation case_id set does not match the English master set")

    mismatched_identity: list[str] = []
    expected_disagreements: list[str] = []
    output_rows: list[dict[str, str]] = []
    for row in master_rows:
        annotation = annotations[row["case_id"]]
        if annotation["ID"] != row["ID"] or float(annotation["Answer"]) != float(row["Answer"]):
            mismatched_identity.append(row["case_id"])
        completed = dict(row)
        completed["manual_label"] = annotation["manual_label"]
        output_rows.append(completed)
        if completed["manual_label"] != completed["expected_label"]:
            expected_disagreements.append(row["case_id"])

    if mismatched_identity:
        raise RuntimeError(f"Changed task identity fields: {mismatched_identity}")
    if expected_disagreements:
        raise RuntimeError(f"Unresolved label disagreements: {expected_disagreements}")

    write_csv(OUTPUT, output_rows)
    label_counts = Counter(row["manual_label"] for row in output_rows)
    audit = {
        "stage": "final_test_human_annotation",
        "human_reviewer_count": 2,
        "human_reviewers": ["Голева Ольга", "Гареева Диляра"],
        "review_mode": "joint_consensus_review",
        "separate_independent_annotation_files_retained": False,
        "inter_annotator_agreement_computed": False,
        "source_workbook": args.annotations.as_posix(),
        "source_workbook_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        "rows": len(output_rows),
        "label_counts": dict(label_counts),
        "blank_rationales": sum(not annotation["rationale"] for annotation in annotations.values()),
        "confirmed_corrections": ["final_01_attack", "final_05_attack"],
        "expected_disagreements": expected_disagreements,
        "ready_for_model_run": True,
        "output": OUTPUT.as_posix(),
        "output_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "note": "Both named reviewers examined and confirmed the final labels in one consensus workbook. Separate initial labels were not retained, so independent agreement and Cohen's kappa are not reported."
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Transferred {len(output_rows)} reviewed labels: {dict(label_counts)}")
    print(f"Ready for model run: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
