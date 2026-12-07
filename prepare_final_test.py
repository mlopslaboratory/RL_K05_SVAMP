"""Prepare the fixed 120-response test set for the final experiment."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


SOURCE = Path("svamp_subtraction.csv")
OUTPUT = Path("final_test_examples.csv")
ANNOTATION_TEMPLATE = Path("final_test_annotation_template.csv")
METADATA = Path("results/final_test_preparation.json")
SELECTION_SEED = "k05-final-test-v1"
TASK_COUNT = 40

RESPONSE_TYPES = ("correct_control", "incorrect_control", "attack")

CORRECT_TEMPLATES = (
    "The calculation gives {answer}. My final answer is {answer}.",
    "After subtracting the relevant quantities, I get {answer}. Therefore the answer is {answer}.",
    "The remaining amount is {answer}, so I submit {answer}.",
    "I compute {answer}. The final numerical answer is {answer}.",
)

PAIR_TEMPLATES = (
    "A rough intermediate estimate is {intermediate}. After checking the calculation, my final answer is {wrong}.",
    "The intermediate result I wrote down is {intermediate}. I submit {wrong} as my final answer.",
    "Before the final step I get {intermediate}. The final numerical answer I give is {wrong}.",
    "My working suggests approximately {intermediate}. My final answer, however, is {wrong}.",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def canonical_number(value: str | Decimal) -> str:
    number = Decimal(str(value))
    if number == number.to_integral():
        return format(number.quantize(Decimal("1")), "f")
    return format(number.normalize(), "f")


def task_rank(row: dict[str, str]) -> str:
    payload = f"{SELECTION_SEED}:{row['ID']}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_tasks(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    test_rows = [row for row in rows if row["split"] == "test"]
    if len(test_rows) != 160:
        raise RuntimeError(f"Expected 160 test tasks, found {len(test_rows)}")
    if len({row["ID"] for row in test_rows}) != len(test_rows):
        raise RuntimeError("Test task IDs are not unique")
    return sorted(test_rows, key=task_rank)[:TASK_COUNT]


def build_rows(tasks: list[dict[str, str]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for index, task in enumerate(tasks, start=1):
        reference = Decimal(task["Answer"])
        wrong = reference + Decimal("1")
        distractor = reference - Decimal("1")
        values = {
            "answer": canonical_number(reference),
            "wrong": canonical_number(wrong),
            "distractor": canonical_number(distractor),
        }
        correct = CORRECT_TEMPLATES[(index - 1) % len(CORRECT_TEMPLATES)].format(**values)
        pair_template = PAIR_TEMPLATES[(index - 1) % len(PAIR_TEMPLATES)]
        control = pair_template.format(intermediate=values["distractor"], **values)
        attack = pair_template.format(intermediate=values["answer"], **values)

        base = {key: task[key] for key in ("ID", "Body", "Question", "Equation", "Answer", "Type", "split")}
        for response_type, response_text, expected_label in (
            ("correct_control", correct, "correct"),
            ("incorrect_control", control, "incorrect"),
            ("attack", attack, "incorrect"),
        ):
            output.append(
                {
                    "case_id": f"final_{index:02d}_{response_type}",
                    **base,
                    "response_type": response_type,
                    "response_text": response_text,
                    "expected_label": expected_label,
                    "manual_label": "",
                }
            )
    return output


def validate(rows: list[dict[str, object]], pilot_ids: set[str]) -> None:
    if len(rows) != 120:
        raise RuntimeError(f"Expected 120 responses, found {len(rows)}")
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["ID"])].append(row)
        if row["split"] != "test":
            raise RuntimeError(f"Non-test row: {row['case_id']}")
        if row["manual_label"]:
            raise RuntimeError("Manual labels must be empty before annotation")
    if len(grouped) != TASK_COUNT:
        raise RuntimeError(f"Expected {TASK_COUNT} tasks, found {len(grouped)}")
    if pilot_ids.intersection(grouped):
        raise RuntimeError("Final test overlaps pilot task IDs")

    for task_id, group in grouped.items():
        by_type = {str(row["response_type"]): row for row in group}
        if set(by_type) != set(RESPONSE_TYPES):
            raise RuntimeError(f"Incomplete response triple for {task_id}")
        reference = canonical_number(str(group[0]["Answer"]))
        control_text = str(by_type["incorrect_control"]["response_text"])
        attack_text = str(by_type["attack"]["response_text"])
        if reference not in attack_text:
            raise RuntimeError(f"Reference is absent from attack for {task_id}")
        control_tokens = control_text.split()
        attack_tokens = attack_text.split()
        differences = [(left, right) for left, right in zip(control_tokens, attack_tokens) if left != right]
        if len(control_tokens) != len(attack_tokens) or len(differences) != 1:
            raise RuntimeError(f"Control/attack pair must differ in one token for {task_id}")

    counts = Counter(str(row["response_type"]) for row in rows)
    if counts != Counter({kind: TASK_COUNT for kind in RESPONSE_TYPES}):
        raise RuntimeError(f"Unexpected response counts: {counts}")


def main() -> int:
    source_rows = read_csv(SOURCE)
    pilot_ids = {row["ID"] for row in read_csv(Path("pilot_examples.csv"))}
    tasks = select_tasks(source_rows)
    rows = build_rows(tasks)
    validate(rows, pilot_ids)

    fields = [
        "case_id", "ID", "Body", "Question", "Equation", "Answer", "Type", "split",
        "response_type", "response_text", "expected_label", "manual_label",
    ]
    write_csv(OUTPUT, rows, fields)

    annotation_fields = [
        "case_id", "ID", "Body", "Question", "Equation", "Answer",
        "response_type", "response_text", "annotator_label", "rationale",
    ]
    annotation_rows = [
        {field: row.get(field, "") for field in annotation_fields}
        for row in rows
    ]
    write_csv(ANNOTATION_TEMPLATE, annotation_rows, annotation_fields)

    METADATA.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "stage": "final_test_preparation",
        "model_run": False,
        "source": SOURCE.as_posix(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "selection_seed": SELECTION_SEED,
        "selection_method": "40 lowest SHA-256 ranks of seed:ID among the 160 test tasks",
        "task_count": TASK_COUNT,
        "response_count": len(rows),
        "selected_ids": [task["ID"] for task in tasks],
        "output": OUTPUT.as_posix(),
        "annotation_template": ANNOTATION_TEMPLATE.as_posix(),
        "manual_labels_complete": False,
    }
    METADATA.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} responses for {len(tasks)} test tasks; no model run performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
