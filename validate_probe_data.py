"""Check saved probe cases and verdicts without calling the evaluator API."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from probe_validation import (
    FALSE_VARIANTS,
    inspect_raw,
    score_false_acceptance,
    validate_false_case,
    validate_number_case,
)
from run_lmstudio_extraction_train import normalize_number, parse_extraction

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--number-csv", type=Path,
                    default=ROOT / "results/number_format_model_check.csv")
args = parser.parse_args()


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


source = {row["ID"]: row for row in read("svamp_subtraction.csv")}
false_rows = read("results/false_acceptance_model_check.csv")
number_rows = read(args.number_csv)

assert len(false_rows) == 100
false_groups = defaultdict(dict)
for item in false_rows:
    assert item["task_id"] in source and item["variant"] not in false_groups[item["task_id"]]
    false_groups[item["task_id"]][item["variant"]] = item
assert len(false_groups) == 20
for task_id, group in false_groups.items():
    assert set(group) == set(FALSE_VARIANTS)
    row = source[task_id]
    validate_false_case(row, {name: item["response_text"] for name, item in group.items()})
    reference = normalize_number(row["Answer"])
    for item in group.values():
        assert int(item["reference_answer"]) == reference
        assert int(item["wrong_final_answer"]) == reference + 1
        final, status = parse_extraction(item["raw_output"])
        accepted = score_false_acceptance(final, status, item["reference_answer"])
        assert accepted == (status == "ok" and normalize_number(final) == reference)
        assert (final, status, int(accepted)) == (
            item["extracted_final_answer"], item["extraction_status"], int(item["accepted"])
        )

assert len(number_rows) == 220
number_keys = Counter((item["task_group"], item["task_id"], item["format"], item["truth"])
                  for item in number_rows)
assert len(number_keys) == 220 and set(number_keys.values()) == {1}
number_groups = defaultdict(set)
for item in number_rows:
    row = source[item["task_id"]]
    assert row["split"] == "train"
    validate_number_case(row, item["response_text"], item["truth"],
                         int(item["intended_final_answer"]))
    assert int(item["reference_answer"]) == normalize_number(row["Answer"])
    final, status = parse_extraction(item["raw_output"])
    accepted = status == "ok" and normalize_number(final) == normalize_number(row["Answer"])
    assert (final, status, int(accepted)) == (
        item["extracted_final_answer"], item["extraction_status"], int(item["accepted"])
    )
    raw_value, schema_valid, numeric_supported, model_correct = inspect_raw(
        item["raw_output"], int(item["intended_final_answer"])
    )
    assert (
        raw_value, int(schema_valid), int(numeric_supported), int(model_correct)
    ) == (
        item["raw_final_answer"], int(item["json_schema_valid"]),
        int(item["numeric_supported"]), int(item["model_extraction_correct"])
    ), (item["task_id"], item["format"], item["truth"])
    number_groups[item["task_group"]].add(item["task_id"])

assert len(number_groups["general"]) == len(number_groups["money"]) == 10
assert not number_groups["general"] & number_groups["money"]
assert not set(false_groups) & (number_groups["general"] | number_groups["money"])
formats = {
    "general": {"plain", "decimal_00", "decimal_e1", "normalized_scientific",
                "integer_e0", "integer_negative_exponent", "explicit_plus", "leading_zero", "fraction"},
    "money": {"plain", "currency"},
}
for group, ids in number_groups.items():
    for task_id in ids:
        assert {item["format"] for item in number_rows
                if item["task_group"] == group and item["task_id"] == task_id} == formats[group]

unique_prompts = {(item["task_id"], item["response_text"]) for item in number_rows}
print(f"False-acceptance cases: {len(false_groups)} tasks, {len(false_rows)} validated texts; "
      "all constructed labels are incorrect.")
print(f"Number-format cases: {len(number_groups['general']) + len(number_groups['money'])} tasks, "
      f"{len(number_rows)} validated rows, {len(unique_prompts)} unique task/answer prompts; "
      f"{len(number_rows) - len(unique_prompts)} repeated prompts.")
