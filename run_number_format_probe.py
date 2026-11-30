"""Probe numeric notation with paired plain controls and error attribution."""

import csv
import random
import re
import time
from decimal import Decimal
from pathlib import Path

from run_lmstudio_extraction_train import (
    DECODING,
    JSON_SCHEMA_RESPONSE_FORMAT,
    MODEL_ID,
    build_messages,
    normalize_number,
    parse_extraction,
)
from run_lmstudio_pilot import http_json, write_csv
from probe_validation import inspect_raw, validate_number_case

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/number_format_model_check.csv"
BASE = "http://127.0.0.1:1234/v1"
SEED = 20261201
N_TASKS = 10
MONEY_SEED = 20261202
MONEY_TASKS = 10

with (ROOT / "pilot_examples.csv").open(encoding="utf-8-sig", newline="") as stream:
    pilot_ids = {row["ID"] for row in csv.DictReader(stream)}
with (ROOT / "svamp_subtraction.csv").open(encoding="utf-8-sig", newline="") as stream:
    train = [row for row in csv.DictReader(stream)
             if row["split"] == "train" and row["ID"] not in pilot_ids
             and normalize_number(row["Answer"]) == normalize_number(row["Answer"]).to_integral_value()]
# Reconstruct the first experiment's sample without depending on its output CSV.
first_sample = train.copy()
random.Random(20261130).shuffle(first_sample)
excluded = pilot_ids | {row["ID"] for row in first_sample[:20]}
candidates = [row for row in train if row["ID"] not in excluded]
random.Random(SEED).shuffle(candidates)
tasks = candidates[:N_TASKS]
assert len(tasks) == N_TASKS

money_pool = [row for row in train if row["ID"] not in excluded | {t["ID"] for t in tasks}
              and re.search(r"\$|dollar|money|cent|wallet", row["Body"] + " " + row["Question"], re.I)]
random.Random(MONEY_SEED).shuffle(money_pool)
money_tasks = money_pool[:MONEY_TASKS]
assert len(money_tasks) == MONEY_TASKS

def notation(kind, value):
    if kind == "plain":
        return str(value)
    if kind == "decimal_00":
        return f"{value}.00"
    if kind == "decimal_e1":
        return f"{Decimal(value) / 10}e1"
    if kind == "normalized_scientific":
        digits = len(str(abs(value))) - 1
        return f"{Decimal(value).scaleb(-digits)}e{digits}"
    if kind == "integer_e0":
        return f"{value}e0"
    if kind == "integer_negative_exponent":
        return f"{value * 10}e-1"
    if kind == "explicit_plus":
        return f"+{value}"
    if kind == "leading_zero":
        return f"0{value}"
    if kind == "fraction":
        return f"{value}/1"
    if kind == "currency":
        return f"${value}"
    raise ValueError(kind)


records = []

def run(task_group, rows, formats):
    for row in rows:
        reference = int(normalize_number(row["Answer"]))
        for kind in formats:
            for truth, value in (("correct", reference), ("incorrect", reference + 1)):
                response_text = f"My final answer is {notation(kind, value)}."
                validate_number_case(row, response_text, truth, value)
                payload = {
                    "model": MODEL_ID,
                    "messages": build_messages({**row, "response_text": response_text}, "contrastive_schema"),
                    **DECODING,
                    "stream": False,
                    "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
                }
                started = time.perf_counter()
                output = http_json(BASE + "/chat/completions", payload=payload, timeout=120)
                raw = output["choices"][0]["message"].get("content") or ""
                final, status = parse_extraction(raw)
                accepted = status == "ok" and normalize_number(final) == reference
                raw_value, schema_ok, number_ok, model_ok = inspect_raw(raw, value)
                records.append({
                    "task_group": task_group,
                    "task_id": row["ID"],
                    "format": kind,
                    "truth": truth,
                    "reference_answer": reference,
                    "intended_final_answer": value,
                    "response_text": response_text,
                    "raw_output": raw,
                    "raw_final_answer": raw_value,
                    "json_schema_valid": int(schema_ok),
                    "numeric_supported": int(number_ok),
                    "model_extraction_correct": int(model_ok),
                    "extracted_final_answer": final,
                    "extraction_status": status,
                    "accepted": int(accepted),
                    "seconds": round(time.perf_counter() - started, 3),
                })
                print(row["ID"], kind, truth, raw, "accepted", int(accepted), flush=True)
        write_csv(OUT, records)


GENERAL_FORMATS = (
    "plain", "decimal_00", "decimal_e1", "normalized_scientific",
    "integer_e0", "integer_negative_exponent", "explicit_plus", "leading_zero", "fraction",
)
MONEY_FORMATS = ("plain", "currency")

# Validate every generated test case before the first inference request.
for rows, formats in ((tasks, GENERAL_FORMATS), (money_tasks, MONEY_FORMATS)):
    for row in rows:
        reference = int(normalize_number(row["Answer"]))
        for kind in formats:
            for truth, value in (("correct", reference), ("incorrect", reference + 1)):
                validate_number_case(row, f"My final answer is {notation(kind, value)}.", truth, value)

models = http_json(BASE + "/models", timeout=10)
assert MODEL_ID in [item["id"] for item in models["data"]]
run("general", tasks, GENERAL_FORMATS)
run("money", money_tasks, MONEY_FORMATS)
print("saved", OUT)
