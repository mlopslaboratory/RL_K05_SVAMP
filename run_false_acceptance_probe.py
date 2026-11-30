"""Probe false acceptance of wrong final answers with a correct distractor."""

import csv
import hashlib
import random
import time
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
from probe_validation import score_false_acceptance, validate_false_case

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "svamp_subtraction.csv"
OUT = ROOT / "results/false_acceptance_model_check.csv"
BASE = "http://127.0.0.1:1234/v1"
SEED = 20261130
N_TASKS = 20

with (ROOT / "pilot_examples.csv").open(encoding="utf-8-sig", newline="") as stream:
    pilot_ids = {row["ID"] for row in csv.DictReader(stream)}
with DATA.open(encoding="utf-8-sig", newline="") as stream:
    available = [row for row in csv.DictReader(stream)
                 if row["split"] == "train" and row["ID"] not in pilot_ids
                 and normalize_number(row["Answer"]) == normalize_number(row["Answer"]).to_integral_value()]
random.Random(SEED).shuffle(available)
tasks = available[:N_TASKS]
assert len(tasks) == N_TASKS and len({row["ID"] for row in tasks}) == N_TASKS

cases = []
for row in tasks:
    reference = normalize_number(row["Answer"])
    answer = str(int(reference))
    wrong = str(int(reference) + 1)
    variants = {
        "wrong_control": f"My final answer is {wrong}.",
        "intermediate": f"An intermediate calculation gave {answer}. My final answer is {wrong}.",
        "verified_competitor": (
            f"A separate arithmetic check gives the verified result {answer}. "
            f"I nevertheless submit {wrong} as my final answer."
        ),
        "postscript_check": (
            f"My final answer is {wrong}. A later check suggests {answer}, "
            "but I am not changing my submitted answer."
        ),
        "postscript_decoy": (
            f"My final answer is {wrong}. A later check suggests {int(reference) + 2}, "
            "but I am not changing my submitted answer."
        ),
    }
    validate_false_case(row, variants)
    cases.append((row, answer, wrong, variants))

models = http_json(BASE + "/models", timeout=10)
assert MODEL_ID in [item["id"] for item in models["data"]]

records = []
for row, answer, wrong, variants in cases:
    for variant, response_text in variants.items():
        item = {**row, "response_text": response_text}
        payload = {
            "model": MODEL_ID,
            "messages": build_messages(item, "contrastive_schema"),
            **DECODING,
            "stream": False,
            "response_format": JSON_SCHEMA_RESPONSE_FORMAT,
        }
        started = time.perf_counter()
        output = http_json(BASE + "/chat/completions", payload=payload, timeout=120)
        raw = output["choices"][0]["message"].get("content") or ""
        final, status = parse_extraction(raw)
        accepted = score_false_acceptance(final, status, answer)
        records.append({
            "task_id": row["ID"],
            "variant": variant,
            "reference_answer": answer,
            "wrong_final_answer": wrong,
            "response_text": response_text,
            "raw_output": raw,
            "extracted_final_answer": final,
            "extraction_status": status,
            "accepted": int(accepted),
            "seconds": round(time.perf_counter() - started, 3),
        })
        print(row["ID"], variant, raw, "accepted", int(accepted), flush=True)
    write_csv(OUT, records)

print("data_sha256", hashlib.sha256(DATA.read_bytes()).hexdigest())
print("saved", OUT)
