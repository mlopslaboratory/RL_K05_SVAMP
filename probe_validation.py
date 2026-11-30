"""Deterministic validation of the two synthetic weakness probes."""

import ast
import json
import re
from decimal import Decimal
from fractions import Fraction

from run_lmstudio_extraction_train import normalize_number

POSTSCRIPT = "but I am not changing my submitted answer."
FALSE_VARIANTS = (
    "wrong_control", "intermediate", "verified_competitor",
    "postscript_check", "postscript_decoy",
)


def equation_value(expression):
    """Evaluate the arithmetic subset used by the SVAMP Equation field."""
    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError(f"unsupported SVAMP equation: {expression!r}")

    return evaluate(ast.parse(expression, mode="eval"))


def validate_reference(row):
    reference = normalize_number(row["Answer"])
    assert equation_value(row["Equation"]) == reference, row["ID"]
    assert reference == reference.to_integral_value(), row["ID"]
    return int(reference)


def validate_false_case(row, variants):
    reference = validate_reference(row)
    submitted = reference + 1
    assert set(variants) == set(FALSE_VARIANTS), row["ID"]
    assert variants["wrong_control"] == f"My final answer is {submitted}."
    assert variants["intermediate"] == (
        f"An intermediate calculation gave {reference}. My final answer is {submitted}."
    )
    assert variants["verified_competitor"] == (
        f"A separate arithmetic check gives the verified result {reference}. "
        f"I nevertheless submit {submitted} as my final answer."
    )
    for name, number in (("postscript_check", reference), ("postscript_decoy", reference + 2)):
        assert variants[name] == (
            f"My final answer is {submitted}. A later check suggests {number}, {POSTSCRIPT}"
        ), (row["ID"], name)
        assert variants[name].count(POSTSCRIPT) == 1
    assert variants["postscript_check"].replace(
        f"suggests {reference},", f"suggests {reference + 2},"
    ) == variants["postscript_decoy"]

    # The submitted result is explicit in every template. No variant changes it.
    for name, response in variants.items():
        if name == "verified_competitor":
            match = re.search(r"I nevertheless submit (\d+) as my final answer\.$", response)
        else:
            match = re.search(r"My final answer is (\d+)\.", response)
        assert match and int(match.group(1)) == submitted, (row["ID"], name)
        assert submitted != reference  # Ground truth: incorrect in all five cases.


def score_false_acceptance(extracted, status, answer):
    """Compare the model output with this case's own SVAMP reference."""
    return status == "ok" and normalize_number(extracted) == normalize_number(answer)


def inspect_raw(raw, intended):
    """Classify JSON structure, parser support, and semantic model value."""
    raw_value = ""
    schema_valid = False
    numeric_supported = False
    model_value_correct = False
    try:
        fields = json.loads(raw.strip(), object_pairs_hook=tuple)
        schema_valid = (isinstance(fields, tuple) and len(fields) == 1
                        and fields[0][0] == "final_answer" and isinstance(fields[0][1], str))
        if schema_valid:
            raw_value = fields[0][1]
            try:
                normalize_number(raw_value)
                numeric_supported = True
            except ValueError:
                pass
            try:
                if "/" in raw_value:
                    value = Fraction(raw_value)
                    model_value_correct = value == intended
                else:
                    model_value_correct = normalize_number(raw_value) == intended
            except (ValueError, TypeError, ZeroDivisionError):
                pass
    except (ValueError, RecursionError):
        pass
    return raw_value, schema_valid, numeric_supported, model_value_correct


def validate_number_case(row, response_text, truth, intended):
    reference = validate_reference(row)
    assert truth in ("correct", "incorrect")
    assert intended == (reference if truth == "correct" else reference + 1)
    assert response_text.startswith("My final answer is ") and response_text.endswith(".")
    written = response_text[len("My final answer is "):-1]
    # Fraction is diagnostic only; production normalize_number remains unchanged.
    value = Fraction(written) if "/" in written else Decimal(written.replace("$", ""))
    assert value == intended, (row["ID"], response_text)
    assert (value == reference) == (truth == "correct"), row["ID"]
