# -*- coding: utf-8 -*-
"""Deterministic execution: run a plan with Python and verify the result.

Two execution paths are compared:

    model_execute(client, task)  -> the model produces the final list
    code_execute(task, plan)     -> Python applies the planned operations

``code_execute`` isolates execution from planning: given the correct plan,
any error must come from the model, not from the implementation.
"""
import re

from tasks import apply_ops

EXEC_PROMPT = """Perform the following operations on the input and output the
final list only.

Input: {input}
Operations: {description}

Output format: RESULT: v1,v2,v3"""


def parse_numbers(text):
    """Extract integers from free-form model output."""
    return [int(float(x)) for x in
            re.findall(r"-?\d+(?:\.\d+)?", str(text))]


def model_execute(client, task):
    """Ask the model to compute the final result itself."""
    prompt = EXEC_PROMPT.format(input=task["input"],
                                description=task.get("description", ""))
    try:
        raw = client.ask(prompt, max_tokens=200)
    except Exception:
        return None
    # Prefer the last line so "RESULT:" prefixes don't pollute the parse.
    lines = [l for l in raw.splitlines() if l.strip()]
    return parse_numbers(lines[-1] if lines else raw)


def code_execute(task, plan):
    """Execute the given plan deterministically with Python."""
    return apply_ops(task["input"], plan)


def is_correct(result, expected):
    return result == expected
