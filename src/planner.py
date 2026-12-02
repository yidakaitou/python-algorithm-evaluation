# -*- coding: utf-8 -*-
"""Planners: ask an LLM for an operation plan, or solve by BFS search.

Two planners are provided so that *model planning* and *search planning*
can be compared on the same tasks:

    llm_plan(client, task)  -> list of operation names or None
    bfs_plan(start, target) -> shortest list of operation names or "UNREACHABLE"
"""
import json
import re
from collections import deque

from tasks import OPS, apply_ops

PLAN_PROMPT = """You are given a sequence task. Output the ordered list of
operations needed, as JSON only.

Input: {input}
Goal: {goal}
Available operations: reverse, stable_dedup, sort

Respond with exactly:
{{"ops": ["op1", "op2"]}}
Do not compute the result. Only plan."""


def llm_plan(client, task, max_ops=None):
    """Ask the model for an operation plan. Returns list or None."""
    prompt = PLAN_PROMPT.format(input=task["input"], goal=task.get(
        "description") or task.get("target"))
    try:
        raw = client.ask(prompt, max_tokens=300)
    except Exception:
        return None
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        ops = [str(o).strip().lower()
               for o in json.loads(match.group()).get("ops", [])]
    except Exception:
        return None
    if max_ops is not None and len(ops) > max_ops:
        return None
    return ops


def bfs_plan(start, target, max_depth=6):
    """Breadth-first search for the shortest operation sequence.

    Returns a list (possibly empty when start == target) or "UNREACHABLE".
    """
    start, target = list(start), list(target)
    if start == target:
        return []
    visited = {tuple(start)}
    queue = deque([(start, [])])
    while queue:
        state, plan = queue.popleft()
        if len(plan) >= max_depth:
            continue
        for name, fn in OPS.items():
            nxt = fn(state)
            key = tuple(nxt)
            if key in visited:
                continue
            new_plan = plan + [name]
            if nxt == target:
                return new_plan
            visited.add(key)
            queue.append((nxt, new_plan))
    return "UNREACHABLE"


def score_plan(plan, expected):
    """Plan accuracy: exact match of operation order."""
    return plan == expected

