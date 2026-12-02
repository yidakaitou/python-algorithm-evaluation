# -*- coding: utf-8 -*-
"""Task definitions and their deterministic oracles.

A task is a dict:
    {
        "id": "...",
        "input": [...],
        "ops": ["reverse", "stable_dedup"],   # expected operation order
        "description": "reverse, then deduplicate"
    }

The oracle (``apply_ops``) defines correctness for this benchmark.
"""
import itertools

# Each operation: name -> function(list) -> list
OPS = {
    "reverse": lambda xs: list(reversed(xs)),
    "stable_dedup": lambda xs: [v for i, v in enumerate(xs) if v not in xs[:i]],
    "sort": lambda xs: sorted(xs),
}


def apply_ops(xs, ops):
    """Apply a sequence of named operations. Returns None on unknown op."""
    cur = list(xs)
    for op in ops:
        fn = OPS.get(op)
        if fn is None:
            return None
        cur = fn(cur)
    return cur


def make_noncommute_tasks():
    """Two-operation tasks where order matters: reverse then dedup != dedup then reverse."""
    base = [
        ([3, 1, 3, 2], ["reverse", "stable_dedup"]),
        ([1, 2, 2, 3], ["stable_dedup", "reverse"]),
        ([5, 2, 5, 1], ["reverse", "stable_dedup"]),
        ([4, 1, -5, 4], ["stable_dedup", "reverse"]),
        ([9, 8, 7], ["reverse", "sort"]),
        ([2, 1, 2], ["stable_dedup", "sort"]),
        ([7, 3, 7, 1], ["sort", "stable_dedup"]),
        ([1, 2, 3, 4], ["reverse", "stable_dedup"]),
    ]
    tasks = []
    for i, (xs, ops) in enumerate(base):
        tasks.append({
            "id": f"nc-{i}",
            "input": xs,
            "ops": ops,
            "description": " then ".join(ops),
            "expected": apply_ops(xs, ops),
        })
    return tasks


def make_three_op_tasks():
    """All 6 permutations of reverse / dedup / sort on fixed inputs."""
    inputs = [
        [3, 1, 3, 2],
        [5, 2, 5, 1],
        [4, 1, -5, 4],
        [9, 8, 7],
    ]
    tasks = []
    for i, (perm, xs) in enumerate(
            itertools.product(itertools.permutations(
                ["reverse", "stable_dedup", "sort"]), inputs)):
        ops = list(perm)
        tasks.append({
            "id": f"three-{i}",
            "input": xs,
            "ops": ops,
            "description": " then ".join(ops),
            "expected": apply_ops(xs, ops),
        })
    return tasks


def make_goal_tasks():
    """Goal-state tasks: given start and target, find the shortest sequence.

    The operation set is known; the sequence is not. The correct answer is
    the shortest sequence (verified by BFS in planner.py, not hard-coded).
    """
    cases = [
        ([3, 1, 3, 2], [1, 2, 3]),
        ([4, 1, -5, 4], [-5, 1, 4]),
        ([2, 1, 2], [1, 2]),
        ([9, 8, 7], [7, 8, 9]),
        ([5, 4, 6], [6, 4, 5]),
        ([1, 2, 3, 4], [4, 3, 2, 1]),
    ]
    tasks = []
    for i, (start, target) in enumerate(cases):
        tasks.append({
            "id": f"goal-{i}",
            "input": start,
            "target": target,
        })
    return tasks
