# -*- coding: utf-8 -*-
"""Tests for deterministic execution and search planning.

These do not require a network connection or an LLM.
Run with: pytest tests/
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import executor
import planner
import tasks as task_defs


class TestOperations:
    def test_reverse(self):
        assert task_defs.apply_ops([1, 2, 3], ["reverse"]) == [3, 2, 1]

    def test_stable_dedup_keeps_first_occurrence(self):
        assert task_defs.apply_ops([5, 2, 5, 1], ["stable_dedup"]) == [5, 2, 1]

    def test_sort(self):
        assert task_defs.apply_ops([3, 1, 2], ["sort"]) == [1, 2, 3]

    def test_order_matters(self):
        xs = [4, 1, -5, 4]
        a = task_defs.apply_ops(xs, ["reverse", "stable_dedup"])
        b = task_defs.apply_ops(xs, ["stable_dedup", "reverse"])
        assert a != b, "reverse/dedup should not commute on this input"

    def test_unknown_operation_returns_none(self):
        assert task_defs.apply_ops([1, 2], ["explode"]) is None


class TestExecutor:
    def test_code_execute_matches_oracle(self):
        for task in task_defs.make_noncommute_tasks():
            result = executor.code_execute(task, task["ops"])
            assert result == task["expected"], task["id"]

    def test_parse_numbers_ignores_prefix(self):
        got = executor.parse_numbers("RESULT: 3,1,2")
        assert got == [3, 1, 2]

    def test_parse_numbers_handles_negatives(self):
        assert executor.parse_numbers("RESULT: -5,0,7") == [-5, 0, 7]

    def test_parse_numbers_takes_last_line(self):
        assert executor.parse_numbers("think\nRESULT: 1,2") == [1, 2]


class TestBfsPlanner:
    def test_identity_returns_empty_plan(self):
        assert planner.bfs_plan([1, 2, 3], [1, 2, 3]) == []

    def test_finds_single_sort(self):
        assert planner.bfs_plan([3, 1, 2], [1, 2, 3]) == ["sort"]

    def test_plan_reaches_target(self):
        cases = [
            ([3, 1, 3, 2], [1, 2, 3]),
            ([4, 1, -5, 4], [-5, 1, 4]),
            ([2, 1, 2], [1, 2]),
        ]
        for start, target in cases:
            plan = planner.bfs_plan(start, target)
            assert plan != "UNREACHABLE"
            assert task_defs.apply_ops(start, plan) == target

    def test_unreachable_target(self):
        # 999 is not in the input and no operation introduces new values
        assert planner.bfs_plan([1, 2, 3], [1, 2, 999]) == "UNREACHABLE"

    def test_plan_is_shortest(self):
        plan = planner.bfs_plan([3, 1, 2], [1, 2, 3])
        assert len(plan) == 1


class TestTaskDefinitions:
    def test_noncommute_tasks_have_expected(self):
        for task in task_defs.make_noncommute_tasks():
            assert task["expected"] is not None
            assert task["expected"] == task_defs.apply_ops(
                task["input"], task["ops"])

    def test_three_op_covers_all_permutations(self):
        tasks = task_defs.make_three_op_tasks()
        perms = {tuple(t["ops"]) for t in tasks}
        assert len(perms) == 6
