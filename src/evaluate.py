# -*- coding: utf-8 -*-
"""Run the three-stage evaluation and write a report.

Usage:
    python src/evaluate.py --backend ollama
    python src/evaluate.py --backend deepseek
    python src/evaluate.py --offline      # no LLM, code path only
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import executor
import planner
import tasks as task_defs


def run_plan_vs_exec(client, tasks):
    """Stage 1+2: plan accuracy vs execution accuracy."""
    rows = []
    for task in tasks:
        plan = planner.llm_plan(client, task)
        plan_ok = planner.score_plan(plan, task["ops"])

        model_result = executor.model_execute(client, task)
        model_ok = executor.is_correct(model_result, task["expected"])

        code_result = executor.code_execute(task, task["ops"])
        code_ok = executor.is_correct(code_result, task["expected"])

        rows.append({
            "id": task["id"],
            "plan": plan,
            "plan_ok": plan_ok,
            "model_ok": model_ok,
            "code_ok": code_ok,
        })
    return rows


def run_goal_planning(client, tasks):
    """Stage 3: invent a plan from start/target state."""
    rows = []
    for task in tasks:
        plan = planner.llm_plan(client, task, max_ops=4)
        model_result = None
        model_ok = False
        if plan:
            model_result = executor.code_execute(task, plan)
            model_ok = (model_result == task["target"])

        bfs = planner.bfs_plan(task["input"], task["target"])
        bfs_ok = (bfs != "UNREACHABLE" and
                  executor.code_execute(task, bfs) == task["target"])

        rows.append({"id": task["id"], "plan": plan,
                     "model_ok": model_ok, "bfs": bfs, "bfs_ok": bfs_ok})
    return rows


def summarize(rows, key):
    if not rows:
        return 0.0
    return sum(1 for r in rows if r[key]) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama",
                    choices=["ollama", "deepseek"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--offline", action="store_true",
                    help="skip LLM calls; only run the deterministic path")
    ap.add_argument("--out", default="results/report.md")
    args = ap.parse_args()

    client = None if args.offline else _make_client(args)

    two_op = task_defs.make_noncommute_tasks()
    three_op = task_defs.make_three_op_tasks()
    goal = task_defs.make_goal_tasks()

    lines = ["# Evaluation report", ""]
    if args.offline:
        lines += ["> Offline mode: LLM stages skipped.", ""]
    else:
        lines += [f"> Backend: `{client.backend}` / `{client.model}`", ""]

    # --- 2-op -------------------------------------------------------------
    lines += ["## Two-operation tasks", ""]
    if client:
        rows = run_plan_vs_exec(client, two_op)
        lines += [
            f"- Plan accuracy: **{summarize(rows, 'plan_ok'):.3f}**",
            f"- Model execution: **{summarize(rows, 'model_ok'):.3f}**",
            f"- Code execution: **{summarize(rows, 'code_ok'):.3f}**",
            "",
        ]
        failures = [r for r in rows if not r["model_ok"]]
        if failures:
            lines += ["### Execution failures", ""]
            for r in failures[:5]:
                lines.append(f"- `{r['id']}`: plan={r['plan']} (plan_ok={r['plan_ok']})")
            lines.append("")
    else:
        ok = sum(1 for t in two_op
                 if executor.is_correct(executor.code_execute(t, t["ops"]),
                                        t["expected"]))
        lines += [f"- Code execution (oracle check): {ok}/{len(two_op)}", ""]

    # --- 3-op -------------------------------------------------------------
    lines += ["## Three-operation tasks", ""]
    if client:
        rows = run_plan_vs_exec(client, three_op)
        lines += [
            f"- Plan accuracy: **{summarize(rows, 'plan_ok'):.3f}**",
            f"- Model execution: **{summarize(rows, 'model_ok'):.3f}**",
            f"- Code execution: **{summarize(rows, 'code_ok'):.3f}**",
            "",
        ]
    else:
        ok = sum(1 for t in three_op
                 if executor.is_correct(executor.code_execute(t, t["ops"]),
                                        t["expected"]))
        lines += [f"- Code execution (oracle check): {ok}/{len(three_op)}", ""]

    # --- goal planning ----------------------------------------------------
    lines += ["## Goal-to-plan tasks", ""]
    if client:
        rows = run_goal_planning(client, goal)
        lines += [
            f"- Model planning: **{summarize(rows, 'model_ok'):.3f}**",
            f"- BFS planning: **{summarize(rows, 'bfs_ok'):.3f}**",
            "",
        ]
    else:
        ok = 0
        for t in goal:
            bfs = planner.bfs_plan(t["input"], t["target"])
            if bfs != "UNREACHABLE" and \
                    executor.code_execute(t, bfs) == t["target"]:
                ok += 1
        lines += [f"- BFS planning (offline check): {ok}/{len(goal)}", ""]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {args.out}")


def _make_client(args):
    from llm import Client
    return Client(backend=args.backend, model=args.model)


if __name__ == "__main__":
    main()
