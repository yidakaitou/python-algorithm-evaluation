# Python Algorithm Evaluation

Measuring whether an LLM can **plan** an algorithm correctly, versus whether it can **execute** it correctly — and showing that the answer depends on how the plan is elicited.

This project separates a task into three stages (plan → execute → verify), scores each stage independently, and reports where the model fails. The interesting part is that the result contradicts the intuitive assumption.

---

## Problem

When an LLM gets a multi-step algorithm wrong, a single accuracy number hides where it failed:

- Did it misunderstand the task?
- Did it choose the wrong operations?
- Did it execute the operations incorrectly?
- Or did it produce a plausible-looking answer with no verification?

This project measures the stages separately so the failure can be attributed.

---

## Method

Given a task (e.g. "reverse, deduplicate, then sort"), the pipeline is:

```
task
 ├─ Stage 1: PLAN     — model outputs the ordered list of operations as JSON
 ├─ Stage 2: EXECUTE  — (a) model computes the result directly, or
 │                      (b) Python applies the plan deterministically
 └─ Stage 3: VERIFY   — Python checks against an independent oracle
```

| Metric | Definition |
|---|---|
| Plan accuracy | the emitted operation list matches the reference order |
| Model execution | final list correct when the model computes it directly |
| Code execution | final list correct when Python applies the reference plan |
| Goal planning | given start and target state, model invents a valid sequence |
| BFS planning | breadth-first search finds the shortest valid sequence |

`Code execution` isolates implementation error from model error: if the plan is correct and Python runs it, any failure must come from the model.

---

## Results

Backend: `qwen2.5:7b-instruct-q4_K_M` via Ollama, temperature 0.

### 1. Two-operation tasks (8 tasks)

| Stage | Accuracy |
|---|---|
| Plan | **1.000** |
| Model execution | **1.000** |
| Code execution | **1.000** |

No gap. With only two operations, the model both plans and executes correctly.

### 2. Three-operation tasks (24 tasks, 6 permutations × 4 inputs)

| Stage | Accuracy |
|---|---|
| Plan | **0.208** |
| Model execution | **0.958** |
| Code execution | **1.000** |

**The gap reverses.** Planning drops to 0.208 while direct execution stays at 0.958.

Model execution is *higher* than plan accuracy. A model that cannot reliably emit the operation list can still compute the final answer.

### 3. Goal-to-plan (6 tasks)

The prompt gives a start state and a target state, not the operations.

| Strategy | Accuracy |
|---|---|
| Model invents the sequence | **0.500** |
| BFS search | **1.000** |

BFS is exact; the model is right half the time.

---

## Failure analysis

### The missing final operation

For three-operation tasks, the dominant failure is **omitting the last operation**:

```
expected: ["reverse", "stable_dedup", "sort"]
produced: ["reverse", "stable_dedup"]
```

The task description literally reads `reverse then stable_dedup then sort`. The model truncates it when serializing to a JSON list.

**Increasing `max_tokens` did not fix it** (tested 120 → 300). This is not a truncation artifact; the model genuinely stops at two operations.

**Implication:** structured plan output is *harder* than direct execution for this model, which is the opposite of the usual assumption that "planning is the hard part, execution is mechanical."

### Why "plan > execute" did not hold

An earlier version of this benchmark used Chinese task descriptions and a different plan prompt, and found plan accuracy 1.000 with model execution 0.458 — the expected "plans well, executes badly" pattern.

Switching to English descriptions and a JSON-emission prompt reversed the result. The capability being measured is sensitive to prompt language and output format, not just to task structure.

**This is recorded as a limitation, not a result:** the numbers describe *this* prompt/model pair, not an inherent property of the model.

### BFS still wins on goal planning

When the model must invent the sequence, it reaches 0.500 while BFS reaches 1.000. Planning-by-search is exact; planning-by-language is not.

---

## Repository layout

```
python-algorithm-evaluation/
├── README.md
├── requirements.txt
├── src/
│   ├── llm.py          # backend-agnostic client (Ollama / DeepSeek)
│   ├── tasks.py        # task definitions and oracles
│   ├── planner.py      # LLM planning + BFS planner
│   ├── executor.py     # deterministic execution + parsing
│   └── evaluate.py     # runs all stages, writes results/report.md
├── tests/
│   └── test_core.py    # 16 unit tests, no network required
├── examples/
│   └── tasks.json
└── results/
    └── report.md       # generated
```

---

## Running it

```bash
pip install -r requirements.txt

# offline: deterministic path only, no LLM
python src/evaluate.py --offline

# local model via Ollama
python src/evaluate.py --backend ollama --model qwen2.5:7b-instruct-q4_K_M

# API backend
set DEEPSEEK_API_KEY=sk-...
python src/evaluate.py --backend deepseek

# unit tests
pytest tests/
```

Offline mode is useful in CI: it verifies the oracle and BFS planner without any model calls.

---

## Limitations

- Task domain is limited to integer-list operations; results do not generalize to natural-language tasks.
- One model family only (`qwen2.5:7b-instruct-q4_K_M`, Q4 quantized, temperature 0).
- Small samples (6–24 tasks). Numbers are directional, not statistically precise.
- **Results are prompt-sensitive.** An earlier prompt formulation produced the opposite plan/execution relationship; that is documented above rather than hidden.
- The oracle is a Python implementation of each operation. It defines correctness *for this benchmark*, not "true" correctness in general.

---

## What this project demonstrates

- Building a benchmark that separates **planning** from **execution** rather than collapsing them into one score.
- Using deterministic execution to isolate model error from implementation error.
- Catching a case where the intuitive hypothesis ("plans well, executes badly") failed to reproduce — and reporting the reversal instead of tuning the prompt until the expected number appeared.
- Unit-testing the oracle and the search planner so the deterministic path is verifiable without an LLM.

---

## License

MIT
