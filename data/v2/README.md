---
pretty_name: LLM Reasoning v2
license: cc0-1.0
language:
  - en
tags:
  - synthetic
  - quantitative-reasoning
  - tool-use
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: validation.jsonl
      - split: test
        path: test.jsonl
---

# LLM Reasoning v2 benchmark

These 5,200 synthetic tasks cover portfolio risk, option quotes, Sharpe ratios, look-ahead audits, hedging, multiple testing, statistical code review, and recovery from stale data requests. The same eight families appear in every split.

| Split | Tasks | Per family | Role |
| --- | ---: | ---: | --- |
| Train | 4,000 | 500 | Fitting and demonstrations |
| Validation | 400 | 50 | Prompt and training decisions |
| Test, ID | 400 | 50 | New inputs under the training workflow |
| Test, OOD | 400 | 50 | An unseen rule or input regime |

The held-out changes include monthly risk budgets on weekly prices, two-sided dividend-paying put quotes, round-trip fees and annual cash rates, delayed signal publication, notional hedge caps, Holm correction on mixed-unit returns, unit bugs in dispersion code, and feeds whose quote currency unit has changed.

The public files contain task IDs, prompts, answer field types and tolerances, family and workflow labels, layout, and a hash of the numerical inputs. Filter the test split on `distribution` to separate ID and OOD. Synthetic workflow labels describe the evaluation groups. The model receives the task text and the same calculator inventory for every tool-enabled question. Prompts can include code snippets for review. They are strings.

```python
from pathlib import Path

from datasets import load_dataset

root = Path("data/v2")
if not root.is_dir():
    root = Path(".")
files = {split: str(root / f"{split}.jsonl") for split in ("train", "validation", "test")}
benchmark = load_dataset("json", data_files=files)
ood = benchmark["test"].filter(lambda row: row["distribution"] == "ood")
```

Reference answers and replayable call procedures are stored under `references/` and `procedures/`. A correction task's task-local feed is part of its procedure and is only accessible through the tool interface during inference. The references use separate calculations. The calculator-based solver uses structured input and workflow routing to validate the benchmark.

Run `uv run --no-sync python -m llm_reasoning.study.benchmark verify` from the repository root. To regenerate, pass `generate --root <new-directory>`. The manifest has the generation seed and SHA-256 of every split file. The repository contains the original V1 benchmark at `data/benchmark`.

These tasks cover deliberately defined conventions and limited workflows. They contain no real prices, customer records, or trading recommendations. Results apply to this synthetic evaluation and its stated inference budget.
