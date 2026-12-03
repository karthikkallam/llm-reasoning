---
pretty_name: LLM Reasoning Quantitative Benchmark v1
license: cc0-1.0
language: [en]
task_categories: [question-answering]
tags: [finance, synthetic, tool-use]
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.jsonl
      - split: validation
        path: data/validation.jsonl
      - split: test
        path: data/test.jsonl
---

# LLM Reasoning Quantitative Benchmark v1

The benchmark consists of synthetic volatility, option, Sharpe, backtest, portfolio, statistical-test, code-review, and revision tasks. Each record has a question, a response schema, and a variant group. Numeric inputs are deliberately small enough to inspect by hand. The benchmark contains 800 training tasks, 80 validation tasks, and 160 test tasks.

Use training for fitting and demonstrations, validation for parameter choices, and test for final reporting. The test split changes task structure or input regime within each family. The reference JSONL and verified tool trajectories are separate artifacts. The split manifest names the groups and gives SHA-256 checksums for the frozen files. [Split manifest](https://github.com/karthikkallam/llm-reasoning/blob/main/data/benchmark/manifest.json)

The release archive includes a `SHA256SUMS` file for the public task files. From a clone, `llm-reasoning verify` also checks the reference answers and training demonstrations against the frozen manifest.

From the repository root, load the task rows with Hugging Face Datasets.

```python
from datasets import load_dataset

tasks = load_dataset(
    "json",
    data_files={
        "train": "data/benchmark/train.jsonl",
        "validation": "data/benchmark/validation.jsonl",
        "test": "data/benchmark/test.jsonl",
    },
)
```

For a Hub distribution, use this card as `README.md` and place the three question files under `data/` as specified by the metadata. The full benchmark and graders stay reproducible from the Git repository.

The data is generated from seeded NumPy samples and deterministic code. It contains neither licensed market history nor participant data. The dataset and its accompanying synthetic references and demonstration records are available under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
