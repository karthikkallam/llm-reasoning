---
pretty_name: LLM Reasoning v3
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

# LLM Reasoning v3 benchmark

These 800 fresh cases use the eight V2 workflow families. Each family has 50 familiar cases and 50 cases with a shifted workflow. The seed is `2026120303`. The manifest binds the test prompts, independent references, and executable procedures to the original V2 training and validation corpus. The test task IDs begin at 3000 within each family.

| Split | Tasks | Use |
| --- | ---: | --- |
| Train | 4,000 | Supervised examples, policy rollouts and demonstrations |
| Validation | 400 | Prompt, objective and checkpoint selection |
| Test, ID | 400 | New values under the familiar workflow |
| Test, OOD | 400 | A shifted rule, representation or input regime |

Training and validation use the unchanged V2 data. The 512-task primary panel was sampled before model selection, with 32 tasks per family and regime. Its 800-case source split is available in full. Tasks contain synthetic prices and returns, statistical tests and code-review snippets represented as text. A row includes its prompt, the required answer fields and tolerances, workflow labels, and a hash of the inputs. [Panel](https://github.com/karthikkallam/llm-reasoning/blob/study-v3/configs/v3/test-panel.json), [Experiment protocol](https://github.com/karthikkallam/llm-reasoning/blob/study-v3/docs/v3/protocol.md)

The packaged dataset contains the prompt files at its root and a receipt tying them to both frozen manifests. Load it with `load_dataset("json", data_files={split: f"{split}.jsonl" for split in ("train", "validation", "test")})` from the package directory. The repository contains the references and deterministic procedures for grading. During an episode, the model sees a prompt, the calculator schemas and its own calculator observations.

```sh
uv run --no-sync llm-reasoning verify --data data/v3
uv run --no-sync python -m llm_reasoning.study.benchmark freeze-holdout --root /tmp/llm-reasoning-v3
```

The generator checks task IDs, normalized input fingerprints, and prompt strings against the original V2 corpus. The verification command recalculates answers independently and replays the stored procedures. The evaluation domain is limited to synthetic workflows with fixed answer contracts. The data are released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
