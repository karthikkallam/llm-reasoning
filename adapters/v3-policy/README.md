---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - tool-use
  - quantitative-reasoning
  - grpo
---

# Qwen3-1.7B continuation and GRPO checkpoints

These four adapters continue the seed-42 supervised checkpoint on the same 16 training prompts and update count, with training seeds 42 and 77 for each objective. All use Qwen3-1.7B at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The supervised control uses verified assistant calls and answers. GRPO samples eight rollouts per task, rewards correct answers and useful workflows, and regularizes against the original supervised checkpoint with a KL coefficient of 0.01. [Original adapter](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/adapters/v3-sft/README.md), [Matched training records](https://github.com/karthikkallam/llm-reasoning/tree/v0.4.0/results/v3/policy-training)

| Checkpoint | Exact validation / 128 | Exact holdout / 512 |
| --- | ---: | ---: |
| Continued SFT, seed 42 | 75 | 183 |
| GRPO, seed 42 | 74 | 187 |
| Continued SFT, seed 77 | 79 | Development repeat |
| GRPO, seed 77 | 78 | Development repeat |

The original supervised checkpoint solved 190 of the same 512 holdout tasks. The paired difference between GRPO and continued SFT was +0.78 percentage points, with a 95% interval from −0.78 to +2.34 points. Each policy fit had three tied reward groups in 16 steps. These checkpoints support controlled analysis of additional optimization on a small, selected training curriculum. [Independent test analysis](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/results/v3/heldout-summary.json), [Limitations](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/docs/v3/report.md#limits-of-the-comparison)

Download the desired `*-adapter.tgz` from the release. Extract the archive and pass its `adapter` directory to `llm_reasoning.study.evaluate` with `--suite v3 --model 1.7b --condition tool_shot`. The `*-resume.tgz` archives also include the saved optimizer, scheduler, random state and trainer state. The GRPO archives include the frozen reference adapter for the KL term. [Release assets and digests](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.4.0)
