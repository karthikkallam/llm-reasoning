---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: peft
tags: [quantitative-research, tool-use]
---

# LLM Reasoning GRPO

This adapter starts from the project's SFT weights and continues for 50 GRPO steps with four rollouts per task. The reward scores the submitted fields and penalizes invalid calls.

The base revision is `c1899de289a04d12100db370d81485cdf75e47ca`. Load the adapter over that revision of Qwen3-0.6B. The inference commands apply the same prefix-preserving chat template used in training.

This run used MPS and completed 50 optimizer steps. It solved 43 of 80 tool-enabled validation tasks. The validation run uses task variants outside the training split.

With the training dependencies installed, run one validation case per task family from the repository root.

```sh
uv run --no-sync llm-reasoning evaluate --condition grpo_tools --grpo-adapter adapters/grpo \
  --split validation --cases-per-family 1 --output runs/grpo-check
```

The exact configuration and training metrics are available in the [training record](https://github.com/karthikkallam/llm-reasoning/blob/main/results/training/grpo.json). See the [project repository](https://github.com/karthikkallam/llm-reasoning) for the held-out comparison, local inference, and model export.
