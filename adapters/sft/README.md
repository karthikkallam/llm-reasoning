---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: peft
tags: [quantitative-research, tool-use]
---

# LLM Reasoning SFT

This rank-8 LoRA adapter ran for one epoch over 800 synthetic research problems. Half of the examples use direct answers and half use checked tool trajectories.

The base revision is `c1899de289a04d12100db370d81485cdf75e47ca`. Load the adapter over that revision of Qwen3-0.6B. The inference commands apply the same prefix-preserving chat template used in training.

This run used MPS and completed 100 optimizer steps. It solved 41 of 80 tool-enabled validation tasks. The validation run uses task variants outside the training split.

With the training dependencies installed, run one validation case per task family from the repository root.

```sh
uv run --no-sync llm-reasoning evaluate --condition sft_tools --sft-adapter adapters/sft \
  --split validation --cases-per-family 1 --output runs/sft-check
```

The exact configuration and training metrics are available in the [training record](https://github.com/karthikkallam/llm-reasoning/blob/main/results/training/sft.json). See the [project repository](https://github.com/karthikkallam/llm-reasoning) for the held-out comparison, local inference, and model export.
