---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: peft
tags:
  - tool-use
  - quantitative-reasoning
---

# LLM Reasoning v2 continued-supervision control

This adapter starts from the V2 supervised weights. It received eight additional optimizer updates, each with four verified calculator trajectories drawn from the same eight training task IDs as the first GRPO profiles. The loss trains assistant turns. Verified calculator observations provide conditioning context. [Training settings](../../results/v2/training/continued-sft-42/configuration.json)

The control tests whether more supervised updates from the same initialization account for changes seen after GRPO. It uses Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, non-thinking decoding and the V2 calculator schemas. [Research report](../../docs/v2/report.md), [Base model card](https://huggingface.co/Qwen/Qwen3-0.6B)

On the V2 held-out panel, the control solved three of 256 tasks and answered 156 of 768 fields correctly. It recovered all 32 quote feeds. The three exact solutions were on in-distribution cases. [Held-out traces](../../results/v2/heldout/continued-sft/tools)
