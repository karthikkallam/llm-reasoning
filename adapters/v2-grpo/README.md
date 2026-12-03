---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: peft
tags:
  - tool-use
  - quantitative-reasoning
  - grpo
---

# LLM Reasoning v2 GRPO adapter

This rank-eight LoRA adapter starts from the V2 supervised Qwen3-0.6B checkpoint. It trained for eight updates on eight distinct V2 training tasks, with four isolated rollouts per task. The reward gives credit for verified answers and semantically correct tool arguments. A frozen copy of the supervised initialization supplies the KL reference with coefficient 0.02. [Training settings](../../results/v2/training/grpo-kl-42/configuration.json)

On the 32-task MPS validation panel this adapter solved two tasks and answered 24 of 96 fields correctly. The supervised initialization also solved two tasks and answered 23 fields correctly. The predeclared selection rule used exact solutions, then field accuracy, then fewer updates. [Research report](../../docs/v2/report.md)

The selected adapter solved zero of 256 V2 test tasks and answered 133 of 768 fields correctly. It recovered all 32 quote feeds. The release preserves this checkpoint and the underlying rollouts as a negative policy-optimization result. [Held-out transcripts](../../results/v2/heldout/v2-grpo/tools)

Use non-thinking decoding, the shared V2 calculator schemas and Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. The adapter is intended for research on synthetic quantitative workflows with bounded calculator access. [Base model card](https://huggingface.co/Qwen/Qwen3-0.6B), [Dataset card](../../data/v2/README.md)
