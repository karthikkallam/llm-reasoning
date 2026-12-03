---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: peft
tags:
  - tool-use
  - quantitative-reasoning
  - synthetic
---

# LLM Reasoning v2 SFT adapter

This rank-eight LoRA adapter uses Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`. It starts from the V1 supervised adapter and updates the query and value projections on 128 selected V2 training tasks. The training set contains 72 verified calculator trajectories and 56 direct answers. Tool observations serve as context and carry no supervised loss.

The full pass finished 64 updates on Apple M2 Pro using PyTorch MPS. On the fixed 32-task V2 validation panel, it solved two tasks with tools and scored 23 of 96 answer fields correctly. It retrieved the replacement data on all four feed-error tasks. The short training seeds and full pass are reported in the study. [Training trace](../../results/v2/training/sft-main-42/training.json), [Benchmark card](../../data/v2/README.md)

On the matched 256-task V2 test panel, the generic tool prompt led to zero exact solutions and 135 of 768 correct fields. The model recovered all 32 quote feeds. With a verified training demonstration it solved two of 64 tasks on the smaller matched scale panel. [Held-out study](../../docs/v2/report.md)

Use non-thinking decoding and the study's calculator schemas. The adapter is intended for research on synthetic quantitative workflows. Model behavior and task accuracy depend on tool access, prompt design, and the run budget. The base model is distributed under its own Apache 2.0 license. [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B)
