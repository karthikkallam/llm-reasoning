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
  - synthetic
---

# Qwen3-1.7B for quantitative tool use

This LoRA adapter learns to call typed calculators and compose the checked results into a JSON answer. It uses Qwen3-1.7B at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The study tests synthetic finance and statistics workflows with a fixed set of calculator schemas. [Base model card](https://huggingface.co/Qwen/Qwen3-1.7B)

## Training

Each of the eight task families contributes 192 verified conversation transcripts, for one pass over 1,536 training examples. The supervised targets are tool calls and final answers. Tool responses provide context with the corresponding labels masked from the loss. Training uses rank-16 LoRA across the attention and feed-forward projections, with alpha 32, dropout 0.05, and 17,432,576 trainable parameters. The seed-42 run took 384 optimizer updates on a 24 GB RTX 4090, with a microbatch of one, four accumulation steps, and a learning rate of 0.0001. [Training receipt](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/results/v3/sft-tools-1536-42/training.json)

The primary adapter uses seed 42 and the final checkpoint selected on development data. The weight file has SHA-256 `b433100f54ed47bf69ff38816da4b64262939b81cc2f59ce932d4b01310c399b`. A separate seed-77 fit repeats the training exposure and profile. Their final checkpoints solve 95 and 91 of the same 128 validation tasks with the tools-only prompt. These scores come from the checkpoint selection panel. [Development scores](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/results/v3/validation-summary.json)

## Held-out evaluation

With one verified training demonstration per task, the seed-42 adapter solved 190 of 512 fresh cases, with 895 of 1,536 correct fields and 512 strict submissions. It solved 153 of 256 familiar workflows and 37 of 256 shifted workflows. The paired difference against upstream 1.7B was +21.48 percentage points, with a 95% interval of [18.75, 24.22]. Against upstream 4B the difference was +8.20 points overall, with an interval of [5.08, 11.33]. The larger model led on shifted tasks. The median episode took 5.32 seconds on an RTX 4090 using the unmerged adapter. [Held-out summary](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/results/v3/heldout-summary.json)

## Use with the benchmark

The study runner loads the pinned base and the adapter, supplies the benchmark calculators, and saves the resulting transcripts. Set `--adapter` to the directory containing `adapter_config.json` and `adapter_model.safetensors`. One task per family from the validation split gives an eight-task example.

```sh
uv sync --locked --extra training
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --suite v3 --model 1.7b --adapter /path/to/adapter --device auto \
  --split validation --per-family 1 --condition tool_shot --tokens 640 \
  --output runs/v3/model-card-example
```

The adapter depends on the benchmark's tool contract, answer schema, and non-thinking template. The dataset is synthetic, with predefined units, limits, and tolerance rules. Its results characterize this test environment. Financial deployment and general-purpose tool proficiency require separate evaluation. [Study and reproducibility instructions](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/docs/v3/report.md), [Benchmark card](https://github.com/karthikkallam/llm-reasoning/blob/v0.4.0/data/v3/README.md)
