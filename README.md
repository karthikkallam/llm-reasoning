# Post-Training LLMs for Tool-Augmented Reasoning

This study measures how supervised fine-tuning and GRPO change Qwen3's ability to solve synthetic finance and statistics problems with calculators. One pass over 1,536 verified trajectories brought Qwen3-1.7B to **190 of 512 exact solutions** on a fresh holdout, compared with **80** for the upstream 1.7B checkpoint and **148** for upstream 4B.

[Research brief (PDF)](docs/v3/research-brief.pdf) · [Solved two-tool walkthrough](docs/v3/demo.md) · [Full report](docs/v3/report.md)

```sh
uv sync --locked
uv run --no-sync llm-reasoning smoke
uv run --no-sync llm-reasoning verify --data data/v3
```

The smoke test runs a causal backtest. Verification checks the 5,200 prompts, independent answers and tool procedures. Both commands run on CPU without model weights.

## Findings

| Checkpoint | Exact / 512 | Familiar / 256 | Shifted / 256 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| Upstream 1.7B | 80 | 73 | 7 | 2.82 |
| Upstream 4B | 148 | 100 | 48 | 4.12 |
| 1.7B supervised | **190** | **153** | 37 | 5.32 |
| 1.7B continued supervision | 183 | 152 | 31 | 6.55 |
| 1.7B GRPO | 187 | 153 | 34 | 6.09 |

Every checkpoint used one verified training demonstration and the same calculator and decoding budgets on an RTX 4090. The supervised model led overall and used 4,818 MiB of sampled device memory against 10,489 MiB for 4B. Upstream 4B led on shifted workflows, particularly recovery from changed feed units, and had lower median latency. On the selected curriculum, native GRPO had three tied reward groups in 16 updates in both seeds. The held-out results show no clear gain from GRPO over continued supervision or the original supervised checkpoint. [Matched results](results/v3/heldout-summary.json), [Resource records](results/v3/cuda-final-resources/summary.json)

A paired development pilot isolated the feed failure. Copying the tool's retry metadata recovered all 32 cents-denominated reads and yielded 15 exact answers. The other 17 answers used the retrieved close in cents where the task required dollars. [Feed recovery pilot](docs/feed-recovery.md#development-pilot-results)

[Executed notebook](notebooks/study-v3.ipynb) · [Technical learning guide](docs/v3/learning-guide.md) · [Experiment ledger](docs/v3/progress.md) · [V3 release and downloads](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.4.0)

## Benchmark

V3 reuses the 4,000 training and 400 validation tasks from V2 and adds 800 fresh test cases. The frozen 512-task panel covers eight families and two regimes. Examples include pricing an option from estimated volatility, replaying a strategy causally, correcting multiple tests, and retrying a feed with the unit returned in an error. The workflow audit checks which observations were available before each tool call and whether their values reached later calls and final answers. [Dataset card](data/v3/README.md), [Experiment protocol](docs/v3/protocol.md)

The earlier data, adapters, and results are available with their releases. [V1 study](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.2.0), [V2 study](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.3.0)

## Run the trained adapter

```sh
uv sync --locked --extra training
release=https://github.com/karthikkallam/llm-reasoning/releases/download/v0.4.0
archive=sft-tools-1536-42-adapter.tgz
mkdir -p runs/v3/artifacts
(
  set -eu
  cd runs/v3/artifacts
  curl --fail --location --remote-name "$release/$archive"
  curl --fail --location --remote-name "$release/SHA256SUMS"
  awk -v name="$archive" '$2 == name' SHA256SUMS | shasum -a 256 -c -
  mkdir -p sft-tools-1536-42
  tar -xzf "$archive" -C sft-tools-1536-42
) &&
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --suite v3 --model 1.7b --adapter runs/v3/artifacts/sft-tools-1536-42/adapter \
  --device auto --split validation --per-family 1 --condition tool_shot \
  --tokens 640 --output runs/v3/example
```

The runner downloads the pinned Qwen3 checkpoint on first use. Pass `--model-path` to reuse a local snapshot. Trials are saved individually and resume with the same configuration. The precomputed summaries can be reconstructed on CPU from the raw transcripts. [Reproduction instructions](docs/v3/report.md#reproduce-the-analysis), [Model card](adapters/v3-sft/README.md)

## Serve and verify

The serving guide uses the released V3 adapter with FastAPI and vLLM on Linux. It includes a validation request that passes a volatility observation into the position-sizing tool and grades the resulting answer. MCP exposes the stateless calculators, and the Harbor tasks cover option pricing and causal backtest grading. [V3 serving guide](docs/serving.md) · [Harbor tasks](harbor)

Code and adapters are Apache 2.0. The synthetic tasks are CC0 1.0. [Code license](LICENSE), [Dataset license](data/LICENSE)
