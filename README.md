# Post-Training LLMs for Tool-Augmented Reasoning

How much can a small language model learn from checked calculator traces? This project evaluates Qwen3 on synthetic quantitative finance and statistics problems, with a focus on what changes after supervised fine-tuning and group-relative reinforcement learning.

```sh
uv sync --locked
uv run --no-sync llm-reasoning smoke
uv run --no-sync llm-reasoning verify --data data/v2
```

The smoke test runs a causal backtest and checks its answer. V2 verification checks all 5,200 prompts, reference answers, and tool procedures. These commands run on CPU without model weights.

## Findings

| Configuration | Exact tasks | Correct fields |
| --- | ---: | ---: |
| Upstream 0.6B with tools | 0/256 | 75/768 |
| Upstream 0.6B with a tool demonstration | 4/256 | 142/768 |
| V2 SFT | 0/256 | 135/768 |
| Continued SFT | 3/256 | 156/768 |
| V2 GRPO | 0/256 | 133/768 |

All three V2 adapters recovered the 32 quote feeds in this panel. The supervised checkpoint matched every expected calculator step on 46 tasks and completed zero final solutions. The transcripts include cases where the model obtained the correct values and used them incorrectly in its final answer. [Held-out results](results/v2/heldout-summary.json)

On the same 32 test tasks with a checked tool demonstration, Qwen3-4B solved 13, 1.7B solved four, and supervised 0.6B solved one. Median latency was 37.83, 16.12, and 5.40 seconds, respectively. [Scale results](results/v2/scale-summary.json)

In V1, SFT with tools solved 66/160 tasks and GRPO solved 64/160. The V2 analysis independently regraded all 960 archived trials and investigated why reward ties suppressed updates. [V1 release](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.2.0)

[Research report](docs/v2/report.md) · [Executed notebook](notebooks/study-v2.ipynb) · [Technical learning guide](docs/v2/learning-guide.md) · [Experiment ledger](docs/v2/progress.md) · [Release downloads](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.3.0)

## Benchmark

V2 contains 4,000 training tasks, 400 validation tasks, and 800 test tasks split evenly between in-distribution and out-of-distribution conditions. Cases include estimating volatility before pricing an option, replaying a causal strategy before calculating Sharpe, applying familywise inference corrections, and recovering a closing-price feed. The grader checks every requested field. The tool audit separately checks routing, argument values, unit conversions, and recovery. [V2 dataset card](data/v2/README.md)

The V1 data, adapters and results are preserved in their original directories and at the V1 release tag. V2 experiments use separate paths and a fresh test set.

## Run the trained adapter

```sh
uv sync --locked --extra training
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --adapter adapters/v2-sft --device auto --split validation \
  --per-family 1 --condition tools --tokens 640 --output runs/v2/example
```

The runner downloads the pinned Qwen3 checkpoint on first use. Pass `--model-path` to reuse a local snapshot. Trials are saved individually and can resume with the same configuration. The training entry points, offline audit commands, and hardware measurements are in the [research report](docs/v2/report.md).

## Serve and verify

Export a merged adapter and start FastAPI and vLLM on a Linux Docker host. MCP exposes the stateless analytical calculators. Two Harbor tasks exercise the option and causal-backtest verifiers. [Serving instructions](docs/serving.md), [Harbor tasks](harbor)

```sh
uv run --no-sync llm-reasoning export-model \
  --adapter adapters/v2-sft --output models/llm-reasoning
LLM_REASONING_DATA_DIR=data/v2 docker compose up --build --wait
curl --fail --silent http://127.0.0.1:8000/v1/tasks/validation-revision-000
```

Code and adapters are Apache 2.0. The synthetic tasks are CC0 1.0. [Code license](LICENSE), [Dataset license](data/LICENSE)
