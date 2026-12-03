# QuantLab

Do tools and post-training help a small language model solve quantitative research problems it hasn't seen before? QuantLab tests that question with Qwen3-0.6B on eight synthetic task families. Every answer can be graded from the supplied inputs.

## Quickstart

```sh
uv sync --locked
uv run --no-sync quantlab verify
uv run --no-sync quantlab smoke
```

The smoke test replays a hand-worked backtest. Starting flat and lagging the signals gives period returns of 0%, 4%, and 3%. Compounding them gives `0.0712`. The command prints the tool response and the grader verdict.

## Study

The experiment holds the Qwen3-0.6B checkpoint, prompt protocol, token budget, and 160 test tasks fixed. The six runs vary access to examples, access to tools, or post-training. The [results](results) include per-task transcripts and paired accuracy differences.

## Benchmark design

The frozen dataset has 800 training, 80 validation, and 160 test tasks. Each split covers all eight families. The split is by problem variant and input regime.

| Family | Training variants | Held-out variant |
| --- | --- | --- |
| Realized volatility | Daily closes | Weekly closes with larger price moves |
| Option quotes | Near-the-money calls | Dividend-paying puts |
| Sharpe ratio | Daily strategies with zero cash return | Weekly strategies with nonzero cash return |
| Look-ahead bias | Audit of a position shift | Audit of a centered rolling window |
| Portfolio hedging | Long cash equities | Long and short positions with contract multipliers |
| Hypothesis test | Balanced samples | Unequal group sizes and variances |
| Statistical code review | Sample versus population standard deviation | Bonferroni multiple-testing correction |
| Revision | Invalid closing price feedback | Invalid hedge multiplier feedback |

The generator pins the random streams by split and family. The [dataset card](data/README.md) describes the JSONL layout and release checksums. Inputs are synthetic. References and training demonstrations are stored apart from what the model sees at evaluation time.

## Reproduce the study

Use Python 3.12 through uv. Both trainers accept `--pilot` for a two-step runtime check. A run records its configuration, stage metrics, and adapter hash. Weights & Biases stores logs locally in offline mode.

```sh
uv sync --locked --extra training
uv run --no-sync quantlab train-sft --output runs/sft
uv run --no-sync quantlab train-grpo --sft-adapter runs/sft/adapter --output runs/grpo
uv run --no-sync quantlab evaluate --sft-adapter runs/sft/adapter \
  --grpo-adapter runs/grpo/adapter --output runs/study
uv run --no-sync quantlab summarize runs/study --output runs/study/summary.json
```

For an existing local copy of the pinned model, add `--model-path /path/to/Qwen3-0.6B` to the training, evaluation, and export commands. The loader verifies the weight hash. The default device is CUDA, then Metal, then CPU as available. On Metal, `PYTORCH_ENABLE_MPS_FALLBACK=1` allows unsupported operations to fall back to CPU. The CUDA-only QLoRA profile uses `uv sync --locked --extra training --extra qlora` and `train-sft --device cuda --qlora`.

Each evaluation condition can resume from its completed tasks. Use `--split validation --cases-per-family 2` and a fresh output directory to check changes before touching the held-out study. The [methods notes](docs/methods.md) cover scoring, the training settings, and what can be inferred from the comparison.

## Serve a trained adapter

Export a merged model, then bring up vLLM and FastAPI on a Linux Docker host. The [serving guide](docs/serving.md) includes CPU and NVIDIA profiles, HTTP and MCP examples, and the latency workload.

```sh
uv run --no-sync quantlab export-model --adapter runs/grpo/adapter --output models/quantlab
docker compose up --build --wait
curl --fail --silent http://127.0.0.1:8000/v1/tasks/test-lookahead-000
```

The [Harbor tasks](harbor) package two hand-worked examples with containerized verifiers.

## License

Code and adapters are Apache 2.0. The synthetic benchmark is CC0 1.0. The base checkpoint is © the Qwen team and distributed under its own Apache 2.0 license. [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
