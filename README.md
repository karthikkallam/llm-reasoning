# Post-Training LLMs for Tool-Augmented Reasoning

How much do analytical tools, supervised fine-tuning, and reinforcement learning help a small language model solve unfamiliar problems? This study evaluates Qwen3-0.6B on eight synthetic task families from quantitative finance and statistics. Every answer can be graded from the supplied inputs.

## Quickstart

```sh
uv sync --locked
uv run --no-sync llm-reasoning verify
uv run --no-sync llm-reasoning smoke
```

The smoke test replays a hand-worked backtest. Starting flat and lagging the signals gives period returns of 0%, 4%, and 3%. Compounding them gives `0.0712`. The command prints the tool name, the computed answer, and the grader verdict.

## Study

All six conditions answered the same 160 held-out tasks on an Apple M2 Pro. SFT with tools solved 66 tasks, compared with 10 for the base model with tools available. The base model made zero tool calls. GRPO solved 64 tasks, a paired change of −1.25 percentage points with a 95% interval of −5.0 to +1.9.

| Condition | Tasks solved | Accuracy | Valid tool calls | Median latency |
| --- | ---: | ---: | ---: | ---: |
| Base zero-shot | 10/160 | 6.25% | — | 0.61 s |
| Base few-shot | 8/160 | 5.00% | — | 0.71 s |
| Base with tools | 10/160 | 6.25% | — | 1.11 s |
| SFT zero-shot | 10/160 | 6.25% | — | 0.48 s |
| SFT with tools | 66/160 | 41.25% | 311/318 | 4.44 s |
| GRPO with tools | 64/160 | 40.00% | 301/307 | 4.26 s |

The largest gains came from volatility and Welch-test tasks. The trained models made 88 calls to the Sharpe calculator with the wrong annualization period. No configuration solved a weekly Sharpe task. [Results and traces](results), [Analysis notebook](notebooks/analysis.ipynb)

The generator writes questions, references, and demonstrations to separate files. The agent receives questions and tool observations. Evaluation, reinforcement learning, and the FastAPI scoring endpoint share the same grader.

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

Use Python 3.12 through uv. Both trainers accept `--pilot` for a two-step runtime check. A run records its configuration, stage metrics, and adapter hash. Weights & Biases stores logs locally in offline mode under the `llm-reasoning` project.

```sh
uv sync --locked --extra training
uv run --no-sync llm-reasoning train-sft --output runs/sft
uv run --no-sync llm-reasoning train-grpo --sft-adapter runs/sft/adapter --output runs/grpo
uv run --no-sync llm-reasoning evaluate --sft-adapter runs/sft/adapter \
  --grpo-adapter runs/grpo/adapter --output runs/study
uv run --no-sync llm-reasoning summarize runs/study --output runs/study/summary.json
```

For an existing local copy of the pinned model, add `--model-path /path/to/Qwen3-0.6B` to the training, evaluation, and export commands. The loader verifies the weight hash. The default device is CUDA, then Metal, then CPU as available. On Metal, `PYTORCH_ENABLE_MPS_FALLBACK=1` allows unsupported operations to fall back to CPU. The CUDA-only QLoRA profile uses `uv sync --locked --extra training --extra qlora` and `train-sft --device cuda --qlora`.

Each evaluation condition can resume from its completed tasks. Use `--split validation --cases-per-family 2` and a fresh output directory to check changes before touching the held-out study. The [methods notes](docs/methods.md) cover scoring, the training settings, and what can be inferred from the comparison.

### Try the released adapters

The repository includes the SFT and GRPO weights. Run one validation case per family on each adapter to check the setup.

```sh
uv sync --locked --extra training
uv run --no-sync llm-reasoning evaluate --split validation --cases-per-family 1 \
  --condition sft_tools --condition grpo_tools \
  --sft-adapter adapters/sft --grpo-adapter adapters/grpo \
  --output runs/release-check
```

Downloadable archives include the adapter weights, tokenizers, and three public benchmark splits. [Release assets](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.2.0)

## Serve a trained adapter

Export a merged model, then bring up vLLM and FastAPI on a Linux Docker host. The [serving guide](docs/serving.md) includes CPU and NVIDIA profiles, HTTP and MCP examples, and the latency workload.

```sh
uv run --no-sync llm-reasoning export-model --adapter adapters/grpo --output models/llm-reasoning
docker compose up --build --wait
curl --fail --silent http://127.0.0.1:8000/v1/tasks/test-lookahead-000
```

The [Harbor tasks](harbor) package two hand-worked examples with containerized verifiers.

## License

Code and adapters are Apache 2.0. The synthetic benchmark is CC0 1.0. The base checkpoint is © the Qwen team and distributed under its own Apache 2.0 license. [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
