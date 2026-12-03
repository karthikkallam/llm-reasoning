# Held-out study

The study covers 960 attempts across six conditions and 160 tasks. All attempts were scored. Runs used Qwen3-0.6B in non-thinking mode, PyTorch 2.15.0 on an Apple M2 Pro, and inference seed 42. Each condition's `settings.json` records the dataset fingerprint, adapter hash, and task IDs.

![Held-out accuracy and paired differences](accuracy.png)

| Condition | Solved | Field accuracy | Valid analytical calls | p50 latency | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base zero-shot | 10/160 | 8.33% | — | 0.61 s | 1.67 s |
| Base few-shot | 8/160 | 14.69% | — | 0.71 s | 1.14 s |
| Base with tools | 10/160 | 14.06% | — | 1.11 s | 2.14 s |
| SFT zero-shot | 10/160 | 15.10% | — | 0.48 s | 0.86 s |
| SFT with tools | 66/160 | 52.92% | 157/164 | 4.44 s | 7.74 s |
| GRPO with tools | 64/160 | 51.67% | 148/154 | 4.26 s | 7.53 s |

Analytical calls exclude answer submissions. The JSON summary includes both counts. Latencies cover the entire local agent attempt, including any tool calls and follow-up turns. Serving latency has a separate workload. [Machine-readable summary](study/summary.json), [Serving instructions](../docs/serving.md)

## What changed

- Tool-enabled SFT added 35.0 percentage points over the base tool-enabled condition. The 95% paired bootstrap interval was +30.6 to +39.4 points. Both trained tool users solved all 20 volatility cases and 19 of 20 Welch tests. In the configurations without tools, every solved task was a clean code audit.
- GRPO recovered three tasks that SFT missed and lost five that SFT solved. The 95% interval for the net change, −1.25 points, ran from −5.0 to +1.9. Only 16 of 50 rollout groups had any reward variation. A group with equal rewards supplies no relative reward signal. [GRPO training record](training/grpo.json)
- All 88 calls to the Sharpe calculator by the tool-enabled adapters used the wrong number of periods per year. The prompts specified 52. There were 74 calls with a value of 1 and 14 with a value of 8. The inputs passed the tool's validation, and every Sharpe task still failed.
- The base zero-shot output contained 129 single fenced JSON blocks. Removing them after the run raised field accuracy from 8.33% to 15.63%. It recovered zero full solutions. The strict scores above use the original output.

The notebook walks through a put quote copied into the theoretical price, a portfolio leg omitted from a valid tool call, and a clean signal shift flagged after a correct replay. [Executed notebook](../notebooks/analysis.ipynb)

The intervals describe variation across tasks within these eight synthetic families under one training and decoding seed. The test set is public and the problem variants are finite. A new study should use fresh task groups to measure broader generalization.

Recompute the summary from the saved transcripts and compare it with the committed one.

```sh
uv sync --locked
uv run --no-sync llm-reasoning summarize results/study --output runs/study-check/summary.json
cmp results/study/summary.json runs/study-check/summary.json
```

To execute the notebook locally, install the analysis dependencies and write the executed copy under `runs/`.

```sh
uv sync --locked --group analysis
uv run --no-sync jupyter nbconvert --to notebook --execute \
  --output-dir runs/notebook-check notebooks/analysis.ipynb
```
