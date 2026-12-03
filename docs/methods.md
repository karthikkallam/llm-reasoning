# Methods

## Questions and references

The volatility definition is the sample standard deviation of consecutive log price ratios times the square root of periods per year. Sharpe ratios use arithmetic excess returns over the specified fixed periodic cash return and a sample standard deviation. The option family uses European Black–Scholes with continuous dividends and a five-cent fair-price band around the theoretical price. [Black and Scholes, 1973](https://doi.org/10.1086/260062)

The causal backtest starts flat. The position applied to period `t` comes from the signal published at the end of `t−1`. Costs are proportional to absolute position turnover and the strategy compounds simple net returns. The exposure tasks use signed dollar notionals and round the hedge to whole contracts, with half contracts rounded away from zero. The hypothesis task uses the two-sided unequal-variance test. [Welch, 1947](https://doi.org/10.1093/biomet/34.1-2.28)

The grader uses exact match for categorical, boolean, and integer fields. Decimal fields are accepted within an absolute tolerance of `0.000051` so four-place rounding is sufficient. A task requires all its fields and rejects extra fields. Field accuracy counts the fraction of requested fields matched. The reference solvers use independent calculation paths, including forward-form option pricing, a scalar causal replay, decimal hedge arithmetic, and SciPy's Welch test. The tools use vectorized time series and their own formulas.

Both audit families mix flawed and clean examples. The revision family gives the model an error actually produced by tool validation and the original task inputs needed to fix it. The agent records whether its own later calls succeeded. The error and the submission acknowledgment contain no information about answer correctness.

## Protocol

Each evaluation uses the same pinned Qwen checkpoint and test rows, with thinking disabled and seeded sampling. The few-shot condition uses two examples per family selected from training by fixed row index. All conditions allow 512 generated tokens per task. A tool-enabled condition may split them across up to four model turns and three calls.

| Condition | Weights | Demonstrations | Tools |
| --- | --- | --- | --- |
| Base zero-shot | Base | 0 | No |
| Base few-shot | Base | 2 | No |
| Base with tools | Base | 0 | Yes |
| SFT zero-shot | SFT | 0 | No |
| SFT with tools | SFT | 0 | Yes |
| GRPO with tools | SFT → GRPO | 0 | Yes |

SFT uses one epoch over 400 direct responses and 400 verified tool trajectories. Only assistant tokens contribute to the loss. LoRA targets the query and value projections with rank 8 and alpha 16. Training checkpoints and validation grades are recorded separately from test results. [TRL SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)

GRPO starts from those LoRA weights. It draws four responses per training prompt for 50 optimizer steps, with fresh tool state for each response. Its reward is `clip(0.8 × full_credit + 0.2 × field_accuracy − 0.05 × invalid_calls, 0, 1)`. Correctness comes from the same grader as the benchmark. Valid tool calls help through the data they return. [TRL GRPO Trainer](https://huggingface.co/docs/trl/v1.18.0/en/grpo_trainer)

## Reading the numbers

Tool validity is successful calls divided by attempted calls. The results also report analytical calls separately from `submit_answer`. A valid call can contain the wrong series or the wrong annualization, so trace review is needed to interpret validity. The accuracy confidence intervals resample matched tasks within family 2,000 times. They describe uncertainty across these fixed synthetic cases for one set of trained weights and one decoding seed.

The splits cover a small set of fixed templates. The tools implement useful primitives for some families, so performance can depend on copying arguments and combining outputs. The static audit labels, synthetic market assumptions, and public reference answers limit claims about live financial research or performance on new task families.
