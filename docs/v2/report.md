# What small models learn from calculator traces

We revisited the original post-training study with a compositional benchmark, matched decoding controls, and independent trace grading. The V1 result established a large interaction between supervised fine-tuning and tool access. V2 tests whether those gains survive when a model has to extract units, pass intermediate values between calculators, recover from a feed error, and interpret the resulting observations. It also measures which changes to sampling and reward produce training signal.

The V2 supervised and GRPO checkpoints each solved zero of 256 compositional test tasks. Both recovered all 32 quote feeds. Continued supervision solved three tasks, and the upstream model with a checked tool demonstration solved four. Model size changed the outcome on the smaller matched panel. Qwen3-4B solved 13 of 32 tasks at 37.83 seconds median latency. Supervised 0.6B solved one of those tasks at 5.40 seconds.

## Validation findings

On 32 V2 validation tasks, neither the plain nor the stronger prompt elicited a schema-conforming answer from upstream 0.6B. Constraining JSON raised that to 32/32, with 20 of 96 fields correct and zero exact solutions. Supplying verified observations to the same constrained decoder yielded 47 correct fields and one exact solution. The short SFT checkpoint with the same observations got 48 fields and three exact solutions. The thinking-mode condition solved zero tasks and exhausted 640 generated tokens on 28/32. The allowed output structure and the evidential inputs explain more of the field-level change on this panel than the switch from upstream weights to the short adapter.

With one family-matched demonstration, the 0.6B and 1.7B upstream models solved 0/32 and 9/32. The short V2 SFT model solved 1/32 with the same demonstration. It matched 15 of 63 expected calculator steps, compared with one for upstream 0.6B and 27 for 1.7B. Median latency was 1.89 seconds for upstream 0.6B, 5.16 seconds for short SFT, and 15.91 seconds for upstream 1.7B. These are validation measurements with one decoding seed. [Matched validation transcripts](../../results/v2/validation)

The two 24-step SFT seeds both solved 0/32 with tools and matched nine expected steps. Each recovered all four feeds. The complete supervised pass scored two exact solutions and 23 correct fields with the same tool setup. The shorter arms had eight correct fields each. This selected the full-pass checkpoint as the initializer for policy training. The full pass saw 128 training cases instead of 48 and used a longer learning-rate schedule.

The short-SFT validation traces exposed a point of failure after successful recovery. On one case the model retrieved the correct last close and calculated the requested volatility, then used null for the error code. On another it named the correct error and volatility but copied the first price in the array. We applied a JSON grammar only once the three-call budget was exhausted. The first three invocations were identical on all 20 paired cases that reached that budget. Format conformance rose from 9/32 to 24/32 and field correctness from 8/96 to 13/96. Exact solutions stayed at zero. The intervention changes the legal final strings while the numeric inference problem remains.

## Research design

### What the first study showed

The V1 study evaluated six conditions on the same 160 unfamiliar quantitative tasks. The base 0.6B model solved 10 with or without calculator access and made zero analytical calls. Supervised fine-tuning without tools also solved 10. The supervised adapter with tools solved 66, and GRPO with tools solved 64. The paired GRPO change was −1.25 percentage points with a 95% task bootstrap interval of −5.0 to +1.9 points. [Original study and artifacts](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.2.0)

Reconstructing all 960 submissions from the saved turns reproduced the recorded grades. The base model's direct zero-shot response parsed on 30/160 tasks. The supervised model's direct response parsed on 160/160 tasks. Both solved 10. A diagnostic parser recovered an unambiguous embedded answer from 102 additional base responses. None became a full solution. In the tool-enabled comparison, the supervised model supplied every expected calculator argument on 78/160 tasks and solved 56 of those 78. The SFT and GRPO models made 88 analytical Sharpe calls on weekly tasks. All passed the schema. Seventy-four calls used one period per year and 14 used eight. The task required 52. No call had the complete expected arguments. These observations separate output conformance, calculator uptake, and numerical grounding.

In the GRPO log, 34 of 50 optimizer steps had zero group reward variance, and these were exactly the steps with zero gradient norm. Of the tied steps, 24 had constant reward 1.0, four had 0.1, and six had zero. Tied groups averaged 266.5 generated tokens, compared with 309.8 for varying groups. The completion-clipping fraction was 8.1% in tied groups and 28.1% in varying groups. These are descriptive differences. The log has no randomized intervention separating prompt difficulty from clipping. [V1 independent audit](../../results/v2/v1-audit.json)

### Follow-up benchmark

The V2 corpus has 4,000 training, 400 validation, and 800 test cases. Each split covers volatility-based sizing, option valuation, fee-aware Sharpe, causal replay, hedge limits, familywise hypothesis tests, statistical code review, and recovery from a stale data request. The test set balances 400 fresh in-distribution cases with 400 cases requiring a changed convention or workflow. Examples of shifts include monthly risk budgets, puts with dividends, weekly returns with round-trip costs, delayed signal release, caps on gross hedge notional, Holm correction, unit bugs, and an unexpected quote unit.

Composition uses actual intermediate values. An option case feeds estimated volatility into the next calculator. A Sharpe case feeds the replayed net returns into the Sharpe calculation. The correction case can execute an initial failing request, retry with returned metadata, and apply a calculator to the returned series. A no-tool condition has no way to retrieve those task-local prices. We report this as a design limitation when comparing tool access.

The independent reference code uses separately written NumPy, SciPy and standard-library calculations, including a direct cash-flow loop and a hedge search over feasible integer orders. A second solver uses the calculators with typed inputs and a known workflow. It agreed on 5,200/5,200 cases. It is a check of the benchmark construction. Our text baseline reads the public prompts on the two risk-calculation families and solves them using title-independent field contracts and documented input patterns. Its denominator includes all other tasks as uncovered. Black–Scholes, Welch's test, and the Sharpe ratio follow their stated mathematical conventions. [Benchmark card](../../data/v2/README.md), [Black and Scholes](https://doi.org/10.1086/260062), [Welch](https://doi.org/10.1093/biomet/34.1-2.28), [Sharpe](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm)

### Evaluation and uncertainty

The model sees a task prompt and whichever tools its condition enables. Few-shot demonstrations are from the training split. The Qwen3 checkpoints and hashes are pinned. We compare thinking and non-thinking with the same generated-token allotment. Schema constraints mask invalid next tokens using only public field names, types, and categorical choices. The constrained arm cannot recover numerical truth by construction. An observation arm supplies correct intermediate values as an attribution diagnostic and measures the ability to produce a correct answer when extraction and routing have been removed. [Qwen3](https://arxiv.org/abs/2505.09388), [JSONSchemaBench](https://arxiv.org/abs/2501.10868)

A task is solved when every field passes its type/value check and there are no extra fields. Tool selection, argument leaf coverage, correct numeric leaves, unit-bearing fields, and exact expected calls are measured separately. A one-to-one alignment pairs repeated uses of the same calculator with the best matching expected steps. Numeric arguments use a relative tolerance of $5\times10^{-5}$ and an absolute tolerance of $5\times10^{-7}$. A harmless alternative convention may fail to match a reference argument even when it gives an equivalent number. Final-answer grading is independent of that match. We use complete correct calls followed by correct answers as an observation-interpretation proxy. For dynamic feed tasks, we report successful recovery conditional on receiving the actionable error.

The paired test panel was fixed before model fitting. Paired percentile intervals use 10,000 bootstrap resamples within family and distribution. The intervals quantify task sampling variability for the specific checkpoints and seeds. After seeing few disagreements between several arms, we added the exact conditional McNemar test as a sensitivity check. It tests the direction of discordant pairs under a binomial null with probability one half. The reported p-values are two-sided and unadjusted. Small validation panels and additional pilot contrasts are exploratory. [Protocol](protocol.md), [Test panel](../../configs/study/test-panel.json), [Bootstrap methods](https://doi.org/10.1214/aos/1176344552), [Matched binary tests](https://doi.org/10.1186/1471-2288-13-91)

### Post-training

The SFT objective is masked next-token prediction with rank-eight LoRA over query and value projections. The V2 adapters initialize from the published V1 supervised weights. Training tool observations are context with no supervised loss. Actual V2 GRPO runs use the same analytical handlers as inference. TRL formats their callable descriptions separately, so schema wording can differ from the SFT and inference templates. Supported names, required arguments and tool observations are checked by tests. [LoRA](https://arxiv.org/abs/2106.09685), [TRL GRPO documentation](https://huggingface.co/docs/trl/v1.18.0/en/grpo_trainer)

The GRPO reward starts with 0.8 for a solved task and up to 0.2 for correct fields. An invalid call costs 0.05, excluding scripted actionable feed errors. The semantic arm offers up to 0.2 additional credit on incomplete tasks based on correct calls and arguments, with additional weight on units. Credits are bounded and duplicate calls receive no extra credit. We examine fixed-policy groups before taking gradients, then compare trained policies on validation. The KL arm uses a frozen copy of the V2 supervised initialization. Continued SFT controls for more updates given supervised calculator trajectories. [DeepSeekMath](https://arxiv.org/abs/2402.03300), [DAPO](https://arxiv.org/abs/2503.14476)

### A fixed-policy check on V1 ties

We generated eight responses for each of eight training prompts from the V1 supervised adapter. The first four responses form the four-rollout group. At the original sampling settings, both group sizes tied on 4/8 prompts, all at full reward. Eight samples used 10,471 generated tokens versus 5,310 for four. Wider sampling reduced the tie count to 3/8 at both group sizes. It produced 24 distinct per-prompt trajectories across the eight-rollout groups versus 18 at the original settings. Exact solutions were 42/64 and 43/64. Semantic reward gave the same tie counts on these V1 groups. The result points to saturation on easy prompts and weak benefits from spending more on similar draws in this small panel. [V1 probe traces](../../results/v2/probes/v1)

### A distinct V2 failure mode

At the default V2 sampling settings, grade-only rewards tied on 4/8 prompts with either four or eight draws. All four ties were at zero reward. Semantic credit reduced this to 3/8 at both group sizes. The newly untied Sharpe group had rewards spanning just 0.00076, driven by a partly grounded tool call. Treating reward spans below 0.01 as near-ties leaves four of the eight groups without meaningful contrast at that threshold.

Wider sampling with eight draws reduced grade-only ties to 3/8 and semantic ties to 1/8. Two semantic groups still had spans below 0.01 and four were below 0.05. The wider arm solved 0/64 rollouts. The default arm solved 1/64. These numbers separate variation in shaped credit from solving a task. With group normalization, a tiny difference can also receive a substantial standardized advantage. The span thresholds are descriptive sensitivity checks. The optimizer used the recorded reward values without span thresholds. [V2 probe traces and reward spans](../../results/v2/probes/v2)

![Exact tied groups across four sampling settings on V1 and V2](../../results/v2/figures/reward-ties.png)

### Policy update controls

The first two eight-step optimizer runs started from the same weights, drew identical first-group completions, and saw the same eight prompts in the same order. Their group ties were 4/8 for grade-only rewards and 3/8 for semantic credit. In both, the group ties and zero gradient-norm steps matched. With semantic credit plus KL, one group tied at zero reward. It still had a gradient norm of 0.00426 and a logged KL of 0.000523. The zero-advantage group still contributed a regularization gradient. The easy-to-hard treatment also tied on one group. Every arm produced zero exact solves among its 32 training rollouts in these four runs. The relative rewards therefore distinguished partial progress. The held-out comparison evaluates the resulting adapters separately.

On `train-revision-357`, the KL policy handled the feed error, fetched the new series and computed 33.62% annual volatility. Its final answer gave a close of $125.00. The last value in the returned array was $127.58. The grade reward was 0.1333 for two correct fields, and the semantic bonus raised the optimized reward to 0.3333 for the correct calls. Both scores leave a gap to the reward for an exact solution. This trace shows how a model can earn meaningful tool credit while still losing the result at the point of transcription. [KL training rollouts](../../results/v2/training/grpo-kl-42/rollouts.jsonl)

| Training profile | Tied groups | Zero-gradient steps | Model tokens | Wall minutes |
| --- | ---: | ---: | ---: | ---: |
| Grade reward | 4/8 | 4 | 6,647 | 10.0 |
| Semantic reward | 3/8 | 3 | 6,000 | 9.1 |
| Semantic reward and KL | 1/8 | 0 | 6,165 | 10.3 |
| Semantic reward and curriculum | 1/8 | 1 | 7,032 | 9.8 |
| Semantic reward, longer schedule | 3/16 | 3 | 12,075 | 18.0 |
| Wider sampling, eight-rollout pilot | 0/2 | 0 | 2,069 | 4.0 |

All six runs produced zero exact training solutions. Model tokens count generated rollout tokens, excluding tool observations. The runs differ in trajectory lengths, so equal numbers of updates can spend different token budgets. A separate eight-step, eight-rollout attempt stopped after one update while the host was using roughly 16 GiB of swap. Its partial log is available alongside the completed pilot. [Training records](../../results/v2/training), [Cost and reward counts](../../results/v2/training-summary.json)

| Checkpoint on the matched validation panel | Exact tasks | Correct fields | Expected tool steps matched |
| --- | ---: | ---: | ---: |
| V2 supervised initializer | 2/32 | 23/96 | 15/63 |
| Continued SFT | 3/32 | 29/96 | 16/63 |
| Grade reward | 1/32 | 17/96 | 15/63 |
| Semantic reward | 2/32 | 22/96 | 16/63 |
| Semantic reward and KL | 2/32 | 24/96 | 16/63 |
| Semantic reward and curriculum | 2/32 | 22/96 | 16/63 |
| Semantic reward, longer schedule | 2/32 | 22/96 | 15/63 |

The KL checkpoint advanced by one correct field over the initializer and supplied one additional completely correct tool step. It led the policy candidates on field count and was selected under the fixed ranking rule. Exact validation accuracy stayed at two solves. The eight-step midpoint of the 16-step schedule solved one task and got 19 fields. The final checkpoint solved two and got 22. These panel counts allow substantial uncertainty.

Repeating the selected KL profile with seed 77 preserved the schedule and generated 6,272 model tokens across 32 rollouts in 606.3 seconds. Both seeds had one tied group and nonzero gradient norms at all eight updates. Neither produced an exact training solution. The replica also solved two validation tasks, got 24 fields right, and matched 16 expected tool steps. The second seed was reserved for replication on validation. [Seed-77 rollout audit](../../results/v2/training/grpo-kl-77/audit.json), [Validation transcripts](../../results/v2/validation/grpo-kl-77/tools)

The continued-SFT control used four supervised draws per update from the same eight task IDs, starting from the same adapter. Its eight updates took 247.7 seconds on MPS. A separate float32 control reached five updates on an AMD Linux runner, then completed the remaining three in 501.3 seconds on an Intel runner. The restarted fit preserved the five recorded optimizer steps and produced a final checkpoint. The held-out control uses the complete MPS fit. [MPS control](../../results/v2/training/continued-sft-42), [CPU resumption](../../results/v2/training/continued-sft-cpu-resumed/resumption.json)

The parallel float32 Linux validation jobs reached the runner limit in five profiles. The two completed conditions both solved two tasks. The SFT checkpoint took 58.93 seconds median on CPU and 9.21 seconds in the original bfloat16 MPS validation. The GRPO midpoint took 58.41 seconds on CPU and 8.17 on MPS, with one MPS solve. Hardware and precision changed together. These sensitivity runs support the decision to finish the paired model comparisons on the same Mac. [CPU validation records](../../results/v2/cpu-validation)

## The matched 256-task evaluation

| Configuration | Exact ID | Exact OOD | Correct fields | Successful calculator calls | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream 0.6B with tools | 0/128 | 0/128 | 75/768 | — | 1.83 s |
| Upstream 0.6B with a demonstration | 0/128 | 4/128 | 142/768 | 21/33 | 1.92 s |
| V2 SFT | 0/128 | 0/128 | 135/768 | 332/618 | 7.84 s |
| Continued SFT | 3/128 | 0/128 | 156/768 | 357/616 | 8.16 s |
| V2 GRPO | 0/128 | 0/128 | 133/768 | 309/598 | 7.57 s |

The primary comparison includes 1,280 independently regraded transcripts. Every arm used the same 256 task IDs, the same 640-token generation budget and seed 42. The larger-model comparison uses separate nested panels. [Primary metrics and intervals](../../results/v2/heldout-summary.json)

For the upstream 0.6B checkpoint, adding a checked tool trajectory increased conforming submissions from 84 to 220 of 256. It also increased correct fields from 75 to 142 of 768 and led to 33 calculator calls. Exact solutions increased from zero to four. With four discordant tasks, the paired bootstrap estimated a change of +1.56 points [0.39, 3.13], and the exact paired test gave $p=0.125$. This is stronger evidence for a format change than for a general improvement in solving tasks. [Archived upstream traces](../../results/v2/heldout)

The supervised checkpoint made 618 analytical calls with the same tool access and generic prompt. It matched 120 of 501 expected steps and recovered all 32 quote feeds. It matched every expected calculator step on 46 tasks. Zero of those 46 final answers passed all fields, and the aggregate was 135/768 correct fields and 0/256 exact solutions. This identifies a bottleneck downstream of tool access. On recovery tasks the model often used the replacement metadata correctly while reporting the wrong error label or reading the wrong close. [Supervised transcripts](../../results/v2/heldout/v2-sft/tools)

Continued SFT scored 3/256 exact and 156/768 fields, with the same 32 successful feed recoveries. The paired gain over its initializer was +1.17 percentage points [0.00, 2.73], with an exact $p=0.25$. All three solutions occurred in the familiar workflow regime. [Continued-supervision transcripts](../../results/v2/heldout/continued-sft/tools)

GRPO preserved the 32 successful feed recoveries and matched 119/501 expected calculator steps. Its 133 correct fields were two fewer than the initializer's. The GRPO and SFT checkpoints both had zero exact solves, so the empirical paired interval has zero width. The comparison with continued SFT was −1.17 points [−2.73, 0.00], with an exact $p=0.25$. The reward and KL interventions changed training dynamics. The frozen test shows a similar limit on end-to-end reasoning for all three adapted checkpoints. [GRPO transcripts](../../results/v2/heldout/v2-grpo/tools)

![Exact results across the in-distribution and out-of-distribution halves](../../results/v2/figures/heldout-accuracy.png)

## Hardware and precision

The 4B Qwen checkpoint fit at bfloat16 on the 16 GiB Apple M2 Pro. In its eight-case validation feasibility pilot it solved five tasks at a 39.09-second median. The longer latency motivated the prespecified 32-task scale subset. The 1.7B comparison uses a balanced 64-task panel and is also paired on the 4B subset.

### Scaling on matched prompts

Each model received the same family-matched demonstration and a budget of 640 generated tokens per attempt. All reported times in this comparison come from sequential bfloat16 runs on the Mac.

| Configuration | Exact ID | Exact OOD | Correct fields | Median task time | Solves per minute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream 0.6B | 0/32 | 1/32 | 36/192 | 1.95 s | 0.40 |
| Supervised 0.6B | 0/32 | 2/32 | 51/192 | 5.37 s | 0.35 |
| Upstream 1.7B | 7/32 | 1/32 | 65/192 | 16.17 s | 0.47 |

The upstream 1.7B gained 9.38 percentage points over supervised 0.6B on this panel. The bootstrap interval was 4.69 to 15.63 points. There were eight wins and two losses, yielding $p=0.109$ under the exact paired test. The gains came from the training-workflow regime. On the changed workflows the paired change was −3.13 points, with a bootstrap interval from −9.38 to 6.25. Supervision improved some intermediate behaviors of the small model. With the same demonstration, it matched 32/125 expected calls, compared with 7/125 for the upstream 0.6B, and recovered eight of eight feeds. The upstream 1.7B matched 42/125 expected calls and recovered four of eight feeds. [Scale transcripts](../../results/v2/scale)

The 4B checkpoint and the three smaller models were also compared on the same 32 tasks. The 4B advantage over 1.7B was 28.13 percentage points with a paired 95% interval from 18.75 to 37.50 and an exact $p=0.0117$. Its advantage over supervised 0.6B was 37.50 points, with a 95% interval from 28.13 to 46.88 and an exact $p=0.0018$. It solved eight of 16 ID tasks and five of 16 OOD tasks. The 4B run took longer per request and had the highest solved-task throughput because it solved more of the same prompts. The totals are specific to this workload and one decoding seed.

| Configuration on 32 matched tasks | Exact tasks | Correct fields | Median task time | Solves per minute |
| --- | ---: | ---: | ---: | ---: |
| Upstream 0.6B | 0/32 | 19/96 | 1.97 s | 0.00 |
| Supervised 0.6B | 1/32 | 27/96 | 5.40 s | 0.33 |
| Upstream 1.7B | 4/32 | 30/96 | 16.12 s | 0.47 |
| Upstream 4B | 13/32 | 51/96 | 37.83 s | 0.66 |

![Matched comparisons of task accuracy and latency across model sizes](../../results/v2/figures/scale-accuracy-latency.png)

### CPU quantization control

In a separate matched eight-prompt pilot, we quantized linear layers of the upstream 0.6B checkpoint with dynamic INT8 through PyTorch QNNPACK on the Mac CPU. Float32 produced 312 tokens in 46.17 seconds of recorded task time. INT8 produced 311 in 63.03 seconds. Median latency was 5.36 versus 8.12 seconds. Both solved zero tasks. The INT8 arm gave three well-formed submissions against seven in float32. The INT8 latency and format results apply to this QNNPACK build and the small pilot workload. [CPU traces](../../results/v2/validation), [Environment](../../results/v2/environment.json)

### Serving the supervised checkpoint

We exported the V2 SFT adapter into bfloat16 Qwen3 weights and started vLLM 0.33.0 and FastAPI on a Linux runner with an Intel Xeon 6975P-C. Compiled mode timed out twice during initialization. The eager profile fetched the recovery task `validation-revision-000`, solved it in 180 generated tokens and returned a grade that matched independent scoring. The earlier successful smoke used a V2 test item outside the primary and scaling panels. [Validation-only serving run](https://github.com/karthikkallam/llm-reasoning/actions/runs/47101821716), [Raw serving records](../../results/v2/serving)

| Concurrent requests | Completions | Output tokens/s | Median first-token time | p95 first-token time | Median end-to-end |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32/32 | 9.88 | 335 ms | 427 ms | 9.69 s |
| 4 | 32/32 | 32.40 | 999 ms | 1,343 ms | 11.85 s |

Both concurrency settings used the same 32 V1 text prompts, 96 output tokens per request and four warm-ups. Prefix caching was disabled. This workload measures generation throughput. The Mac runs measure agent latency including multiple calls and calculator observations.

## Three held-out failures

These OOD tasks came from the same V2 supervised checkpoint with calculator access. They illustrate different places where the agent lost information.

- `test-sharpe-074` shows input grounding. The model passed six identical returns to the replay. It correctly used 52 periods per year in the next call, then passed 220 as the decimal per-period cash rate. The schema rejected the cash input and the attempt exhausted its tool calls.
- `test-lookahead-054` shows workflow tracking. The model recognized the timing leak. It used a one-period lag in both replays, including the replay intended to wait for a delayed signal. Its final JSON used one decimal return as both a percentage and a gap measured in basis points.
- `test-revision-065` shows observation use after recovery. The model handled `unit_required` and supplied both correct calculator calls. It got the 12.175% volatility field right, then reported the wrong feedback code and the first close in cents. The requested USD value was the last close, $94.61.

The final answer check captures all three errors. The call audit distinguishes invalid extraction, a workflow mistake, and a final-answer error after correct calls. [Failure annotations](../../results/v2/failure-cases.json)

## Reproduce the audit

```sh
uv sync --locked --extra training --extra mcp --group analysis
uv run --no-sync llm-reasoning verify --data data/v2
uv run --no-sync python -m llm_reasoning.study.audit_v1 --output /tmp/v1-audit.json
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/study/v1-validation-analysis.json \
  --check results/v2/v1-validation-summary.json --output /tmp/v1-validation.json
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/study/validation-analysis.json \
  --check results/v2/validation-summary.json --output /tmp/v2-validation.json
uv run --no-sync python scripts/report_training.py --output /tmp/v2-training.json
uv run --no-sync python -m llm_reasoning.study.audit_policy results/v2/training/grpo-pilot-kl
```

The same dataset fingerprint identifies the public prompts, reference files and calculator procedures. The weight hashes in the evaluation settings identify the exact adapter used for each trial. The deterministic reference check and trace audit can be rerun on CPU.

### Refit the supervised checkpoint

Download the pinned checkpoint once before enabling offline mode.

```sh
uv run --no-sync hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir models/qwen3-base
```

On the 16 GiB Mac, batch size one and activation checkpointing kept the full pass within the memory profile. The first batch-two pilot ran out of MPS memory. An early larger run caused sustained swap and was stopped before its first saved checkpoint. The release run used the following profile.

```sh
export HF_HUB_OFFLINE=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.74
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.62
uv run --no-sync python -m llm_reasoning.study.train \
  --model-path models/qwen3-base --device mps --initializer adapters/sft \
  --output runs/v2/sft-reproduction --examples-per-family 16 \
  --seed 42 --batch 1 --accumulation 2 --save-steps 16
```

Add `--resume runs/v2/sft-reproduction/checkpoint-16` with the original arguments to resume an interrupted fit from that checkpoint. The loader verifies the local base weights against the pinned revision. The run config records the ordered training candidate IDs and dataset fingerprint. Byte-for-byte adapter reproducibility across different accelerator kernels remains unverified. [Supervised training configuration](../../results/v2/training/sft-main-42/configuration.json), [Training ledger](progress.md)

### Refit the selected policy

The selected eight-step policy uses the same full-pass supervised initialization and the archived training task IDs. This profile records four rollout completions per update, uses semantic credit and regularizes toward the frozen initializer.

```sh
uv run --no-sync python -m llm_reasoning.study.grpo \
  --model-path models/qwen3-base --device mps --initializer adapters/v2-sft \
  --task-list results/v2/training/grpo-kl-42/configuration.json \
  --output runs/v2/grpo-reproduction --seed 42 --steps 8 --save-steps 4 \
  --rollouts 4 --completion-tokens 640 --semantic --beta 0.02
uv run --no-sync python -m llm_reasoning.study.audit_policy runs/v2/grpo-reproduction
```

Change `--seed` to 77 and choose a different output directory for the validation replica. The matched supervision control uses the same task order with four supervised draws per update.

```sh
uv run --no-sync python -m llm_reasoning.study.train \
  --model-path models/qwen3-base --device mps --initializer adapters/v2-sft \
  --task-list results/v2/training/continued-sft-42/configuration.json \
  --output runs/v2/continued-sft-reproduction --seed 42 --steps 8 \
  --batch 1 --accumulation 4 --save-steps 1 --learning-rate 2e-5 \
  --trajectory tools --no-wandb
```

### Replay a held-out configuration

The held-out manifest pins the run settings and adapter hashes. The evaluation saves one transcript per task. Rerun with the same configuration and output path to resume. Recomputing the summaries from archived transcripts requires no model weights.

```sh
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --model-path models/qwen3-base --device mps --adapter adapters/v2-grpo \
  --split test --panel configs/study/test-panel.json --seed 42 \
  --tokens 640 --condition tools --output runs/v2/grpo-evaluation
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/study/heldout-analysis.json \
  --check results/v2/heldout-summary.json --output /tmp/v2-heldout.json
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/study/scale-analysis.json \
  --check results/v2/scale-summary.json --output /tmp/v2-scale.json
uv run --no-sync python scripts/check_reproduction.py --output /tmp/v2-reproduction.json
cmp results/v2/reproduction-summary.json /tmp/v2-reproduction.json
```

We also reran eight cases per checkpoint for V2 SFT and upstream 1.7B. Each panel takes one task per family from its original comparison, alternating ID and OOD, without using correctness. All 16 reruns matched the original decoded turns, submissions and grades on the same Mac. These are same-checkpoint checks with the original per-task seeds. [Replay panels](../../configs/study), [Rerun records](../../results/v2/reproduction), [Reproduction summary](../../results/v2/reproduction-summary.json)

## Limitations

The task families cover synthetic financial and statistical workflows with stated conventions. Transfer to live markets, unfamiliar tool interfaces, and broader open-ended reasoning remains unmeasured. The deterministic text rules encode two benchmark families. The typed solver has structured inputs and known routing. These are checks on the problem construction and comparators for their declared coverage.

The 0.6B adapters saw a balanced subset of the 4,000 training examples. The upstream-to-SFT comparison combines the V1 warm start and the V2 fit. Validation includes a separate check of the V1 adapter. The demonstrator uses the benchmark's family tags to select a prepared training trajectory. Short training arms and small validation panels limit claims about stable policy rankings. A test interval measures variation over the fixed task distribution, and independent training seeds supply evidence about fit-to-fit variability. The scale comparison uses smaller panels so local bfloat16 inference remains practical.

Training and model evaluation used Apple MPS and CPU. CUDA and NF4 QLoRA need compatible hardware. Hugging Face packaging was validated locally. Hub publishing requires an authenticated account.
