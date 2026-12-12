# Scaling supervised tool use on Qwen3

One supervised pass over 1,536 verified tool trajectories brought Qwen3-1.7B to 190 of 512 exact solutions on a fresh holdout. Upstream 1.7B solved 80 and upstream 4B solved 148 under the same prompt, calculator and decoding contract. The 4B checkpoint led on shifted workflows and solved tasks faster in aggregate. A targeted curriculum produced varied rewards for GRPO, which finished three solves behind the original supervised checkpoint. [Held-out analysis](../../results/v3/heldout-summary.json), [Qwen3 technical report](https://arxiv.org/abs/2505.09388)

The V2 study found that a small adapter could call the right calculator and still fail to submit the right answer. Here we scale the supervision, measure retention after additional updates, and follow particular values across model turns to locate errors. [V2 study](../v2/report.md)

## Task design and evaluation

The training and validation corpora contain 4,000 and 400 unchanged V2 tasks. The new holdout contains 800 tasks from a different generator seed. In each family, half the test cases follow the training workflow with new values, and half change a rule or input representation. The fixed primary panel includes 32 cases in each family and regime. The reference calculation, expected procedure and model prompt are stored separately. The verifier checks file hashes and independently recalculates reference answers. [Holdout card](../../data/v3/README.md), [Frozen protocol](protocol.md)

Every episode has at most four model turns, three calculator calls and 640 generated tokens. Qwen3 uses its non-thinking chat template. A strict solution includes every required field with the correct type and value. A diagnostic parser can recover an unambiguous answer from surrounding prose. We report it separately because it changes the submission contract. A model can also receive credit for exact answers obtained by an equivalent alternative computation.

The trace audit checks argument values independently of the calculator's validity check. For a dependent call, it checks whether the previous observation had been shown to the model before the later call was generated. Calls emitted together can execute sequentially without the later call having read the earlier result. A second check distinguishes carrying a value forward faithfully from carrying the correct value. A final-answer check applies the task's units to actual observations and measures whether the answer agrees with both the observation and the reference. We reconstruct submissions and replay saved tool invocations before summarizing them. [Workflow scorer](../../src/llm_reasoning/study/workflow.py), [Trace audit](../../src/llm_reasoning/study/analyze.py)

Paired intervals draw 10,000 task resamples within family and distribution. The exact matched-pair test uses the two counts of discordant tasks and reports a two-sided conditional p-value. These calculations estimate variation across tasks for a fixed pair of checkpoints. Choosing a recipe with the 32-task pilot makes its contrasts exploratory. [Bootstrap methods](https://doi.org/10.1214/aos/1176344552), [Matched binary tests](https://doi.org/10.1186/1471-2288-13-91)

## Supervision pilot

The standard and grounded adapters used the same 64 training cases, MPS device, rank-16 LoRA across linear layers, learning rate and seed. Standard supervision includes calls, their observed results in context, and the verified answer. The grounded treatment adds short notes about units and previous observations, uses validated rounded answer targets, and places loss on just the final answer in a quarter of the trajectories. The remaining context tokens are masked from the supervised loss. [LoRA](https://arxiv.org/abs/2106.09685), [Training code](../../src/llm_reasoning/study/train.py)

| Qwen3-1.7B configuration | Exact solves | Strict submissions | Correct fields | Correct arguments | Correct-source handoffs | Median seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream | 3/32 | 3/32 | 9/96 | 201/522 | 15/32 | 15.72 |
| Standard SFT | 12/32 | 31/32 | 54/96 | 429/522 | 26/32 | 16.91 |
| Grounded SFT | 6/32 | 15/32 | 23/96 | 191/522 | 12/32 | 26.07 |
| Final-answer mask | 8/32 | 31/32 | 42/96 | 317/522 | 19/32 | 21.75 |

The standard adapter gained ten solves and lost one relative to upstream, a difference of 28.125 points with a paired interval of 15.625 to 40.625 points. Four pilot families had no exact solutions after the standard fit. The increase in strict submissions explains part of the difference, and the argument and handoff scores show a change before submission. The grounded recipe combined three interventions and solved fewer tasks than standard supervision. Its score leaves the individual contribution of each intervention unresolved. [Pilot summary and raw traces](../../results/v3/pilot-summary.json)

A fourth arm used the standard transcript and changed the loss mask on the same 16 examples as the grounded arm. It kept 31 strict submissions, solved 8/32 and produced 42/96 correct fields. It lost four exact solutions and gained zero relative to standard supervision. The two-sided exact matched-pair p-value was 0.125. This small experiment separates one part of the grounded recipe. The decline in correct handoffs from 26 to 19 accompanies the decline in final accuracy. [Mask-only validation traces](../../results/v3/validation/pilot-final-mix-42/tools)

![Exact solves, correct fields, and correct handoffs for four matched configurations](../../results/v3/figures/supervision-pilot.png)

In `validation-options-004`, the standard adapter carried the correct volatility into pricing and used 0.102413 years instead of 38/365. Its observed fair value was 368.983 cents, which it copied correctly. The edge implied by that observation and the 373-cent quote was −4.017 cents. It submitted −7.017. The episode contains a wrong pricing input and a separate inconsistency in the final answer. In `validation-audit-019`, the submitted dispersion correctly matched the observation at 47.803 bps, and the model classified it as failing a 62 bps ceiling. [Validation traces](../../results/v3/validation/pilot-tools-42/tools)

## Compute pilots

The two-update MPS fit took 26.18 optimizer seconds with a peak host process footprint of 10,275,606,536 bytes. The same checkpoint size fit two grounded rank-16 updates on an RTX 4090 in 3.009 optimizer seconds and 20.562 seconds including initialization and saving. One-second CUDA samples peaked at 4,904 MiB of device memory. The profiles use different LoRA ranks and sample batches, so the timings establish feasibility on each device. A Linux CPU pilot reproduced its final adapter hash exactly when resumed from the first update. The later CPU evaluation ran out of its 40-minute runner allocation after completing eight upstream episodes. [Hardware and timing records](../../results/v3), [Experiment ledger](progress.md)

## Scaling the standard trajectory

One pass over 1,536 training cases used 38.4% of the original training set. The fit used rank-16 LoRA with 17,432,576 trainable parameters, batch size one and four microbatches per update. The 384 updates processed 3,544,116 input tokens, of which 330,371 were supervised targets. End-to-end fit time was 532.432 seconds, equivalent to about $0.13 at the recorded $0.89 hourly GPU rate. Peak sampled GPU memory was 4,940 MiB. The resource record keeps bootstrap time and evaluation outside this direct fit estimate. [Training and resource record](../../results/v3/sft-tools-1536-42)

| Training cases seen | Updates | Exact solves | Correct fields | Median seconds |
| ---: | ---: | ---: | ---: | ---: |
| 0 (upstream) | 0 | 11/128 | 53/384 | 3.89 |
| 512 | 128 | 75/128 | 297/384 | 5.81 |
| 1,024 | 256 | 90/128 | 322/384 | 5.60 |
| 1,536 | 384 | 95/128 | 329/384 | 6.10 |

![Validation accuracy and field accuracy at three checkpoints and the upstream baseline, with a second training seed at the final checkpoint](../../results/v3/figures/checkpoint-validation.png)

These are successive portions of one shuffled training epoch. The last checkpoint led on the predeclared accuracy ranking and submitted all 128 answers in the required format. It passed 127 of 128 dependent values from correct prior observations. The largest remaining family-level gaps were audits, hedges and option pricing, with 6, 5 and 8 solves out of 16. The saved checkpoint includes the optimizer and random state alongside the adapter. [Validation selection](../../configs/v3/sft-selection.json), [Archive receipt](../../results/v3/sft-tools-1536-42/resume-archive.json)

Against upstream on the same CUDA panel, step 384 gained 84 exact solutions and lost zero. The paired difference was 65.625 percentage points with a 95% interval from 58.594 to 71.875 points. End-to-end throughput was 7.23 exact solutions per minute for the adapter and 1.33 for upstream, using the summed episode time. This panel was used for checkpoint selection. It also met the condition for a separate rollout diversity probe before policy training. [Regraded validation](../../results/v3/validation-summary.json), [Supervised gate](../../results/v3/policy-sft-gate.json)

Both models submitted strict JSON on 19 tasks. Upstream solved 11 of those tasks and SFT solved 17. The other 78 gains came on tasks where upstream had no strict submission, and the relaxed parser found no additional exact upstream answers. A trace-level comparison shows improvement before the last turn. The number of correct-source handoffs rose from 58 to 127 out of 128, and the number of tasks with every expected tool step correct rose from 17 to 108. These differences describe where behavior changed. Breaking the improvement into causal effects would require fixing the tool decisions and submission interface in separate interventions. [Upstream traces](../../results/v3/validation/cuda-upstream-17b-42/tools), [Selected checkpoint traces](../../results/v3/validation/cuda-sft-384-42/tools)

The second training seed reached 91/128 exact and 323/384 correct fields with the same 1,536 cases and settings. Compared with the selected seed, it gained zero tasks and lost four. The exact matched-pair p-value was 0.125. This measures repeatability on the selection panel for two training seeds. [Replication training receipt](../../results/v3/sft-tools-1536-77), [Matched validation](../../results/v3/validation-summary.json)

## A common prompt for both model sizes

The 32-case prompt comparison used the same settings across the three checkpoints and either included or omitted one verified demonstration from the task's family. The demonstration came from training. It raised the combined score from 30 to 41 exact solutions across the 96 checkpoint–task pairs. The predeclared aggregate rule selected this condition for every model in the final comparison. [Prompt selection](../../configs/v3/prompt-selection.json), [Raw traces and comparisons](../../results/v3/prompt-summary.json)

| Checkpoint | Tools | Tools with a demonstration |
| --- | ---: | ---: |
| Upstream 1.7B | 3/32 | 8/32 |
| Selected 1.7B SFT | 25/32 | 22/32 |
| Upstream 4B | 2/32 | 11/32 |

## Why the balanced policy probe stopped

We drew up to eight trajectories per prompt from the selected adapter on 16 training cases, two per family. A useful group has a difference of at least 0.05 between its highest and lowest rewards. The goal was useful variation on at least half the prompts before fitting a policy. Varying the sampling profile and group size left the benchmark and checkpoint fixed. [Raw rollout archive](../../results/v3/rollout-probe), [Independent selection receipt](../../results/v3/probe-selection.json)

| Sampling | Draws per task | Reward ties | Ties at full reward | Useful groups | Exact rollouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 4 | 12/16 | 10 | 4/16 | 50/64 |
| Default | 8 | 12/16 | 10 | 4/16 | 95/128 |
| Wider | 4 | 11/16 | 9 | 5/16 | 47/64 |
| Wider | 8 | 10/16 | 8 | 6/16 | 89/128 |

Grading alone, adding argument credit, and adding the workflow terms produced the same number of tied groups in this screen. In the wider eight-draw run, eight groups always received full credit. The other two ties had no exact solutions and repeated partial-credit outcomes. At eight draws, the total number of distinct trajectories counted within prompts rose from 26 with default sampling to 40 with wider sampling. More trajectories alone still left most groups without a useful learning signal.

The follow-up concentrates on audits, hedging, look-ahead, and options, the four weakest families on the supervised selection panel. It samples only training cases that were outside the original fit and balanced probe. This is a targeted curriculum screen, so its reward diversity measures the selected mix. [Follow-up design](protocol.md), [Frozen candidate panel](../../configs/v3/curriculum-panel.json)

## GRPO and continued supervision

Four wider-sampling draws produced useful variation on 15 of 32 curriculum candidates. The fixed ranking selected 16 prompts, 12 of which cleared the span threshold. Starting from the same supervised weights, both treatment arms used those 16 prompts and 16 updates at a learning rate of 0.00002. GRPO used eight native rollouts per prompt, the workflow reward, and a KL coefficient of 0.01 against the frozen supervised initializer. The control applied the original supervised objective to one verified trajectory per prompt. [Selection receipt](../../results/v3/curriculum-selection.json), [Archived curriculum draws](../../results/v3/curriculum-probe), [Training records](../../results/v3/policy-training)

| Seed and objective | Exact validation tasks | Correct fields | Fit wall seconds | Peak sampled MiB |
| --- | ---: | ---: | ---: | ---: |
| 42, continued SFT | 75/128 | 280/384 | 17.97 | 4,850 |
| 42, GRPO | 74/128 | 281/384 | 271.24 | 11,602 |
| 77, continued SFT | 79/128 | 286/384 | 18.21 | 4,850 |
| 77, GRPO | 78/128 | 290/384 | 299.22 | 11,469 |

The independent native rollout audit found three tied updates in each 16-step policy run. Seeds 42 and 77 produced 24 and 19 exact completions out of 128 native rollouts. Both had nonzero recorded gradient norms on all 16 updates with KL enabled. Rollout lengths include tool responses, so the native 640-token cap and the evaluation cap of 640 generated tokens constrain different quantities. In each seed, GRPO gained three validation solves and lost four against the control. The paired difference was −0.78 percentage points with a 95% interval of [−4.69, 3.12]. The policy fit took about 15 to 16 times as long end to end as the corresponding control. [Validation pairs](../../results/v3/policy-validation-summary.json), [Native regrades](../../results/v3/policy-training), [Device and timing records](../../results/v3/cuda-final-resources/summary.json)

The curriculum established a usable reward signal. It also concentrated the updates on four families and reused a single schedule of 16 tasks. The native tie rates measure those runs on the selected mix. The experiment leaves reward weight and KL sensitivity unresolved.

## Fresh matched holdout

The held-out lock records the source revision, the three tested adapter hashes, the prompt selection and the fixed test and replay panels. The recorded source pins both upstream checkpoint revisions. Every model saw exactly the same 512 task IDs with one training demonstration per question, non-thinking generation and the same sampler. The independent audit replayed all 2,560 held-out episodes. Separate 64-task runs reproduced the generation strings, final submissions and grades for both upstream and supervised 1.7B on all 128 repeated episodes. [Frozen lock](../../configs/v3/heldout-lock.json), [Matched analysis](../../results/v3/heldout-summary.json), [Rerun receipt](../../results/v3/reproduction.json)

| Checkpoint | Exact / 512 | Fields / 1,536 | Familiar / 256 | Shifted / 256 | Strict format / 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream 1.7B | 80 | 559 | 73 | 7 | 448 |
| Upstream 4B | 148 | 749 | 100 | 48 | 450 |
| 1.7B SFT | 190 | 895 | 153 | 37 | 512 |
| 1.7B continued SFT | 183 | 891 | 152 | 31 | 512 |
| 1.7B GRPO | 187 | 897 | 153 | 34 | 512 |

![Exact accuracy on familiar and shifted tasks across five matched checkpoints](../../results/v3/figures/heldout-by-regime.png)

SFT gained 21.48 percentage points over upstream 1.7B, with a paired 95% interval of [18.75, 24.22]. It gained 8.20 points over 4B, with an interval of [5.08, 11.33]. The comparison with 4B changes by regime. SFT solved 53 more familiar cases and 11 fewer shifted cases. The largest shifted difference came from the feed-recovery tasks, where 4B solved 29 of 32 and SFT solved zero. SFT solved 29 of 32 shifted hypothesis-testing tasks, against 12 for 4B. These are different transfer failures hidden by the aggregate scores.

GRPO gained four exact solutions against continued SFT, a difference of 0.78 points with interval [−0.78, 2.34]. It solved three fewer tasks than the original supervised checkpoint, a difference of −0.59 points with interval [−2.34, 1.17]. Its two extra correct fields relative to the original checkpoint did not produce an increase in fully correct answers. The replayed rollouts verify that most groups supplied varied reward. The matched holdout leaves an advantage for this policy recipe unestablished. [Paired comparisons](../../results/v3/heldout-summary.json)

| Checkpoint | Median seconds | P95 seconds | Exact solves per minute | Peak sampled MiB |
| --- | ---: | ---: | ---: | ---: |
| Upstream 1.7B | 2.82 | 4.77 | 3.27 | 5,063 |
| Upstream 4B | 4.12 | 6.89 | 4.19 | 10,489 |
| 1.7B SFT | 5.32 | 9.70 | 3.97 | 4,818 |
| 1.7B continued SFT | 6.55 | 11.14 | 3.21 | 5,193 |
| 1.7B GRPO | 6.09 | 10.52 | 3.53 | 5,193 |

Each run used single-episode Transformers inference on the same RTX 4090 with the adapters unmerged. The 1.7B SFT process used less sampled device memory than the 4B process and reached higher overall accuracy, with longer typical latency and fewer exact solves per minute. Throughput divides the exact count by the sum of trial durations. The five holdout evaluation jobs took 3.64 GPU-hours including model load and report writing, equivalent to $3.24 at $0.89 per hour. The primary 1,536-case fit cost about $0.13 in direct runtime. Policy costs were approximately $0.067 and $0.074 by seed, against $0.0045 for each continuation fit. These job estimates separate fit and evaluation from host setup and time between runs. [CUDA receipts](../../results/v3/cuda-final-resources/summary.json)

The total prepaid Runpod charge was $7.65, including setup, pilots, all evaluation and training jobs, and the time required to save artifacts and shut down the host. [Billing receipt](../../results/v3/cuda-final-resources/billing.json)

### Three trace failures

- **Final arithmetic.** In `test-options-3057`, SFT carried the correct volatility into put pricing and used the 31-day maturity and dividend yield correctly. The calculator returned $3.513484, and the model correctly reported 351.348 cents. Subtracting the 351-cent quote gives +0.348 cents. The model submitted −35.482 cents. [SFT traces](../../results/v3/heldout/sft-17b/tool_shot)
- **Error recovery.** In `test-revision-3050`, the feed requested `cents`. SFT retried with `usd` and computed volatility from prices absent from either observation. The 4B trace copied `cents`, retrieved the closing series and correctly converted the last reading of 9,053 cents to $90.53. [SFT traces](../../results/v3/heldout/sft-17b/tool_shot), [4B traces](../../results/v3/heldout/upstream-4b/tool_shot)
- **Code diagnosis.** In `test-audit-3058`, the snippet truncates negative returns at zero. SFT recomputed the correct 51.770 bps dispersion and passed the threshold, then returned `none` for the defect. On the same prompt, upstream 4B identified asymmetric clipping and submitted all three fields correctly. [SFT traces](../../results/v3/heldout/sft-17b/tool_shot), [4B traces](../../results/v3/heldout/upstream-4b/tool_shot)

### Limits of the comparison

The holdout measures transfer between synthetic quantitative workflows with short tool sequences and explicit answer fields. The main comparison has one fitted seed per checkpoint and one generation seed per task. The two development replicates give a limited view of training variation. Task-level bootstrap intervals describe the recorded checkpoints, and their scope is the balanced benchmark panel. The workflow audit measures time ordering and numerical agreement. Testing causal reliance on observations would require interventions that alter the available observations. The measured CUDA latency also depends on the unmerged inference engine and the single-task workload.

## Reproduce the analysis

Keep the V2 corpus alongside V3 when moving the benchmark. With an absolute path to `data/v3`, the verify command can find the sibling `v2` directory from any working directory.

```sh
uv sync --locked
uv run --no-sync llm-reasoning verify --data data/v3
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/v3/pilot-analysis.json --check results/v3/pilot-summary.json \
  --output /tmp/llm-reasoning-v3-pilot.json
uv run --no-sync python scripts/check_v3_probe.py results/v3/rollout-probe \
  --output /tmp/llm-reasoning-v3-probe.json
cmp results/v3/probe-selection.json /tmp/llm-reasoning-v3-probe.json
uv run --no-sync python scripts/check_v3_probe.py results/v3/curriculum-probe \
  --curriculum-panel configs/v3/curriculum-panel.json --output /tmp/llm-reasoning-v3-curriculum.json
cmp results/v3/curriculum-selection.json /tmp/llm-reasoning-v3-curriculum.json
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/v3/heldout-analysis.json --check results/v3/heldout-summary.json \
  --output /tmp/llm-reasoning-v3-heldout.json
uv run --no-sync python scripts/check_reproduction.py --root results/v3 \
  --study-lock configs/v3/heldout-lock.json --output /tmp/llm-reasoning-v3-replay.json
cmp results/v3/reproduction.json /tmp/llm-reasoning-v3-replay.json
```

The summary check compares the independently replayed counts, metrics and run settings exactly. It allows a relative tolerance of `1e-12` for the binomial p-values, which differed in the last digits between macOS and Linux.

To regenerate the notebook tables and figures from the saved runs, install the locked analysis group and execute the notebook from the repository root. [Notebook](../../notebooks/study-v3.ipynb)

```sh
uv sync --locked --group analysis
PYTHONPATH="$PWD/src" uv run --no-sync jupyter nbconvert --to notebook --execute \
  --output study-v3-executed.ipynb --output-dir /tmp notebooks/study-v3.ipynb
```

Run `uv sync --locked --extra training` to enable model fitting or dataset packaging. The Hub-ready package command reads both frozen manifests and verifies all three JSONL splits with Hugging Face Datasets offline.

```sh
uv run --no-sync python scripts/package_v3_dataset.py --output /tmp/llm-reasoning-v3-dataset
```

### Repeat the larger supervised fit

On the CUDA host, uv 0.13.7 chose the CUDA 13.2 build of PyTorch 2.15.0 from the locked training constraints. Use a fresh Python 3.12 environment and select the wheel for the machine's supported CUDA version. This fit used bf16.

```sh
uv venv --python 3.12
uv export --locked --no-dev --extra training --no-hashes --no-emit-project \
  --output-file /tmp/llm-reasoning-training.txt
uv pip install --torch-backend auto --constraint /tmp/llm-reasoning-training.txt '.[training]'
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda)'
```

Download the pinned model once. The loader checks both weight shards against their recorded SHA-256 values.

```sh
uv run --no-sync hf download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir models/qwen3-1.7b
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync python -m llm_reasoning.study.train \
  --benchmark data/v3 --model 1.7b --model-path models/qwen3-1.7b --device cuda \
  --output runs/v3/sft-tools-1536-42 --examples-per-family 192 --trajectory tools \
  --lora-profile all-linear --seed 42 --batch 1 --accumulation 4 --save-steps 64 \
  --learning-rate 0.0001 --no-wandb
```

For an interrupted run, add `--resume` with the saved checkpoint directory and keep the original arguments. If the checkpoint comes from another run directory and its configuration is available, the trainer checks that it matches too. To compare a saved adapter on the checkpoint selection panel, use its path with the same decoding settings as the original CUDA run.

```sh
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --suite v3 --model 1.7b --model-path models/qwen3-1.7b --device cuda \
  --adapter runs/v3/sft-tools-1536-42/adapter --split validation \
  --panel configs/v3/validation-panel.json --seed 42 --tokens 640 --condition tools \
  --output runs/v3/validation/cuda-sft-384-42
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/v3/validation-analysis.json --check results/v3/validation-summary.json \
  --output /tmp/llm-reasoning-v3-validation.json
```

The first command writes new trial files under `runs/`. The second command regrades the original archives described by the validation manifest. [Pinned training configuration](../../results/v3/sft-tools-1536-42/configuration.json)

### Repeat the matched continuation

Use the verified primary adapter and the selected training IDs in `results/v3/curriculum-selection.json`. For seed 77, change the seed and both output directories. Set `WANDB_MODE=offline` to keep the GRPO logs local.

```sh
anchor=runs/v3/sft-tools-1536-42/adapter
tasks=results/v3/curriculum-selection.json
uv run --no-sync python -m llm_reasoning.study.train \
  --benchmark data/v3 --model 1.7b --model-path models/qwen3-1.7b --device cuda \
  --initializer "$anchor" --task-list "$tasks" --output runs/v3/continued-17b-42 \
  --trajectory tools --lora-profile all-linear --examples-per-family 2 --steps 16 \
  --batch 1 --accumulation 1 --seed 42 --learning-rate 0.00002 --save-steps 4 --no-wandb
WANDB_MODE=offline uv run --no-sync python -m llm_reasoning.study.grpo \
  --benchmark data/v3 --model 1.7b --model-path models/qwen3-1.7b --device cuda \
  --initializer "$anchor" --task-list "$tasks" --output runs/v3/grpo-17b-42 \
  --steps 16 --rollouts 8 --sampling wide --seed 42 --learning-rate 0.00002 \
  --beta 0.01 --completion-tokens 640 --save-steps 4 --workflow-reward
```

To repeat inference, use the locked `tool_shot` condition and `configs/v3/test-panel.json`. Use `--split test --seed 42 --tokens 640` and the `--model` and `--adapter` from the lock. The upstream arms use their pinned base without an adapter. Repeating checkpoint selection requires the validation panels. [Run configurations](../../configs/v3), [Executed notebook](../../notebooks/study-v3.ipynb)

The release carries the model-facing dataset, trained weights, full final optimizer states and checksums. The dataset and PEFT packages were validated offline. The unpacked supervised adapter also solved the release smoke task on Apple MPS, and its saved answer was independently regraded. Hub publication requires a write-authenticated Hugging Face session. [Release assets](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.4.0), [Supervised model card](../../adapters/v3-sft/README.md), [Policy model card](../../adapters/v3-policy/README.md), [Release smoke trace](../../results/v3/serving-smoke/unpacked-adapter/tool_shot)
