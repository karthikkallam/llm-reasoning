# Scaling supervised tool use on Qwen3

The previous study found that a small adapter could call the right calculator and still fail to submit the right answer. This study tests whether more supervised trajectories help a larger model complete the whole workflow. We compare Qwen3-1.7B at several training exposures, test a larger upstream Qwen checkpoint under the same agent, and audit the points where information is lost. [V2 study](../v2/report.md), [Qwen3 technical report](https://arxiv.org/abs/2505.09388)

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

These are successive portions of one shuffled training epoch. The last checkpoint led on the predeclared accuracy ranking and submitted all 128 answers in the required format. It passed 127 of 128 dependent values from correct prior observations. The largest remaining family-level gaps were audits, hedges and option pricing, with 6, 5 and 8 solves out of 16. The saved checkpoint includes the optimizer and random state alongside the adapter. [Validation selection](../../configs/v3/sft-selection.json), [Archive receipt](../../results/v3/sft-tools-1536-42/resume-archive.json)

Against upstream on the same CUDA panel, step 384 gained 84 exact solutions and lost zero. The paired difference was 65.625 percentage points with a 95% interval from 58.594 to 71.875 points. End-to-end throughput was 7.23 exact solutions per minute for the adapter and 1.33 for upstream, using the summed episode time. This panel was used for checkpoint selection. It also met the condition for a separate rollout diversity probe before policy training. [Regraded validation](../../results/v3/validation-summary.json), [Supervised gate](../../results/v3/policy-sft-gate.json)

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

Grading alone, adding argument credit, and adding the workflow terms produced the same number of tied groups in this screen. In the wider eight-draw run, eight groups always received full credit. The other two ties had no exact solutions and repeated partial-credit outcomes. Wider sampling increased the number of distinct trajectories from 26 to 40 at eight draws. More trajectories alone still left most groups without a useful learning signal.

The follow-up concentrates on audits, hedging, look-ahead, and options, the four weakest families on the supervised selection panel. It samples only training cases that were outside the original fit and balanced probe. This is a targeted curriculum screen, so its reward diversity measures the selected mix. [Follow-up design](protocol.md), [Frozen candidate panel](../../configs/v3/curriculum-panel.json)

## Reproduce the pilot analysis

```sh
uv sync --locked
uv run --no-sync llm-reasoning verify --data data/v3
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/v3/pilot-analysis.json --output /tmp/llm-reasoning-v3-pilot.json
cmp results/v3/pilot-summary.json /tmp/llm-reasoning-v3-pilot.json
uv run --no-sync python scripts/check_v3_probe.py results/v3/rollout-probe \
  --output /tmp/llm-reasoning-v3-probe.json
cmp results/v3/probe-selection.json /tmp/llm-reasoning-v3-probe.json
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

For an interrupted run, add `--resume` with the saved checkpoint directory and keep the original arguments. To compare a saved adapter on the checkpoint selection panel, use its path with the same decoding settings as the original CUDA run.

```sh
uv run --no-sync python -m llm_reasoning.study.evaluate \
  --suite v3 --model 1.7b --model-path models/qwen3-1.7b --device cuda \
  --adapter runs/v3/sft-tools-1536-42/adapter --split validation \
  --panel configs/v3/validation-panel.json --seed 42 --tokens 640 --condition tools \
  --output runs/v3/validation/cuda-sft-384-42
uv run --no-sync python -m llm_reasoning.study.analyze \
  --manifest configs/v3/validation-analysis.json --output /tmp/llm-reasoning-v3-validation.json
cmp results/v3/validation-summary.json /tmp/llm-reasoning-v3-validation.json
```

The first command writes new trial files under `runs/`. The second command regrades the original archives described by the validation manifest. [Pinned training configuration](../../results/v3/sft-tools-1536-42/configuration.json)
