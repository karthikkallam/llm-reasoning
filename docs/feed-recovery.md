# Quote-feed recovery

The V3 supervised 1.7B adapter solved all 32 familiar feed tasks and zero of the 32 shifted feed tasks. The shifted failure happened at the first retry. The adapter supplied the requested series in every case and used `usd` every time the feed requested `cents`. Upstream 4B used `cents` on 31 first retries and solved 29 cases. [V3 holdout report](v3/report.md#fresh-matched-holdout)

## Reproduce the counts

Run from the checkout. The audit regrades the 64 feed episodes for each checkpoint against the frozen benchmark and counts retries from the saved tool arguments and observations. A retry counts when the model generated it on a later turn than the first `series_moved` or `unit_required` response. The unit pairs in the output show the requested unit followed by the submitted unit.

```sh
uv sync --locked
uv run --no-sync python -m llm_reasoning.study.audit_feed --output /tmp/v3-feed-audit.json
cat /tmp/v3-feed-audit.json
```

| Checkpoint | Cases | First retries with requested unit | Retrieved after feedback | Exact answers |
| --- | ---: | ---: | ---: | ---: |
| 1.7B supervised, familiar | 32 | 32 | 32 | 32 |
| 1.7B supervised, shifted | 32 | 0 | 0 | 0 |
| 4B upstream, familiar | 32 | 32 | 32 | 32 |
| 4B upstream, shifted | 32 | 31 | 31 | 29 |

## Follow-up experiment

The two V3 regimes vary the feed error, price paths, and annualization frequency together. The development panel pairs 48 new cases across 16 price paths, with eight daily and eight weekly paths. Within each path the prompt and frequencies match across a rename-only case, a unit-change case, and a case with both changes. The two cases with a rename share the same error code and replacement series. The units in the retry metadata differ.

The manifest records the seed, task number range, and digest of the paired tasks and rounded reference answers. The verifier regenerates the panel and checks all 48 calculator workflows against the independent answers. The tests check for overlap in IDs, prompts, and stored feed price paths with the released corpora. [Development manifest](../configs/feed-recovery/development.json)

```sh
uv run --no-sync python -m llm_reasoning.study.feed_panel
```

### Local pilot protocol

Compare two runs of the released 1.7B adapter on the same development IDs. Both use the V3 tool prompt with its verified training demonstration, greedy decoding, and the V3 limits of four model turns, three tool calls, and 640 generated tokens. In the diagnostic run, when the model requests its first later `read_closes` call after a retryable feed error, copy the series and unit from that observed response into the call. Record the original arguments, the executed arguments, and whether the edit applied.

Measure exact-answer accuracy on the cases that require cents, correct first retries, successful retrieval, and end-to-end latency. Use the rename-only cases to check for regressions. Count missing retries and missing answers in the full case denominators. Use the paired case results to decide whether to try a verified unit-change demonstration or investigate how the model uses the retrieved prices.

### Run and verify the pilot

Use the pinned Qwen3-1.7B base model and the released V3 supervised adapter. The run saves each trial before starting the next one. Repeat the command to resume with the recorded settings. Use `--device cpu` for a separate CPU run or `--pairs 1` with a separate output directory for a hardware check. [Released adapter and checksum commands](../README.md#run-the-trained-adapter)

```sh
uv sync --locked --extra training
uv run --no-sync hf download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir models/qwen3-1.7b
uv run --no-sync python -m llm_reasoning.study.feed_pilot runs/feed-recovery/local \
  --model-path models/qwen3-1.7b \
  --adapter runs/v3/artifacts/sft-tools-1536-42/adapter --device mps
uv run --no-sync python -m llm_reasoning.study.feed_pilot runs/feed-recovery/local --verify
```

The verifier reconstructs the episodes from the raw model text, replays their tools, independently scores the answers, and checks the paired summary. It runs on CPU without loading model weights. Inference alternates which arm runs first across cases. The reported latency includes generation and tool execution for each episode and excludes loading the checkpoint.

### Development pilot results

The released adapter ran all 96 episodes on an Apple M2 Pro with 16 GB of unified memory, using PyTorch MPS in bfloat16. The raw generations matched across arms up to and including the retry on all 48 cases. The native model copied the requested series in all 32 cases that required cents and sent `usd` on every one. Copying the tool's metadata made all 32 first retries succeed and produced 15 exact answers. [Run settings](../results/feed-recovery/pilot/settings.json), [Paired summary](../results/feed-recovery/pilot/summary.json)

| Feed change | Cases | Successful first retries, native / copied | Exact, native / copied | Median seconds, native / copied |
| --- | ---: | ---: | ---: | ---: |
| Rename only | 16 | 16 / 16 | 16 / 16 | 21.76 / 21.75 |
| Unit only | 16 | 0 / 16 | 0 / 7 | 20.34 / 21.93 |
| Rename and unit | 16 | 0 / 16 | 0 / 8 | 20.15 / 22.01 |
| All cases requiring cents | 32 | 0 / 32 | 0 / 15 | 20.29 / 21.98 |

After a successful cents retrieval, the model got the error code and volatility right in all 32 cases. In the remaining 17 failures it put the raw cents value in `last_close_usd`. For example, case `validation-revision-9001` gave the correct volatility of about 41.862% and reported `12125.0` for a close worth $121.25. Volatility uses log returns, so scaling all prices by 100 leaves it unchanged. The final close must be converted separately. [Raw episodes](../results/feed-recovery/pilot/trials.json)

These development results cover 16 synthetic price paths, one checkpoint, and greedy decoding. The next comparison will keep the retry edit fixed and test whether a verified example of converting the retrieved close improves the final answer. A fresh holdout will measure generalization after development selects the intervention.

```sh
uv run --no-sync python -m llm_reasoning.study.feed_pilot results/feed-recovery/pilot --verify
```

## Conversion demonstration protocol

Both arms copy the live retry metadata and rerun all 48 development cases on the same device. The control uses the original training example `train-revision-012`. The treatment keeps its prompt, series, prices, annualization, error code, and final JSON. It changes the replacement's unit to `cents` and regenerates the verified tool trajectory so the example shows a 9,213-cent close reported as $92.13. Greedy decoding, the system prompt, and the tool and token limits match the pilot.

The primary measure is the paired exact-answer count on the 32 cases requiring cents. Record the unit proposed before each retry edit, retrieval, final field accuracy, how often a raw cents value reaches the dollar field, and end-to-end latency. Advance the treatment to a fresh holdout if it solves more cents cases, reports fewer unconverted closes, and matches the control's first-retry retrieval count on the cents cases and exact-answer count on the 16 rename-only cases. Use the full development panel for this decision.

Add `--compare-demo` to the pilot inference and verification commands and use a new output directory. The [Feed conversion experiment workflow](../.github/workflows/feed-conversion.yaml) runs the same comparison on a standard Linux CPU runner and saves the settings, transcripts, paired summary, and CPU model information.

### Conversion demonstration results

The Mac ran both demonstrations across all 48 development cases using MPS and bfloat16. The cents example doubled exact answers on the 32 cases requiring cents, from 15 to 30. Fifteen failures became exact answers and every previously correct answer stayed correct. Both arms retrieved the prices on all 48 first retries. The model proposed the correct series and unit on every retry with the cents example, so the retry edit had nothing to change in that arm. The control proposed `usd` on all 32 cents cases. [Run settings](../results/feed-recovery/conversion/settings.json), [Paired summary](../results/feed-recovery/conversion/summary.json)

| Feed change | Cases | Exact, control / cents example | Unconverted closes, control / cents example | Median seconds, control / cents example |
| --- | ---: | ---: | ---: | ---: |
| Rename only | 16 | 16 / 16 | 0 / 0 | 26.35 / 25.15 |
| Unit only | 16 | 7 / 15 | 9 / 0 | 27.60 / 25.22 |
| Rename and unit | 16 | 8 / 15 | 8 / 0 | 26.46 / 24.71 |
| All cases requiring cents | 32 | 15 / 30 | 17 / 0 | 26.93 / 25.17 |

The two errors came from the same price path. The feed returned 12,258 cents, worth $122.58. The model put `12.258` in `last_close_usd` in both cases and got the error code and volatility right. The cents example met the predeclared selection rule and advances to a fresh holdout with the same retry rule. The holdout will record how often an edit is needed. [Raw episodes](../results/feed-recovery/conversion/trials.json)

The Linux CPU attempt reached the 160-minute job limit with 61 episodes saved. All 61 were replayed and independently regraded. The selection counts above use the complete matched Mac run. [CPU workflow](https://github.com/karthikkallam/llm-reasoning/actions/runs/49163589024), [Partial CPU traces](../results/feed-recovery/conversion/cpu-partial/trials.json)

```sh
uv run --no-sync python -m llm_reasoning.study.feed_pilot results/feed-recovery/conversion --compare-demo --verify
```

## Frozen conversion holdout

The development result selected the cents demonstration before the holdout was generated. The holdout uses 32 fresh price paths, split evenly between daily and weekly closes. Each path has a rename-only, unit-only, and rename-and-unit case with the same prices and prompt. Tests check that task IDs, prompts, and stored feed prices are disjoint from development and the released benchmark splits. The manifest records the new seed, the task and answer digest, and the checksums of the published settings and summary that selected the example. [Holdout manifest](../configs/feed-recovery/holdout.json), [Development summary](../results/feed-recovery/conversion/summary.json)

Compare the original and cents demonstrations on all 96 cases with the selected checkpoint, greedy decoding, and the same retry edit in both arms. The primary result is the paired difference in exact-answer accuracy on the 64 cases requiring cents. Estimate a 95% percentile interval from 10,000 resamples of the 32 price paths. Each draw of a path carries both cents variants and both arms together. Report rename controls, proposal accuracy for both the series and unit before editing, successful first retries, edits used, unconverted closes, and median episode latency. Missing calls and answers count in the full case denominators.

Verify the freeze on CPU, then use the model and adapter from the pilot setup for the matched run. The same output directory can resume an interrupted run with its recorded settings.

```sh
uv run --no-sync python -m llm_reasoning.study.feed_panel --holdout
uv run --no-sync python -m llm_reasoning.study.feed_pilot runs/feed-recovery/holdout \
  --holdout --device mps --model-path models/qwen3-1.7b \
  --adapter runs/v3/artifacts/sft-tools-1536-42/adapter
uv run --no-sync python -m llm_reasoning.study.feed_pilot runs/feed-recovery/holdout --holdout --verify
```

### Holdout results

The cents demonstration raised exact answers on held-out cents cases from 28/64 to 61/64, a gain of 51.6 percentage points with a 95% path-level bootstrap interval of [32.8, 70.3]. It fixed 35 of the control's errors and introduced two. Each arm solved all 32 rename-only cases. [Paired summary](../results/feed-recovery/holdout/summary.json)

| Feed change | Cases | Exact, control / cents example | Retry proposals with correct metadata, control / cents example | Median seconds, control / cents example |
| --- | ---: | ---: | ---: | ---: |
| Rename only | 32 | 32 / 32 | 32 / 32 | 21.49 / 21.26 |
| Unit only | 32 | 15 / 30 | 0 / 32 | 21.84 / 21.18 |
| Rename and unit | 32 | 13 / 31 | 0 / 32 | 21.75 / 21.39 |
| All cases requiring cents | 64 | 28 / 61 | 0 / 64 | 21.78 / 21.23 |

Both arms retrieved the prices on all 96 first retries. The retry rule made 64 edits in the control and zero with the cents demonstration. After retrieval, the control reported raw cents as dollars in 36 answers. The cents example eliminated that error and reported one tenth of the required dollar amount in three answers across two paths. For `test-revision-10013`, it retrieved 13,860 cents and reported `13.86` for a close worth $138.60. The error code and volatility were correct in every episode. [Raw transcripts](../results/feed-recovery/holdout/trials.json)

The 192 episodes took 69.7 minutes on the Apple M2 Pro in bfloat16, excluding model loading. The result measures this checkpoint and demonstration on synthetic quote feeds with three metadata changes. [Run settings](../results/feed-recovery/holdout/settings.json)

```sh
uv run --no-sync python -m llm_reasoning.study.feed_pilot results/feed-recovery/holdout --holdout --verify
```
