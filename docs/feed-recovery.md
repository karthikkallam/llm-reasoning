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
