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

The two V3 regimes vary the feed error, price paths, and annualization frequency together. Build 48 new development cases from 16 price paths. For each path, keep the prompt and frequency fixed across a rename-only case, a unit-change case, and a case with both changes. The two cases with a rename share the same error code and replacement series, which gives a matched check of whether returning cents changes the retry.

Run the released adapter on the development cases with its usual retry behavior and with a diagnostic retry that copies the series and unit from the actual tool response. Record retrieval, exact accuracy, and latency. Use the results to choose one intervention and lock it before evaluating a fresh panel.
