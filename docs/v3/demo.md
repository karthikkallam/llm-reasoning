# From closing prices to an option decision

This is a recorded solution from the V3 supervised Qwen3-1.7B model on `test-options-3015`, a familiar-workflow task in the frozen holdout. The model made two calculator calls and submitted all three required fields correctly. [Original trace archive](../../results/v3/heldout/sft-17b/tool_shot), [Held-out results](../../results/v3/heldout-summary.json)

## The question

Should the desk buy a European call quoted at $4.15 per unit with a 9-cent fee? The strike is $99. Expiry is 50 calendar days on a 365-day basis, the continuous rate is 2%, and the dividend yield is zero. The six daily closes are $93.00, $91.56, $91.12, $94.46, $94.65, and $97.32. Use the last close as spot and estimate volatility from the closes. The prompt includes a separate 30% analyst estimate as a distractor.

| Turn | What the model did | Result |
| --- | --- | --- |
| 1 | Called `calculate_volatility` with the six closes in order and 252 trading days per year. | Annualized sample log-return volatility of `0.34853952901274465`. |
| 2 | Passed that exact value to `price_option` with spot `97.32`, strike `99`, maturity `50/365`, rate `0.02`, zero dividend yield, and call as the option type. | Black–Scholes fair value of `4.367864197671267` dollars. |
| 3 | Converted fair value to cents and subtracted the 415-cent quote. The 21.786-cent edge cleared the 9-cent fee. | `buy` |

The model submitted this answer.

```json
{"answers":{"action":"buy","edge_cents":21.78641977,"fair_cents":436.78641977}}
```

The replay verified that the pricing turn could see the volatility observation and that its argument matched the observed value. The scorer checked the final values and action against the separate reference. This example illustrates one successful workflow on the familiar split. The shifted cases expose different errors, including errors while recovering quote feeds with changed units. [Workflow audit](../../src/llm_reasoning/study/workflow.py), [Failure analysis](report.md#three-trace-failures)

## Replay the saved episode

Run this from the repository root. It checks the original observation handoff and final submission and prints the two recorded tool results. It uses the archived trace and deterministic calculators, so it requires no model weights.

```sh
uv sync --locked
uv run --no-sync python - <<'PY'
from pathlib import Path

from llm_reasoning.study.analyze import load_run, regrade

settings, trials = load_run(Path("results/v3/heldout/sft-17b/tool_shot"))
trial = next(row for row in trials if row["id"] == "test-options-3015")
assert regrade(settings, [trial]) == 1
assert trial["workflow"]["correct_source_handoffs"] == 1
assert trial["grade"]["success"]
for event in trial["attempt"]["invocations"]:
    print(event["call"]["name"], event["observation"]["value"])
print(trial["attempt"]["answer"])
PY
```
