#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json
import math
import os
from pathlib import Path

answer = Path(os.environ.get("LLM_REASONING_ANSWER_PATH", "/app/answer.json"))
reward = Path(os.environ.get("LLM_REASONING_REWARD_PATH", "/logs/verifier/reward.txt"))
ok = False
try:
    with answer.open("rb") as handle:
        data = json.loads(handle.read(4097))
    fields = data["answers"]
    amount = fields["model_price"]
    ok = (
        answer.stat().st_size <= 4096
        and data.keys() == {"answers"}
        and fields.keys() == {"model_price", "quote_status"}
        and type(amount) in (float, int)
        and math.isclose(amount, 6.3300806275, rel_tol=0.0, abs_tol=0.000051)
        and fields["quote_status"] == "underpriced"
    )
except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
    pass
reward.parent.mkdir(parents=True, exist_ok=True)
reward.write_text(f"{int(ok)}\n")
PY
