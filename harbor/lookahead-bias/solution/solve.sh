#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json
import os
from pathlib import Path

returns = [0.015, 0.04, -0.03, 0.02]
signals = [1, -1, 1, 1]
equity = 1.0
previous = 0
for index, change in enumerate(returns):
    position = signals[index - 1] if index else 0
    equity *= 1 + position * change - 0.001 * abs(position - previous)
    previous = position

target = Path(os.environ.get("LLM_REASONING_ANSWER_PATH", "/app/answer.json"))
target.write_text(json.dumps({"answers": {"lookahead": True, "net_return": equity - 1}}))
PY
