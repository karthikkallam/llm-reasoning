#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import json
import math
import os
from pathlib import Path
from statistics import NormalDist

spot = strike = 100
rate, dividend, sigma = 0.05, 0.02, 0.20
d1 = (math.log(spot / strike) + rate - dividend + sigma**2 / 2) / sigma
d2 = d1 - sigma
cdf = NormalDist().cdf
price = strike * math.exp(-rate) * cdf(-d2) - spot * math.exp(-dividend) * cdf(-d1)
deviation = 5.90 - price
status = "fair" if abs(deviation) <= 0.05 else ("underpriced" if deviation < 0 else "overpriced")
target = Path(os.environ.get("LLM_REASONING_ANSWER_PATH", "/app/answer.json"))
target.write_text(json.dumps({"answers": {"model_price": price, "quote_status": status}}))
PY
