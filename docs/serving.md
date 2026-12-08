# Serve the V3 supervised model

The primary V3 checkpoint is the seed-42 Qwen3-1.7B adapter. From the current repository root, download its release archive, check the digest, and merge the adapter for vLLM. The export uses float32 on CPU for the merge and writes a bfloat16 checkpoint and tokenizer. It downloads the pinned base weights on first use. Pass `--model-path` to reuse a verified local copy. [Release downloads](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.4.0), [Model card](../adapters/v3-sft/README.md)

```sh
uv sync --locked --extra training

release=https://github.com/karthikkallam/llm-reasoning/releases/download/v0.4.0
archive=sft-tools-1536-42-adapter.tgz
mkdir -p runs/v3/artifacts
(
  set -eu
  cd runs/v3/artifacts
  curl --fail --location --remote-name "$release/$archive"
  curl --fail --location --remote-name "$release/SHA256SUMS"
  awk -v name="$archive" '$2 == name' SHA256SUMS | shasum -a 256 -c -
  mkdir -p sft-tools-1536-42
  tar -xzf "$archive" -C sft-tools-1536-42
) &&
uv run --no-sync llm-reasoning export-model \
  --adapter runs/v3/artifacts/sft-tools-1536-42/adapter \
  --output models/llm-reasoning-v3
```

## Start the API

The default Compose profile uses vLLM's bfloat16 CPU image on Linux x86-64. The model service mounts the export read-only. The FastAPI gateway listens on `127.0.0.1:8000` and serves the V3 tasks at `/v1`. [vLLM CPU requirements](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/cpu/)

```sh
export LLM_REASONING_DATA_DIR=data/v3
export LLM_REASONING_MODEL_DIR=./models/llm-reasoning-v3
docker compose up --build --wait --wait-timeout 540
```

On a Linux host with an NVIDIA container runtime, add the CUDA Compose file with `docker compose -f compose.yaml -f compose.cuda.yaml up --build --wait`.

## Solve and rescore a validation task

The validation example estimates annualized volatility and passes the result to the position-sizing calculator. `/healthz` reports the benchmark fingerprint and `/docs` shows the request contracts.

```sh
api=http://127.0.0.1:8000
curl --fail --silent --show-error "$api/healthz"
curl --fail --silent --show-error "$api/v1/tasks/validation-volatility-000"
curl --fail --silent --show-error --max-time 360 \
  -H 'Content-Type: application/json' \
  --data '{"task_id":"validation-volatility-000","mode":"tools"}' \
  "$api/v1/solve" > runs/v3/api-solve.json

uv run --no-sync python - <<'PY' > runs/v3/api-score-request.json
import json
from pathlib import Path

attempt = json.loads(Path("runs/v3/api-solve.json").read_text())
answer = attempt["answer"]
if answer is None:
    raise SystemExit("The model did not submit an answer.")
print(json.dumps({"task_id": "validation-volatility-000", "answer": answer}))
PY

curl --fail --silent --show-error -H 'Content-Type: application/json' \
  --data-binary @runs/v3/api-score-request.json "$api/v1/score"
docker compose down
```

The gateway uses the regular tool prompt with the merged model. The research comparison uses `tool_shot`, a verified training demonstration on each task, and unmerged Transformers inference. Its latency figures apply to that evaluation workload. For prior serving benchmarks and the MCP and Harbor setup, see the archived documentation. [V3 research report](v3/report.md), [Earlier serving benchmarks](https://github.com/karthikkallam/llm-reasoning/blob/v0.3.0/docs/serving.md), [Harbor tasks](../harbor/README.md)

The Linux CPU smoke loaded the V3 corpus, completed the validation task with `calculate_volatility` and `size_position`, and passed all three fields in `/v1/score`. The saved response also passed local replay. [Passing workflow](https://github.com/karthikkallam/llm-reasoning/actions/runs/47280849213), [Verified HTTP receipt](../results/v3/serving-smoke/vllm-cpu.json)

## MCP

The stateless calculator service is also available over stdio. Launch it from the repository root if your client needs individual tools.

```sh
uv sync --locked --extra mcp
uv run --no-sync llm-reasoning mcp
```
