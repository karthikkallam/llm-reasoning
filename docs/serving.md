# Serving and measuring a checkpoint

Set up the [training environment](../README.md#reproduce-the-study), then export either trained adapter. The export stores a merged bfloat16 checkpoint and the tokenizer on disk. Compose uses the directory as a read-only mount.

```sh
uv run --no-sync llm-reasoning --version
uv run --no-sync llm-reasoning export-model \
  --adapter adapters/grpo --output models/llm-reasoning
docker compose up --build --wait
```

The default image is vLLM's Linux x86-64 CPU build. On a host with the NVIDIA container runtime, use the CUDA override.

```sh
export COMPOSE_FILE=compose.yaml:compose.cuda.yaml
docker compose up --build --wait
```

The API is published on `127.0.0.1:8000`. On the Compose network, vLLM serves the checkpoint as `llm-reasoning-model`. Set `LLM_REASONING_MODEL_DIR` to use a different export directory. `GET /healthz` identifies the loaded dataset and `GET /docs` shows the request and response contracts.

```sh
curl --fail --silent http://127.0.0.1:8000/v1/tasks/test-lookahead-000

curl --fail --silent -H 'Content-Type: application/json' \
  -d '{"task_id":"test-lookahead-000","mode":"tools"}' \
  http://127.0.0.1:8000/v1/solve

curl --fail --silent -H 'Content-Type: application/json' \
  -d '{"task_id":"test-lookahead-000","answer":{"answers":{"lookahead":true,"net_return":0}}}' \
  http://127.0.0.1:8000/v1/score
```

The last request shows how to grade a partial answer. The agent receives the task and tool observations, and grading happens in a separate API call.

### Serving workload

```sh
bash scripts/benchmark-serving.sh
```

The script uses 32 held-out prompts across all families. It measures fixed 96-token completions after four warm-ups at concurrency 1 and 4. Prefix caching is disabled. vLLM saves request and output-token throughput, p50 and p95 time to first token, and end-to-end latency. A CPU run produces timing without GPU memory measurements. For CUDA runs, collect used memory on the host alongside the latency benchmark.

```sh
nvidia-smi --query-gpu=timestamp,index,name,memory.used --format=csv \
  --loop-ms=250 > runs/serving/gpu-memory.csv
```

The vLLM CPU benchmark workflow builds the same service, exercises solve and score over HTTP, and saves raw results with runner and adapter provenance. [Benchmark workflow](https://github.com/karthikkallam/llm-reasoning/actions/workflows/serving.yaml), [vLLM benchmark CLI](https://docs.vllm.ai/en/v0.33.0/benchmarking/cli/)

## MCP

```sh
uv sync --locked --extra mcp
uv run --no-sync llm-reasoning mcp
```

Add this command to a host as a stdio server launched from the repository root. The six calculations use a typed `arguments` object. For example, `calculate_volatility` accepts `{"arguments":{"prices":[100,100,110],"periods_per_year":2}}` and returns the volatility in the observation's `value` object.
