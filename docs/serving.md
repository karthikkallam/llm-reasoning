# Serving and measuring a checkpoint

Install the training extra and export a trained adapter. The export stores a merged bfloat16 checkpoint and its tokenizer. Compose mounts the export directory read-only.

```sh
uv sync --locked --extra training
uv run --no-sync llm-reasoning --version
uv run --no-sync llm-reasoning export-model \
  --adapter adapters/grpo --output models/llm-reasoning
docker compose up --build --wait
```

The default image is vLLM's Linux x86-64 CPU build. Compose uses eager execution to keep startup practical on a small CPU host. On a host with the NVIDIA container runtime, use the CUDA override. [vLLM server options](https://docs.vllm.ai/en/v0.33.0/cli/serve/)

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

## Serve the V2 corpus

The HTTP contract stays at `/v1`. Select the benchmark with `--data` or the Compose environment variable. A V2 recovery task starts a fresh quote-feed session for every solve request.

```sh
uv run --no-sync llm-reasoning export-model --adapter adapters/v2-sft --output models/llm-reasoning
LLM_REASONING_DATA_DIR=data/v2 docker compose up --build --wait
curl --fail --silent http://127.0.0.1:8000/v1/tasks/validation-revision-000
```

The serving workflow uses a fixed V1 text workload to measure token throughput and client latency at concurrency one and four. The V2 adapter option also exercises V2 lookup, solving and scoring over HTTP. The analytical MCP service can run locally with `uv sync --locked --extra mcp`.
