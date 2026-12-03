#!/usr/bin/env bash
set -euo pipefail

results="${1:-runs/serving}"
model_dir="${LLM_REASONING_MODEL_DIR:-models/llm-reasoning}"
container_prompts="/tmp/llm-reasoning-prompts.jsonl"
mkdir -p "$results"

uv run --no-sync python scripts/serving_prompts.py \
  --tokenizer "$model_dir" --output "$results/prompts.jsonl"
docker compose cp "$results/prompts.jsonl" "model:$container_prompts"

for concurrency in 1 4; do
  filename="concurrency-$concurrency.json"
  docker compose exec -T model vllm bench serve \
    --base-url http://127.0.0.1:8000 --endpoint /v1/completions --backend vllm \
    --model llm-reasoning-model --tokenizer /model \
    --dataset-name custom --dataset-path "$container_prompts" --skip-chat-template \
    --custom-output-len 96 --num-prompts 32 --num-warmups 4 --ignore-eos \
    --max-concurrency "$concurrency" --seed 42 --temperature 0.7 --top-p 0.8 --top-k 20 \
    --percentile-metrics ttft,e2el --metric-percentiles 50,95 \
    --disable-tqdm --save-result --save-detailed --result-dir /tmp --result-filename "$filename"
  docker compose cp "model:/tmp/$filename" "$results/$filename"
done
