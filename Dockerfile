FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
ENV UV_NO_CACHE=1 UV_NO_MANAGED_PYTHON=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable
COPY data/benchmark ./data/benchmark
COPY data/v2 ./data/v2
COPY data/v3 ./data/v3

USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["/app/.venv/bin/llm-reasoning"]
CMD ["serve", "--host", "0.0.0.0"]
