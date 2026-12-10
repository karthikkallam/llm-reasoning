import asyncio
import json

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from llm_reasoning import __version__
from llm_reasoning.agent import BackendError, Generation
from llm_reasoning.backends import VLLMBackend
from llm_reasoning.cli import _run, build_parser
from llm_reasoning.dataset import Benchmark
from llm_reasoning.evaluation import evaluate, few_shot_examples, shots_for, summarize
from llm_reasoning.serving import create_app
from llm_reasoning.smoke import offline_example


class ZeroVolatility:
    def generate(self, messages, tools, max_tokens, seed):
        assert messages[0]["role"] == "system"
        return Generation(content='{"answers":{"volatility":0}}', tokens=12)


def test_api_lookup_solve_and_score():
    benchmark = Benchmark()
    task_id = "test-volatility-000"
    client = TestClient(create_app(benchmark, ZeroVolatility()))
    assert client.get("/openapi.json").json()["info"] == {
        "title": "LLM Reasoning",
        "version": __version__,
    }
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["dataset_sha256"] == benchmark.fingerprint
    response = client.get(f"/v1/tasks/{task_id}")
    assert response.status_code == 200
    assert set(response.json()) == {"id", "family", "fields", "prompt"}
    assert client.get("/v1/tasks/test-volatility-999").status_code == 404
    attempt = client.post("/v1/solve", json={"task_id": task_id, "mode": "zero"})
    assert attempt.status_code == 200
    assert attempt.json()["answer"] == {"answers": {"volatility": 0}}
    grade = client.post(
        "/v1/score",
        json={
            "task_id": task_id,
            "answer": {"answers": benchmark.references("test")[task_id].answers},
        },
    )
    assert grade.status_code == 200
    assert grade.json()["success"]
    assert client.post("/v1/solve", json={"task_id": task_id, "mode": "invalid"}).status_code == 422


def test_api_maps_backend_errors():
    class Unavailable:
        def generate(self, messages, tools, max_tokens, seed):
            raise BackendError("Timed out.")

    client = TestClient(create_app(Benchmark(), Unavailable()))
    assert client.post("/v1/solve", json={"task_id": "test-volatility-000"}).status_code == 502


@pytest.mark.parametrize("server_error", [False, True])
def test_serve_closes_vllm_client_when_server_exits(monkeypatch, server_error):
    backend = VLLMBackend("http://model:8000/v1", "llm-reasoning-model")
    monkeypatch.setattr("llm_reasoning.backends.VLLMBackend", lambda *args, **kwargs: backend)

    def serve(app, **kwargs):
        assert not backend._client.is_closed
        if server_error:
            raise OSError("Server could not bind.")
        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200

    monkeypatch.setattr(uvicorn, "run", serve)
    args = build_parser().parse_args(["serve"])
    if server_error:
        with pytest.raises(OSError, match="could not bind"):
            _run(args)
    else:
        _run(args)
    assert backend._client.is_closed


def test_app_lifespan_closes_backend_when_cancelled():
    backend = VLLMBackend("http://model:8000/v1", "llm-reasoning-model")
    app = create_app(Benchmark(), backend, backend.close)

    async def cancel():
        async with app.router.lifespan_context(app):
            assert not backend._client.is_closed
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel())
    assert backend._client.is_closed


def test_evaluation_restarts_from_completed_trials_and_summarizes(tmp_path):
    kwargs = {"split": "test", "per_family": 1, "seed": 42, "backend_info": {"name": "fixture"}}
    benchmark = Benchmark()
    evaluate(benchmark, tmp_path, "base_zero", ZeroVolatility, **kwargs)

    def should_not_load():
        pytest.fail("A completed evaluation should not reload its model.")

    evaluate(benchmark, tmp_path, "base_zero", should_not_load, **kwargs)
    evaluate(benchmark, tmp_path, "base_tools", ZeroVolatility, **kwargs)
    report = summarize(tmp_path)
    assert report["conditions"]["base_zero"]["overall"]["scored"] == 8
    comparison = report["comparisons"]["tool_access"]
    assert comparison["pairs"] == 8
    assert comparison["interval_95"] == [0, 0]
    with pytest.raises(ValueError, match="different settings"):
        evaluate(benchmark, tmp_path, "base_zero", ZeroVolatility, **(kwargs | {"seed": 7}))

    run = tmp_path / "base_zero"
    original_trace = (run / "traces.jsonl").read_bytes()
    trial_path = run / "trials" / "test-volatility-000.json"
    trial = json.loads(trial_path.read_text())
    trial_path.write_text(json.dumps(trial | {"id": "test-volatility-001"}))
    with pytest.raises(ValueError, match=r"test-volatility-000\.json does not match"):
        evaluate(benchmark, tmp_path, "base_zero", should_not_load, **kwargs)
    assert (run / "traces.jsonl").read_bytes() == original_trace


def test_offline_example():
    assert offline_example()["solved"]


def test_cli_version_matches_package(capsys):
    with pytest.raises(SystemExit) as exit_status:
        build_parser().parse_args(["--version"])
    assert exit_status.value.code == 0
    assert capsys.readouterr().out.strip() == f"llm-reasoning {__version__}"


def test_vllm_uses_the_served_model_and_normalizes_tool_calls():
    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "llm-reasoning-model"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["parallel_tool_calls"] is False
        assert body["max_tokens"] == 64
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "the-call",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": '{"answers":{"volatility":0.123}}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"completion_tokens": 26},
            },
        )

    backend = VLLMBackend("http://model:8000/v1", "llm-reasoning-model")
    backend.close()
    backend._client = httpx.Client(
        base_url="http://model:8000/v1/", transport=httpx.MockTransport(respond)
    )
    try:
        generation = backend.generate(
            [{"role": "user", "content": "Return the volatility."}],
            [{"type": "function", "function": {"name": "submit_answer"}}],
            64,
            42,
        )
    finally:
        backend.close()
    assert generation.tokens == 26
    assert generation.calls[0].name == "submit_answer"


@pytest.mark.parametrize(
    ("message", "tokens"),
    [
        ("not a message object", 12),
        ({"content": False}, 12),
        ({"content": "", "tool_calls": {}}, 12),
        ({"content": ""}, True),
        ({"content": ""}, "12"),
        ({"content": ""}, -1),
        ({"content": ""}, 513),
    ],
)
def test_api_maps_malformed_vllm_completions_to_bad_gateway(message, tokens):
    def respond(request):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message}],
                "usage": {"completion_tokens": tokens},
            },
        )

    backend = VLLMBackend("http://model:8000/v1", "llm-reasoning-model")
    backend.close()
    with httpx.Client(
        base_url="http://model:8000/v1/", transport=httpx.MockTransport(respond)
    ) as model_client:
        backend._client = model_client
        with TestClient(create_app(Benchmark(), backend)) as client:
            response = client.post("/v1/solve", json={"task_id": "test-volatility-000"})
    assert response.status_code == 502
    assert response.json()["detail"] == "vLLM did not return a usable chat completion."


def test_few_shot_examples_cannot_repeat_the_current_task():
    benchmark = Benchmark()
    task = next(row for row in benchmark.tasks("train") if row.id == "train-volatility-011")
    shots = shots_for(task, few_shot_examples(benchmark))
    assert len(shots) == 4
    assert all(message["content"] != task.prompt for message in shots)


def test_mcp_registers_only_stateless_tools():
    pytest.importorskip("mcp")
    from llm_reasoning.mcp_server import create_server
    from llm_reasoning.tools import ANALYTICAL_TOOLS

    async def run():
        server = create_server()
        tools = await server.list_tools()
        assert {tool.name for tool in tools} == ANALYTICAL_TOOLS.keys()
        result = await server.call_tool(
            "calculate_volatility",
            {
                "arguments": {"prices": [100, 100, 110], "periods_per_year": 2},
            },
        )
        assert "volatility" in str(result)
        assert "true" in str(result).lower()

    asyncio.run(run())


def test_v2_api_replays_the_dynamic_feed_without_exposing_hidden_prices():
    from llm_reasoning.study.benchmark import StudyBenchmark

    benchmark = StudyBenchmark()
    task_id = "test-revision-050"
    plan = benchmark.procedures("test")[task_id]
    answer = benchmark.references("test")[task_id]

    class FeedClient:
        def generate(self, messages, tools, max_tokens, seed):
            responses = sum(message["role"] == "tool" for message in messages)
            assert "read_closes" in {tool["function"]["name"] for tool in tools}
            if responses < len(plan.events):
                return Generation(calls=(plan.events[responses].call,), tokens=15)
            return Generation(content=json.dumps({"answers": answer.answers}), tokens=15)

    client = TestClient(create_app(benchmark, FeedClient()))
    task = client.get(f"/v1/tasks/{task_id}").json()
    assert set(task) == {"id", "family", "fields", "prompt"}
    assert str(plan.feed.closes_usd[0]) not in task["prompt"]
    result = client.post("/v1/solve", json={"task_id": task_id}).json()
    assert result["invocations"][0]["observation"]["error"] == "unit_required"
    assert result["invocations"][1]["observation"]["ok"]
    verdict = client.post("/v1/score", json={"task_id": task_id, "answer": result["answer"]})
    assert verdict.json()["success"]


def test_v2_api_dispatches_the_position_sizing_calculator():
    from llm_reasoning.study.benchmark import StudyBenchmark

    benchmark = StudyBenchmark()
    task_id = "validation-volatility-000"
    plan = benchmark.procedures("validation")[task_id]
    answer = benchmark.references("validation")[task_id]

    class SizingClient:
        def generate(self, messages, tools, max_tokens, seed):
            observed = [
                json.loads(message["content"]) for message in messages if message["role"] == "tool"
            ]
            assert all(result["ok"] for result in observed)
            if len(observed) < len(plan.events):
                return Generation(calls=(plan.events[len(observed)].call,), tokens=15)
            return Generation(content=json.dumps({"answers": answer.answers}), tokens=15)

    client = TestClient(create_app(benchmark, SizingClient()))
    result = client.post("/v1/solve", json={"task_id": task_id})
    assert result.status_code == 200
    invocations = result.json()["invocations"]
    assert [event["call"]["name"] for event in invocations] == [
        "calculate_volatility",
        "size_position",
    ]
    assert invocations[-1]["observation"]["ok"]


def test_mcp_stdio_handshake_and_call():
    pytest.importorskip("mcp")
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        process = StdioServerParameters(
            command=sys.executable, args=["-m", "llm_reasoning.cli", "mcp"]
        )
        async with stdio_client(process) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool(
                    "calculate_volatility",
                    {"arguments": {"prices": [90, 92, 95], "periods_per_year": 52}},
                )
                assert not result.isError
                assert result.structuredContent["ok"]

    asyncio.run(run())
