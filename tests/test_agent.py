import json

import pytest

from llm_reasoning.agent import Generation, qwen_generation, run_agent
from llm_reasoning.grading import grade_answer, grade_text
from llm_reasoning.rollouts import ResearchEnvironment, reward_rollouts
from llm_reasoning.schema import AnswerField, Reference, Task
from llm_reasoning.tools import Episode, make_call


@pytest.fixture
def task():
    return Task(
        id="test-volatility-000",
        family="volatility",
        prompt="Return the volatility and its flag.",
        fields=(
            AnswerField(name="volatility", kind="number", abs_tol=0.000051),
            AnswerField(name="high", kind="boolean"),
        ),
    )


@pytest.fixture
def gold(task):
    return Reference(id=task.id, answers={"volatility": 0.123456, "high": False})


@pytest.mark.parametrize(
    "text",
    [
        '{"answers":{"volatility":NaN,"high":false}}',
        '{"answers":{"volatility":1e1000,"high":false}}',
        '{"answers":{"volatility":0,"volatility":0.123456,"high":false}}',
        '~~~json\n{"answers":{"volatility":0.123456,"high":false}}\n~~~',
        "I think the answer is 0.12.",
    ],
)
def test_malformed_answers_cannot_receive_credit(task, gold, text):
    grade = grade_text(task, gold, text)
    assert not grade.success
    assert grade.format_error
    assert grade.field_accuracy == 0


def test_numerical_tolerance_and_wrong_types(task, gold):
    assert grade_text(task, gold, '{"answers":{"volatility":0.1235,"high":false}}').success
    grade = grade_text(task, gold, '{"answers":{"volatility":"0.1235","high":false}}')
    assert grade.field_accuracy == 0.5
    assert grade.fields["volatility"] == "wrong_type"
    assert not grade_text(task, gold, '{"answers":{"volatility":true,"high":0}}').success


def test_submit_acknowledges_shape_without_exposing_correctness(task, gold):
    episode = Episode(task, 3)
    reply = episode.invoke(
        make_call(
            "submit_answer",
            {
                "answers": {
                    "volatility": 0,
                    "high": True,
                }
            },
            "one",
        )
    )
    assert reply.value == {"accepted": True}
    assert not grade_answer(task, gold, episode.submission).success
    assert len(episode.invocations) == 1
    assert (
        episode.invoke(make_call("submit_answer", {"answers": gold.answers}, "two")).error
        == "closed"
    )


def test_agent_revises_after_invalid_inputs(task, gold):
    class Backend:
        def generate(self, messages, tools, max_tokens, seed):
            if messages[-1]["role"] == "tool":
                feedback = json.loads(messages[-1]["content"])
                assert feedback["error"] == "invalid_arguments"
                return Generation(content=json.dumps({"answers": gold.answers}), tokens=20)
            assert all("answers" not in message.get("content", "") for message in messages[1:])
            call = make_call(
                "calculate_volatility",
                {"prices": [1, 0, 2], "periods_per_year": 12},
                "call",
            )
            return Generation(calls=(call,), tokens=30)

    attempt = run_agent(Backend(), task, tools_enabled=True)
    assert len(attempt.turns) == 2
    assert attempt.generated_tokens == 50
    assert attempt.invocations[0].observation.error == "invalid_arguments"
    assert attempt.invocations[0].call.id == attempt.turns[0].calls[0].id
    assert grade_answer(task, gold, attempt.answer).success


def test_agent_stops_past_tool_budget(task):
    class Backend:
        def generate(self, messages, tools, max_tokens, seed):
            return Generation(calls=(make_call("impossible", {}, "call"),), tokens=1)

    attempt = run_agent(Backend(), task, tools_enabled=True)
    assert attempt.stop == "tool_limit"
    assert len(attempt.invocations) == 3
    assert len(attempt.turns) == 4


def test_qwen_tool_parsing_keeps_malformed_calls_visible():
    sample = '<tool_call>{"name":"price_option","arguments":{"kind":"put"}}</tool_call>'
    parsed = qwen_generation(sample + "<tool_call>{", 80)
    assert len(parsed.calls) == 2
    assert parsed.calls[0].name == "price_option"
    assert parsed.calls[1].arguments == ""


def test_rollouts_reset_and_invalid_calls_reduce_verifiable_reward(task, gold):
    valid = ResearchEnvironment({task.id: task})
    invalid = ResearchEnvironment({task.id: task})
    valid.reset(task.id)
    invalid.reset(task.id)
    invalid.calculate_volatility([1.0, 0.0, 2.0], 252)
    invalid.submit_answer(gold.answers)
    valid.submit_answer(gold.answers)
    assert reward_rollouts([[], []], [valid, invalid], {task.id: gold}) == [1.0, 0.95]
    invalid.reset(task.id)
    assert reward_rollouts([[]], [invalid], {task.id: gold}) == [0.0]
