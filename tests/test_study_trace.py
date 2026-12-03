from llm_reasoning.dataset import Benchmark
from llm_reasoning.study.audit_v1 import audit
from llm_reasoning.study.trace import ExpectedCall, call_metrics, relaxed_answer
from llm_reasoning.tools import Episode, make_call


def test_relaxed_parse_does_not_guess_between_answers():
    row = Benchmark().tasks("test")[0]
    answer = '{"answers":{"volatility":0.33}}'
    assert relaxed_answer(row, f"```json\n{answer}\n```").answers == {"volatility": 0.33}
    assert relaxed_answer(row, f"{answer}\n{answer}") is None
    assert relaxed_answer(row, '{"answers":{"volatility":0.33,"volatility":0.34}}') is None


def test_semantic_metrics_distinguish_valid_from_wrong_annualization():
    row = Benchmark().tasks("test")[0]
    episode = Episode(row.public(), 3)
    step = ExpectedCall("calculate_volatility", {"prices": [100, 101, 103], "periods_per_year": 52})
    call = make_call(step.name, {**step.arguments, "periods_per_year": 252}, "wrong-frequency")
    assert episode.invoke(call).ok
    counts = call_metrics([step], episode.invocations)
    assert counts["valid_calls"] == 1
    assert counts["correct_steps"] == 0
    assert counts["complete_arguments"] == 4
    assert counts["correct_numbers"] == 3
    assert counts["correct_units"] == 0


def test_published_traces_reproduce_v1_results():
    report = audit(Benchmark())
    assert report["regraded_trials"] == 960
    assert report["grpo_log"]["tied_steps"] == report["grpo_log"]["zero_gradient_steps"] == 34
    assert report["conditions"]["sft_tools"]["overall"]["solved"] == 66
