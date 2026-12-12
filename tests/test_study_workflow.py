import json
from collections import Counter
from pathlib import Path

from llm_reasoning.schema import Answer
from llm_reasoning.study.benchmark import HOLDOUT_ROOT, StudyBenchmark
from llm_reasoning.study.workflow import workflow_metrics
from llm_reasoning.tools import make_call


def test_fresh_holdout_reuses_development_splits_and_has_no_old_inputs():
    old = StudyBenchmark()
    study = StudyBenchmark(HOLDOUT_ROOT)
    assert study.manifest.source_sha256 == old.fingerprint
    assert all(study.tasks(split) == old.tasks(split) for split in ("train", "validation"))
    fresh = study.tasks("test")
    original = [row for split in ("train", "validation", "test") for row in old.tasks(split)]
    assert len(fresh) == 800
    for key in ("id", "prompt", "input_sha256"):
        assert {getattr(row, key) for row in fresh}.isdisjoint(
            getattr(row, key) for row in original
        )

    panel = json.loads(Path("configs/v3/test-panel.json").read_text())
    assert panel["dataset_sha256"] == study.fingerprint
    selected = [row for row in fresh if row.id in panel["task_ids"]]
    assert len(selected) == len(panel["task_ids"]) == 512
    assert set(Counter((row.family, row.distribution) for row in selected).values()) == {32}


def test_holdout_finds_its_development_corpus_outside_the_checkout(tmp_path, monkeypatch):
    root = HOLDOUT_ROOT.resolve()
    original = StudyBenchmark()
    monkeypatch.chdir(tmp_path)

    holdout = StudyBenchmark(root)
    assert holdout.manifest.source_sha256 == original.fingerprint
    assert len(holdout.tasks("validation")) == 400
    assert len(holdout.tasks("test")) == 800


def test_handoff_requires_a_prior_model_turn():
    benchmark = StudyBenchmark()
    row = next(row for row in benchmark.tasks("validation") if row.family == "options")
    reference = benchmark.references("validation")[row.id]
    plan = benchmark.procedures("validation")[row.id]
    answer = Answer(answers=reference.answers)

    ordered = workflow_metrics(row.family, row, reference, plan, plan.events, answer)
    assert ordered["observation_handoffs"] == ordered["correct_observation_fields"] == 1

    reversed_calls = workflow_metrics(row.family, row, reference, plan, plan.events[::-1], answer)
    assert reversed_calls["available_dependencies"] == 1
    assert reversed_calls["ordered_dependencies"] == reversed_calls["observation_handoffs"] == 0

    batched = workflow_metrics(
        row.family,
        row,
        reference,
        plan,
        plan.events,
        answer,
        call_turns={step.call.id: 0 for step in plan.events},
    )
    assert batched["ordered_dependencies"] == 1
    assert batched["observable_dependencies"] == batched["observation_handoffs"] == 0


def test_faithful_handoff_can_propagate_a_wrong_source_value():
    benchmark = StudyBenchmark()
    row = next(row for row in benchmark.tasks("validation") if row.family == "options")
    reference = benchmark.references("validation")[row.id]
    plan = benchmark.procedures("validation")[row.id]
    episode = plan.episode(row.public())
    first = plan.events[0].call
    altered = json.loads(first.arguments) | {"prices": [80, 110, 90, 100, 75, 90]}
    wrong_vol = episode.invoke(make_call(first.name, altered, first.id)).value["volatility"]
    second = plan.events[1].call
    quote = episode.invoke(
        make_call(second.name, json.loads(second.arguments) | {"volatility": wrong_vol}, second.id)
    ).value["model_price"]
    answer = Answer(answers=reference.answers | {"fair_cents": quote * 100})
    counts = workflow_metrics(row.family, row, reference, plan, episode.invocations, answer)
    assert counts["observation_handoffs"] == counts["observation_consistent_fields"] == 1
    assert counts["correct_source_handoffs"] == counts["correct_observation_fields"] == 0


def test_observation_consistency_flags_first_close_after_recovery():
    benchmark = StudyBenchmark()
    row = next(row for row in benchmark.tasks("validation") if row.family == "revision")
    reference = benchmark.references("validation")[row.id]
    plan = benchmark.procedures("validation")[row.id]
    answer = Answer(
        answers={
            **reference.answers,
            "last_close_usd": plan.events[1].observation.value["closes"][0],
        }
    )
    result = workflow_metrics(row.family, row, reference, plan, plan.events, answer)
    assert result["expected_dependencies"] == result["observation_handoffs"] == 2
    assert result["available_observation_fields"] == result["submitted_observation_fields"] == 3
    assert result["observation_consistent_fields"] == result["correct_observation_fields"] == 2


def test_a_single_causal_replay_supplies_both_backtest_returns():
    benchmark = StudyBenchmark()
    plans = benchmark.procedures("validation")
    row = next(
        row
        for row in benchmark.tasks("validation")
        if row.family == "lookahead" and len(plans[row.id].events) == 1
    )
    reference = benchmark.references("validation")[row.id]
    plan = plans[row.id]
    result = workflow_metrics(
        row.family, row, reference, plan, plan.events, Answer(answers=reference.answers)
    )
    assert result["available_observation_fields"] == result["correct_observation_fields"] == 2
