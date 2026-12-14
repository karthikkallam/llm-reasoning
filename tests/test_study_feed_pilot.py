import json
from copy import deepcopy

import pytest

from llm_reasoning.study.audit_feed import summarize_retries
from llm_reasoning.study.benchmark import StudyBenchmark
from llm_reasoning.study.evaluate import answer_for_training, demonstration
from llm_reasoning.study.feed_panel import load_development_panel, load_holdout_panel
from llm_reasoning.study.feed_pilot import (
    DEMO_ID,
    DEMONSTRATION_ARMS,
    SavedGenerations,
    cents_accuracy_difference,
    comparison_settings,
    conversion_demonstration,
    evaluate_trial,
    verify_holdout_protocol,
    verify_trial,
)


def model_turn(*arguments):
    text = "\n".join(
        f"<tool_call>{json.dumps({'name': 'read_closes', 'arguments': args})}</tool_call>"
        for args in arguments
    )
    return {"text": text, "tokens": 45, "prompt_tokens": 1000}


def test_copying_retry_metadata_changes_execution_and_can_be_replayed():
    case = load_development_panel()[2]
    original = case.procedure.feed.original.model_dump()
    requested = case.procedure.feed.replacement.model_dump()
    retry = requested | {"unit": "usd"}
    generations = [model_turn(original), model_turn(retry), {"text": "", "tokens": 1}]

    native = evaluate_trial(SavedGenerations(generations), case, (), "native")
    corrected = evaluate_trial(SavedGenerations(generations), case, (), "copy_metadata")
    assert native["metadata_edit"] is None
    assert corrected["metadata_edit"] == {
        "call_id": "call-1-0",
        "feedback_call_id": "call-0-0",
        "original_arguments": retry,
        "amended_arguments": requested,
        "applied": True,
        "executed": True,
    }
    assert summarize_retries([native])["first_retry_retrieved"] == 0
    assert summarize_retries([corrected])["first_retry_retrieved"] == 1
    assert corrected["attempt"]["invocations"][1]["observation"]["value"]["unit"] == "cents"
    assert corrected["attempt"]["generated_tokens"] == native["attempt"]["generated_tokens"]

    trace = corrected | {"generations": generations}
    verify_trial(trace, case, (), "copy_metadata")
    damaged = deepcopy(trace)
    damaged["metadata_edit"]["original_arguments"]["unit"] = "cents"
    with pytest.raises(ValueError, match="disagrees with its saved model generations"):
        verify_trial(damaged, case, (), "copy_metadata")


def test_copy_uses_live_feedback_from_an_earlier_turn():
    example, _, case = load_development_panel()[:3]
    shots = demonstration(
        example.row.prompt, example.procedure.events, answer_for_training(example.reference)
    )
    original = case.procedure.feed.original.model_dump()
    requested = case.procedure.feed.replacement.model_dump()
    wrong_unit = requested | {"unit": "usd"}
    generations = [model_turn(original, wrong_unit), model_turn(wrong_unit), model_turn(wrong_unit)]

    corrected = evaluate_trial(SavedGenerations(generations), case, shots, "copy_metadata")
    invocations = corrected["attempt"]["invocations"]
    assert [event["observation"]["error"] for event in invocations] == [
        "series_moved",
        "unknown_request",
        None,
    ]
    assert corrected["metadata_edit"]["call_id"] == "call-1-0"
    assert summarize_retries([corrected])["retrieved_after_feedback"] == 1
    assert corrected["attempt"]["stop"] == "tool_limit"


def test_correct_native_retry_preserves_arguments_and_stops_the_intervention():
    case = load_development_panel()[1]
    original = case.procedure.feed.original.model_dump()
    requested = case.procedure.feed.replacement.model_dump()
    generations = [
        model_turn(original),
        model_turn(requested),
        model_turn(original),
        {"text": "", "tokens": 1},
    ]

    corrected = evaluate_trial(SavedGenerations(generations), case, (), "copy_metadata")
    assert corrected["metadata_edit"]["call_id"] == "call-1-0"
    assert corrected["metadata_edit"]["applied"] is False
    assert corrected["metadata_edit"]["executed"] is True
    assert corrected["attempt"]["invocations"][2]["observation"]["error"] == "unit_required"


def test_matched_training_example_changes_feed_units_and_keeps_dollar_answer():
    benchmark = StudyBenchmark()
    row = next(row for row in benchmark.tasks("train") if row.id == DEMO_ID)
    procedure = benchmark.procedures("train")[DEMO_ID]
    reference = benchmark.references("train")[DEMO_ID]
    baseline = demonstration(row.prompt, procedure.events, answer_for_training(reference))
    example = conversion_demonstration(row, procedure, reference)

    assert example[:2] == baseline[:2]
    error = json.loads(example[2]["content"])
    assert error["error"] == "series_moved"
    assert error["value"] == {"series": procedure.feed.replacement.series, "unit": "cents"}
    assert json.loads(example[3]["tool_calls"][0]["function"]["arguments"]) == error["value"]
    reported = json.loads(example[4]["content"])["value"]
    assert reported["unit"] == "cents"
    assert reported["closes"] == [round(price * 100) for price in procedure.feed.closes_usd]
    assert example[-1] == baseline[-1]
    assert (
        json.loads(example[-1]["content"])["answers"]["last_close_usd"]
        == reported["closes"][-1] / 100
    )


def test_demonstration_arm_uses_the_same_retry_edit():
    case = load_development_panel()[2]
    feed = case.procedure.feed
    original = feed.original.model_dump()
    wrong_unit = feed.replacement.model_dump() | {"unit": "usd"}
    generations = [model_turn(original), model_turn(wrong_unit), {"text": "", "tokens": 1}]

    trial = evaluate_trial(SavedGenerations(generations), case, (), "conversion_demo")
    assert trial["metadata_edit"]["applied"] is True
    assert summarize_retries([trial])["first_retry_retrieved"] == 1
    verify_trial(trial | {"generations": generations}, case, (), "conversion_demo")


def test_holdout_uses_the_selected_development_settings():
    settings, _ = comparison_settings(load_holdout_panel(), DEMONSTRATION_ARMS)
    assert verify_holdout_protocol(settings)["draws"] == 10000

    changed = settings | {"conversion_context_sha256": "0" * 64}
    with pytest.raises(ValueError, match="selected protocol changed conversion_context_sha256"):
        verify_holdout_protocol(changed)


def test_paired_cents_interval_resamples_paths_and_excludes_rename_controls():
    cases = [case for case in load_holdout_panel() if case.pair_id < 4]
    trials = {}
    for case in cases:
        for arm in DEMONSTRATION_ARMS:
            success = arm == "conversion_demo"
            if case.row.group != "rename_only" and case.pair_id >= 2:
                success = not success
            trials[case.row.id, arm] = {"grade": {"success": success}}

    effect = cents_accuracy_difference(trials, cases, draws=10000, seed=23)
    assert effect["cases"] == 8
    assert effect["paths"] == 4
    assert effect["difference_pp"] == 0.0
    assert effect["ci95_pp"] == [-100.0, 100.0]
