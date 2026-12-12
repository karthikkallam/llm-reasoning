import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_reasoning.dataset import Benchmark
from llm_reasoning.study import evaluate
from llm_reasoning.study.analyze import (
    build_summary,
    load_run,
    paired_delta,
    regrade,
    verify_summary,
)
from llm_reasoning.study.audit_feed import audit as audit_feed
from llm_reasoning.study.audit_feed import summarize_retries
from llm_reasoning.study.audit_v1 import audit
from llm_reasoning.study.benchmark import HOLDOUT_ROOT, StudyBenchmark
from llm_reasoning.study.trace import ExpectedCall, call_metrics, relaxed_answer
from llm_reasoning.tools import Episode, make_call


def test_relaxed_parse_does_not_guess_between_answers():
    row = Benchmark().tasks("test")[0]
    answer = '{"answers":{"volatility":0.33}}'
    assert relaxed_answer(row, f"```json\n{answer}\n```").answers == {"volatility": 0.33}
    assert relaxed_answer(row, f"{answer}\n{answer}") is None
    assert relaxed_answer(row, '{"answers":{"volatility":0.33,"volatility":0.34}}') is None


def test_feed_audit_reproduces_the_published_retry_failure():
    runs = audit_feed()["runs"]
    assert runs["sft-17b"]["regraded"] == runs["upstream-4b"]["regraded"] == 64
    for run in runs.values():
        familiar = run["by_distribution"]["id"]
        assert familiar["feedback_errors"] == {"series_moved": 32}
        assert familiar["first_retry_units"] == {"usd -> usd": 32}
        assert familiar["retrieved_after_feedback"] == familiar["exact"] == 32

    supervised = runs["sft-17b"]["by_distribution"]["ood"]
    assert supervised["feedback_errors"] == {"unit_required": 32}
    assert supervised["first_retry_series_correct"] == supervised["first_retries"] == 32
    assert supervised["first_retry_units"] == {"cents -> usd": 32}
    assert supervised["retrieved_after_feedback"] == supervised["exact"] == 0

    upstream = runs["upstream-4b"]["by_distribution"]["ood"]
    assert upstream["first_retry_units"] == {"cents -> cents": 31, "cents -> usd": 1}
    assert upstream["retrieved_after_feedback"] == 31
    assert upstream["exact"] == 29


def test_batched_feed_calls_do_not_count_as_a_retry_after_feedback():
    _, trials = load_run(Path("results/v3/heldout/sft-17b/tool_shot"))
    trial = next(
        row for row in trials if (row["family"], row["distribution"]) == ("revision", "id")
    )
    first, second, *later = trial["attempt"]["turns"]
    batched = first | {"calls": first["calls"] + second["calls"]}
    trial["attempt"]["turns"] = [batched, *later]

    result = summarize_retries([trial])
    assert result["feedback_errors"] == {"series_moved": 1}
    assert result["first_retries"] == result["retrieved_after_feedback"] == 0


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


def test_published_v2_tool_audit_detects_a_changed_argument_count():
    settings, trials = load_run(Path("results/v2/validation/sft-main-42/tools"))
    assert regrade(settings, trials) == len(trials)
    trials[0]["semantic"]["correct_arguments"] += 1
    with pytest.raises(ValueError, match="Saved tool metrics"):
        regrade(settings, trials)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("grade", "Saved grade disagrees with trace"),
        ("missing", "expected a nonempty subset of the original tasks"),
        ("unfinished", "matched original trials are unfinished"),
    ],
)
def test_replay_check_rejects_invalid_original_trials(tmp_path, defect, message):
    condition = Path("sft-17b/tool_shot")
    results = Path("results/v3")
    settings, originals = load_run(results / "heldout" / condition)
    replay = results / "reproduction" / condition
    _, replay_trials = load_run(replay)
    task_id = replay_trials[0]["id"]
    original = next(trial for trial in originals if trial["id"] == task_id)
    if defect == "grade":
        original["grade"]["success"] = not original["grade"]["success"]
    elif defect == "missing":
        originals.remove(original)
        settings["task_ids"].remove(task_id)
    else:
        original["infrastructure_error"] = "Model server unavailable"
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    (tmp_path / "traces.jsonl").write_text("".join(json.dumps(row) + "\n" for row in originals))
    receipt = tmp_path / "receipt.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/check_reproduction.py",
            "--pair",
            str(tmp_path),
            str(replay),
            "configs/v3/replay-panel.json",
            "--output",
            str(receipt),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr
    assert not receipt.exists()


def test_v3_audit_detects_reordered_invocations():
    settings, trials = load_run(Path("results/v3/validation/pilot-tools-42/tools"))
    assert regrade(settings, trials) == len(trials)
    trial = next(
        row
        for row in trials
        if row["family"] != "revision" and len(row["attempt"]["invocations"]) > 1
    )
    trial["attempt"]["invocations"].reverse()
    with pytest.raises(ValueError, match="Invocation order"):
        regrade(settings, [trial])


def test_v3_audit_rejects_an_incorrect_trial_stratum():
    settings, trials = load_run(Path("results/v3/validation/pilot-tools-42/tools"))
    mislabeled = {**trials[0], "distribution": "ood"}
    with pytest.raises(ValueError, match="Saved trial stratum"):
        regrade(settings, [mislabeled])


@pytest.mark.parametrize(
    ("section", "field", "value", "error"),
    [
        ("generation", "prompt_tokens", True, "Invalid prompt token count"),
        ("turn", "tokens", -1, "Invalid completion token count"),
        ("attempt", "generated_tokens", 0, "Saved token total disagrees"),
        ("settings", "token_budget", 1, "Generated tokens exceed the configured budget"),
    ],
)
def test_trace_audit_checks_recorded_token_usage(section, field, value, error):
    settings, trials = load_run(Path("results/v3/validation/pilot-tools-42/tools"))
    trial = trials[0]
    parts = {
        "generation": trial["generations"][0],
        "turn": trial["attempt"]["turns"][0],
        "attempt": trial["attempt"],
        "settings": settings,
    }
    parts[section][field] = value
    with pytest.raises(ValueError, match=error):
        regrade(settings, [trial])


def test_study_resume_rejects_a_mislabeled_cached_trial(tmp_path, monkeypatch):
    _, saved = load_run(Path("results/v3/validation/pilot-tools-42/tools"))
    trial = saved[0]
    case = next(
        case
        for case in evaluate.v2_cases(StudyBenchmark(HOLDOUT_ROOT), "validation", None)
        if case.row.id == trial["id"]
    )
    cache = tmp_path / "trials"
    cache.mkdir()
    trial_path = cache / f"{case.row.id}.json"
    trial_path.write_text(json.dumps(trial))

    def should_not_run(*args, **kwargs):
        pytest.fail("A cached trial should not run inference.")

    monkeypatch.setattr(evaluate, "run_case", should_not_run)
    args = ([case], evaluate.CONDITIONS["tools"], None, tmp_path, {"suite": "v3"})
    evaluate.run_panel(*args, seed=42, token_budget=640)
    trace = tmp_path / "traces.jsonl"
    assert json.loads(trace.read_text()) == trial

    trial_path.write_text(json.dumps(trial | {"distribution": "ood"}))
    with pytest.raises(ValueError, match="Saved trial metadata"):
        evaluate.run_panel(*args, seed=42, token_budget=640)
    assert json.loads(trace.read_text()) == trial


def test_restricted_comparison_rejects_duplicate_panel_ids(tmp_path):
    root = Path("results/v3/validation")
    runs = {
        "standard": str(root / "pilot-tools-42/tools"),
        "upstream": str(root / "upstream-tools-42/tools"),
    }
    settings, _ = load_run(Path(runs["standard"]))
    panel = tmp_path / "panel.json"
    panel.write_text(
        json.dumps(
            {
                "dataset_sha256": settings["dataset_sha256"],
                "task_ids": [settings["task_ids"][0]] * 2,
            }
        )
    )
    comparisons = [{"after": "standard", "before": "upstream", "panel": str(panel)}]

    with pytest.raises(ValueError, match="panel contains duplicate IDs"):
        build_summary(runs, comparisons)


def test_exact_paired_test_counts_only_disagreements():
    baseline = [
        {"id": str(index), "family": "revision", "distribution": "id", "grade": {"success": False}}
        for index in range(8)
    ]
    treatment = [{**row, "grade": {"success": index < 4}} for index, row in enumerate(baseline)]
    result = paired_delta(treatment, baseline)
    assert result["gained"] == 4 and result["lost"] == 0
    assert result["exact_p_value"] == 0.125


@pytest.mark.parametrize("swap", [False, True])
def test_paired_delta_rejects_unfinished_and_repeated_trials_in_either_run(swap):
    finished = {
        "id": "test-revision-000",
        "family": "revision",
        "distribution": "id",
        "grade": {"success": True},
    }
    unfinished = {
        **{key: value for key, value in finished.items() if key != "grade"},
        "infrastructure_error": "Model server unavailable",
    }
    for invalid, message in (
        ([unfinished], "completed grade for test-revision-000"),
        ([finished, finished], "repeated task IDs"),
    ):
        pair = ([finished], invalid) if swap else (invalid, [finished])
        with pytest.raises(ValueError, match=message):
            paired_delta(*pair)


def test_summary_verification_allows_only_binomial_roundoff():
    saved = {"pair": {"gained": 86, "lost": 44, "exact_p_value": 0.0002895487737632642}}
    same = {"pair": {**saved["pair"], "exact_p_value": 0.0002895487737632644}}
    verify_summary(saved, same)
    with pytest.raises(ValueError, match=r"pair\.gained"):
        verify_summary(saved, {"pair": {**same["pair"], "gained": 85}})
    with pytest.raises(ValueError, match=r"pair\.exact_p_value"):
        verify_summary(saved, {"pair": {**same["pair"], "exact_p_value": 0.00029}})
