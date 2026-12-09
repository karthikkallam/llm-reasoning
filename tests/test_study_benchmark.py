import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from llm_reasoning.dataset import Benchmark
from llm_reasoning.study import evaluate
from llm_reasoning.study.benchmark import FAMILIES, StudyBenchmark
from llm_reasoning.tools import make_call


def test_v2_split_sizes_and_no_input_overlap():
    benchmark = StudyBenchmark()
    seen = set()
    for split, n_id, n_ood in (("train", 500, 0), ("validation", 50, 0), ("test", 50, 50)):
        rows = benchmark.tasks(split)
        counts = Counter((row.family, row.distribution) for row in rows)
        for family in FAMILIES:
            assert counts[family, "id"] == n_id
            assert counts[family, "ood"] == n_ood
        for row in rows:
            assert row.input_sha256 not in seen
            seen.add(row.input_sha256)
            assert "distribution" not in row.public().model_dump()
    assert len(seen) == 5200


def test_live_feed_requires_recovery_and_has_isolated_call_limits():
    benchmark = StudyBenchmark()
    tasks = {row.id: row for row in benchmark.tasks("test")}
    task = tasks["test-revision-050"]
    procedure = benchmark.procedures("test")[task.id]
    left = procedure.episode(task.public())
    right = procedure.episode(task.public())
    first, retry, calculator = procedure.events
    response = left.invoke(first.call)
    assert response.error == "unit_required"
    assert response.value == {"series": procedure.feed.replacement.series, "unit": "cents"}
    assert left.invoke(retry.call).value["unit"] == "cents"
    assert left.invoke(calculator.call).ok
    assert left.invoke(make_call("read_closes", {}, "fourth")).error == "tool_limit"
    assert right.invocations == []
    assert right.invoke(first.call) == response
    assert len(right.invocations) == 1


def test_scale_panels_are_nested_and_balanced():
    benchmark = StudyBenchmark()
    by_id = {row.id: row for row in benchmark.tasks("test")}
    universe = set(by_id)
    for filename, per_stratum in (
        ("test-panel.json", 16),
        ("scale-panel.json", 4),
        ("scale-pilot-panel.json", 2),
    ):
        layout = json.loads(Path("configs/study", filename).read_text())
        assert layout["dataset_sha256"] == benchmark.fingerprint
        panel = set(layout["task_ids"])
        assert len(panel) == 16 * per_stratum
        assert panel <= universe
        counts = Counter((by_id[task].family, by_id[task].distribution) for task in panel)
        assert set(counts.values()) == {per_stratum}
        universe = panel


@pytest.mark.parametrize(
    ("task_ids", "error"),
    [
        ([], "task_ids must be a nonempty list of strings"),
        ("validation-volatility-000", "task_ids must be a nonempty list of strings"),
        ([{}], "task_ids must be a nonempty list of strings"),
        (["validation-volatility-000"] * 2, "duplicate IDs"),
        (["test-volatility-000"], "outside the selected split"),
    ],
)
def test_evaluation_rejects_invalid_panels_before_loading_model(
    tmp_path, monkeypatch, capsys, task_ids, error
):
    panel = tmp_path / "panel.json"
    output = tmp_path / "run"
    panel.write_text(json.dumps({"dataset_sha256": Benchmark().fingerprint, "task_ids": task_ids}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--suite",
            "v1",
            "--condition",
            "tools",
            "--panel",
            str(panel),
            "--output",
            str(output),
        ],
    )

    def should_not_load(*args, **kwargs):
        pytest.fail("Panel validation must finish before loading model weights.")

    monkeypatch.setattr(evaluate, "StudyBackend", should_not_load)
    with pytest.raises(SystemExit) as failure:
        evaluate.main()
    assert failure.value.code == 2
    assert error in capsys.readouterr().err
    assert not output.exists()
