import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from llm_reasoning.dataset import SPLITS, Benchmark, write_json
from llm_reasoning.generate import GENERATORS, PER_FAMILY, generate_dataset
from llm_reasoning.grading import grade_answer
from llm_reasoning.schema import Answer


def test_frozen_benchmark_is_balanced_and_split_by_groups_and_inputs():
    benchmark = Benchmark()
    groups_by_split = {}
    fingerprints = set()
    for split in SPLITS:
        rows = benchmark.tasks(split)
        assert Counter(row.family for row in rows) == dict.fromkeys(GENERATORS, PER_FAMILY[split])
        assert fingerprints.isdisjoint(row.input_sha256 for row in rows)
        fingerprints.update(row.input_sha256 for row in rows)
        groups_by_split[split] = {row.group for row in rows}
        gold = benchmark.references(split)
        assert set(gold) == {row.id for row in rows}
        for row in rows:
            assert grade_answer(row, gold[row.id], Answer(answers=gold[row.id].answers)).success
            assert "answers" not in row.public().model_dump()
        for family, field, clean in (("audit", "issue", "none"), ("lookahead", "lookahead", False)):
            assert any(gold[row.id].answers[field] == clean for row in rows if row.family == family)
            assert any(gold[row.id].answers[field] != clean for row in rows if row.family == family)
    assert len(set.union(*groups_by_split.values())) == sum(map(len, groups_by_split.values()))


def test_verified_training_trajectories_are_evenly_mixed_and_stay_off_test():
    benchmark = Benchmark()
    for split in ("train", "validation"):
        demos = benchmark.demonstrations(split)
        rows = {row.id: row for row in benchmark.tasks(split)}
        gold = benchmark.references(split)
        assert Counter(rows[task_id].family for task_id in demos) == dict.fromkeys(
            GENERATORS, PER_FAMILY[split] // 2
        )
        for task_id, demo in demos.items():
            assert all(call.observation.ok for call in demo.invocations)
            submission = demo.invocations[-1].call
            assert submission.name == "submit_answer"
            answer = Answer.model_validate_json(submission.arguments)
            assert grade_answer(rows[task_id], gold[task_id], answer).success
    with pytest.raises(ValueError, match="no training demonstrations"):
        benchmark.demonstrations("test")


def test_seeded_regeneration_and_digest_check(tmp_path):
    generate_dataset(tmp_path)
    local = Benchmark(tmp_path)
    assert local.fingerprint == Benchmark().fingerprint
    with (tmp_path / "test.jsonl").open("ab") as output:
        output.write(b"\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        local.tasks("test")


def test_overlapping_json_writes_publish_complete_records(tmp_path, monkeypatch):
    path = tmp_path / "trial.json"
    ready = Barrier(2, timeout=5)
    replace = Path.replace

    def replace_together(source, target):
        assert target == path
        ready.wait()
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", replace_together)
    records = [{"trial": 1, "answer": "café"}, {"trial": 2, "answer": "東京"}]
    with ThreadPoolExecutor(max_workers=2) as workers:
        writes = [workers.submit(write_json, path, record) for record in records]
        for write in writes:
            write.result()
    assert json.loads(path.read_text(encoding="utf-8")) in records
    assert list(tmp_path.iterdir()) == [path]


def test_failed_json_replace_preserves_existing_record(tmp_path, monkeypatch):
    path = tmp_path / "trial.json"
    write_json(path, {"trial": 1})

    def fail_replace(source, target):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="filesystem failure"):
        write_json(path, {"trial": 2})
    assert json.loads(path.read_text()) == {"trial": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_public_jsonl_loads_in_hugging_face_datasets(tmp_path):
    datasets = pytest.importorskip("datasets")
    benchmark = Benchmark()
    loaded = datasets.load_dataset(
        "json",
        data_files={split: str(benchmark.root / f"{split}.jsonl") for split in SPLITS},
        cache_dir=tmp_path,
    )
    assert {split: len(loaded[split]) for split in SPLITS} == {
        "train": 800,
        "validation": 80,
        "test": 160,
    }
    assert "answers" not in loaded["train"].column_names
