import json
from collections import Counter, defaultdict

import pytest

from llm_reasoning.dataset import SPLITS, Benchmark
from llm_reasoning.study.benchmark import HOLDOUT_ROOT, StudyBenchmark
from llm_reasoning.study.feed_panel import DEVELOPMENT_PANEL, load_development_panel


def test_feed_panel_pairs_hold_prices_and_prompts_fixed():
    pairs = defaultdict(dict)
    for case in load_development_panel():
        pairs[case.pair_id][case.row.group] = case
    assert len(pairs) == 16
    frequency = Counter()
    for group in pairs.values():
        rename = group["rename_only"]
        unit = group["unit_only"]
        both = group["rename_and_unit"]
        assert set(group) == {"rename_only", "unit_only", "rename_and_unit"}
        assert len({case.row.prompt for case in group.values()}) == 1
        assert len({case.procedure.feed.closes_usd for case in group.values()}) == 1
        assert len({case.procedure.feed.original for case in group.values()}) == 1
        assert rename.procedure.feed.replacement.series == both.procedure.feed.replacement.series
        assert unit.procedure.feed.replacement.series == unit.procedure.feed.original.series
        assert rename.procedure.feed.replacement.series != unit.procedure.feed.replacement.series
        assert rename.procedure.feed.replacement.unit == "usd"
        assert (
            unit.procedure.feed.replacement.unit == both.procedure.feed.replacement.unit == "cents"
        )

        periods = set()
        for case in group.values():
            feedback, retry, calculator = case.procedure.events
            expected_error = "unit_required" if case is unit else "series_moved"
            assert (
                feedback.observation.error == case.reference.answers["feed_error"] == expected_error
            )
            assert feedback.observation.value == json.loads(retry.call.arguments)
            assert retry.observation.ok
            arguments = json.loads(calculator.call.arguments)
            assert arguments["prices"] == retry.observation.value["closes"]
            periods.add(arguments["periods_per_year"])
        assert len(periods) == 1
        frequency.update(periods)
        for key in ("last_close_usd", "volatility_pct"):
            assert len({case.reference.answers[key] for case in group.values()}) == 1

    assert frequency == {52: 8, 252: 8}


def test_feed_development_panel_is_disjoint_from_the_released_corpora():
    cases = load_development_panel()
    assert len(cases) == len({case.row.id for case in cases}) == 48
    ids = {case.row.id for case in cases}
    prompts = {case.row.prompt for case in cases}
    prices = {case.procedure.feed.closes_usd for case in cases}
    assert len(prices) == 16
    seed = json.loads(DEVELOPMENT_PANEL.read_text())["seed"]
    for source, splits in (
        (Benchmark(), SPLITS),
        (StudyBenchmark(), SPLITS),
        (StudyBenchmark(HOLDOUT_ROOT), ("test",)),
    ):
        assert seed != source.manifest.seed
        for split in splits:
            rows = source.tasks(split)
            assert ids.isdisjoint(row.id for row in rows)
            assert prompts.isdisjoint(row.prompt for row in rows)
            if isinstance(source, StudyBenchmark):
                assert prices.isdisjoint(
                    plan.feed.closes_usd
                    for plan in source.procedures(split).values()
                    if plan.feed is not None
                )


def test_feed_panel_verification_rejects_a_changed_digest(tmp_path):
    spec = json.loads(DEVELOPMENT_PANEL.read_text())
    manifest = tmp_path / "changed.json"
    manifest.write_text(json.dumps(spec | {"cases_sha256": "0" * 64}))

    with pytest.raises(ValueError, match="development panel digest does not match"):
        load_development_panel(manifest)
