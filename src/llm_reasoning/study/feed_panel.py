"""Construct and verify paired development and holdout cases for quote-feed recovery."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from ..generate import json_line
from ..grading import grade_answer
from ..schema import Answer, Contract, Reference
from .benchmark import Procedure, StudyRow, _stable
from .calculators import QuoteFeed, ReadArgs
from .problems import path, quote_feed_problem

DEVELOPMENT_PANEL = Path("configs/feed-recovery/development.json")
HOLDOUT_PANEL = Path("configs/feed-recovery/holdout.json")
PanelSplit = Literal["validation", "test"]


class FeedCase(Contract):
    pair_id: int
    row: StudyRow
    reference: Reference
    procedure: Procedure


def generate_cases(
    seed: int, pairs: int, first_task_number: int, *, split: PanelSplit = "validation"
) -> list[FeedCase]:
    cases = []
    for pair_id in range(pairs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, pair_id]))
        original = ReadArgs(series=f"book-{rng.integers(100000, 999999)}", unit="usd")
        renamed = f"daily-{rng.integers(100000, 999999)}"
        prices = path(rng, 0.025, length=5)
        weekly, layout = bool(pair_id % 2), pair_id % 3
        variants = (
            ("rename_only", renamed, "usd"),
            ("unit_only", original.series, "cents"),
            ("rename_and_unit", renamed, "cents"),
        )
        for variant, series, unit in variants:
            feed = QuoteFeed(
                original=original, replacement=ReadArgs(series=series, unit=unit), closes_usd=prices
            )
            problem = quote_feed_problem(feed, weekly=weekly, layout=layout)
            task_id = f"{split}-revision-{first_task_number + len(cases):03d}"
            row = StudyRow(
                id=task_id,
                family="revision",
                group=variant,
                distribution="id" if variant == "rename_only" else "ood",
                layout=layout,
                input_sha256=hashlib.sha256(
                    json_line(["revision", problem.facts]).encode()
                ).hexdigest(),
                prompt=problem.prompt
                + "\n\nReturn JSON. Keep at least three decimal places for rounded numbers.",
                fields=problem.fields,
            )
            reference = Reference(id=task_id, answers=_stable(problem.expected))
            grade = grade_answer(row, reference, Answer(answers=problem.solved))
            if not grade.success:
                raise ValueError(f"Calculator solver disagrees for {task_id}: {grade.fields}")
            procedure = Procedure(id=task_id, events=tuple(problem.workflow.events), feed=feed)
            cases.append(
                FeedCase(pair_id=pair_id, row=row, reference=reference, procedure=procedure)
            )
    return cases


def panel_digest(cases: Sequence[FeedCase]) -> str:
    # The task input hash includes the feed metadata, prices, and annualization.
    records = [
        [case.pair_id, case.row.model_dump(mode="json"), case.reference.model_dump(mode="json")]
        for case in cases
    ]
    return hashlib.sha256(json_line(records).encode()).hexdigest()


def _load_panel(manifest: Path, split: PanelSplit) -> list[FeedCase]:
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if spec.get("split", "validation") != split:
        raise ValueError(f"{manifest}: expected split {split}.")
    cases = generate_cases(spec["seed"], spec["pairs"], spec["first_task_number"], split=split)
    if not cases or panel_digest(cases) != spec["cases_sha256"]:
        name = "development" if split == "validation" else "holdout"
        raise ValueError(f"{manifest}: {name} panel digest does not match.")
    return cases


def load_development_panel(manifest: Path = DEVELOPMENT_PANEL) -> list[FeedCase]:
    return _load_panel(manifest, "validation")


def load_holdout_panel(manifest: Path = HOLDOUT_PANEL) -> list[FeedCase]:
    return _load_panel(manifest, "test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--holdout", action="store_true", help="Verify the frozen test panel.")
    args = parser.parse_args()
    cases = (
        load_holdout_panel(args.manifest or HOLDOUT_PANEL)
        if args.holdout
        else load_development_panel(args.manifest or DEVELOPMENT_PANEL)
    )
    print(
        json.dumps(
            {
                "cases": len(cases),
                "pairs": len({case.pair_id for case in cases}),
                "counts": Counter(case.row.group for case in cases),
                "cases_sha256": panel_digest(cases),
            },
            indent=2,
        )
    )
