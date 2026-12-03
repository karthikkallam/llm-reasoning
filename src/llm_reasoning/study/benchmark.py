"""Generate and verify the frozen compositional benchmark."""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np

from ..dataset import digest_file, write_json
from ..generate import json_line
from ..grading import grade_answer
from ..schema import Answer, Contract, Reference, Split, TaskRow
from ..tools import Invocation
from . import problems
from .calculators import QuoteFeed, StudyEpisode

ROOT = Path("data/v2")
SEED = 20261203
PER_FAMILY: dict[Split, int] = {"train": 500, "validation": 50, "test": 100}
FAMILIES = {
    "volatility": (problems.volatility, "daily_annual_risk", "weekly_monthly_risk"),
    "options": (problems.options, "call_buy_or_pass", "dividend_put_two_sided"),
    "sharpe": (problems.sharpe, "daily_one_way_cost", "weekly_round_trip_cost"),
    "lookahead": (problems.lookahead, "one_period_release", "delayed_release"),
    "exposure": (problems.exposure, "contract_limit", "notional_limit"),
    "hypothesis": (problems.hypothesis, "bonferroni", "mixed_units_holm"),
    "audit": (problems.audit, "divisor_or_clipping", "units_or_clipping"),
    "revision": (problems.revision, "renamed_series", "changed_quote_unit"),
}
Distribution = Literal["id", "ood"]


class StudyRow(TaskRow):
    distribution: Distribution
    layout: Literal[0, 1, 2]


class Procedure(Contract):
    id: str
    events: tuple[Invocation, ...]
    feed: QuoteFeed | None = None

    def episode(self, task) -> StudyEpisode:
        return StudyEpisode(task, self.feed)


class StudyManifest(Contract):
    version: Literal[2]
    seed: int
    counts: dict[Split, dict[Distribution, int]]
    files: dict[str, str]


class StudyBenchmark:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        raw = (root / "manifest.json").read_bytes()
        self.manifest = StudyManifest.model_validate_json(raw)
        self.fingerprint = hashlib.sha256(raw).hexdigest()

    def _records(self, relative: str, model: type[Contract]) -> list:
        path = self.root / relative
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.manifest.files.get(relative):
            raise ValueError(f"Checksum mismatch for {path}.")
        return [model.model_validate_json(line) for line in raw.splitlines()]

    def tasks(self, split: Split) -> list[StudyRow]:
        rows = self._records(f"{split}.jsonl", StudyRow)
        counts = Counter(row.distribution for row in rows)
        if counts != Counter(self.manifest.counts[split]):
            raise ValueError(f"Counts do not match the manifest for {split}.")
        self._unique(split, rows)
        for row in rows:
            _, native, shifted = FAMILIES[row.family]
            group = shifted if row.distribution == "ood" else native
            if row.group != group or not row.id.startswith(f"{split}-{row.family}-"):
                raise ValueError(f"Unexpected group or family for {row.id}.")
            if split != "test" and row.distribution != "id":
                raise ValueError(f"OOD rows must be held out: {row.id}.")
        return rows

    def references(self, split: Split) -> dict[str, Reference]:
        answers = self._records(f"references/{split}.jsonl", Reference)
        return self._unique(split, answers)

    def procedures(self, split: Split) -> dict[str, Procedure]:
        plans = self._records(f"procedures/{split}.jsonl", Procedure)
        return self._unique(split, plans)

    def _unique(self, split: Split, records: list) -> dict:
        by_id = {record.id: record for record in records}
        expected = sum(self.manifest.counts[split].values())
        if (
            expected != len(by_id)
            or expected != len(records)
            or any(not task_id.startswith(f"{split}-") for task_id in by_id)
        ):
            raise ValueError(f"Wrong count, duplicate ID or split mismatch in {split}.")
        return by_id


def sampled_problems(split: Split, seed: int):
    split_index = tuple(PER_FAMILY).index(split)
    for family_index, (family, (make, normal, shifted)) in enumerate(FAMILIES.items()):
        for index in range(PER_FAMILY[split]):
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, split_index, family_index, index])
            )
            ood = split == "test" and index >= PER_FAMILY[split] // 2
            layout = int(rng.integers(3))
            case = make(rng, ood, layout)
            row = StudyRow(
                id=f"{split}-{family}-{index:03d}",
                family=family,
                group=shifted if ood else normal,
                distribution="ood" if ood else "id",
                layout=layout,
                input_sha256=hashlib.sha256(json_line([family, case.facts]).encode()).hexdigest(),
                prompt=case.prompt
                + "\n\nReturn JSON. Keep at least three decimal places for rounded numbers.",
                fields=case.fields,
            )
            yield row, case


def _stable(values: dict) -> dict:
    return {
        key: round(value, 10) if type(value) is float else value for key, value in values.items()
    }


def generate(root: Path, seed: int = SEED) -> StudyBenchmark:
    if (root / "manifest.json").exists():
        raise ValueError(
            f"{root} already contains a frozen benchmark. Generate into a fresh directory."
        )
    files = {}
    counts = {}
    for split in PER_FAMILY:
        tasks, references, procedures = [], [], []
        for row, case in sampled_problems(split, seed):
            gold = Reference(id=row.id, answers=_stable(case.expected))
            grade = grade_answer(row, gold, Answer(answers=case.solved))
            if not grade.success:
                raise ValueError(f"Calculator solver disagrees for {row.id}: {grade.fields}")
            plan = Procedure(id=row.id, events=tuple(case.workflow.events), feed=case.workflow.feed)
            tasks.append(row)
            references.append(gold)
            procedures.append(plan)

        counts[split] = dict(Counter(row.distribution for row in tasks))
        payloads = {
            f"{split}.jsonl": tasks,
            f"references/{split}.jsonl": references,
            f"procedures/{split}.jsonl": procedures,
        }
        for relative, payload in payloads.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "".join(json_line(record.model_dump(mode="json")) + "\n" for record in payload)
            )
            files[relative] = digest_file(path)
    manifest = StudyManifest(version=2, seed=seed, counts=counts, files=files)
    write_json(root / "manifest.json", manifest.model_dump())
    return StudyBenchmark(root)


def _same_observation(left, right) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same_observation(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _same_observation(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) is float and type(right) is float:
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)
    return type(left) is type(right) and left == right


def verify(benchmark: StudyBenchmark) -> dict:
    seen_inputs = set()
    seen_prompts = set()
    split_counts = {}
    for split in PER_FAMILY:
        rows = {row.id: row for row in benchmark.tasks(split)}
        references = benchmark.references(split)
        plans = benchmark.procedures(split)
        if rows.keys() != references.keys() or rows.keys() != plans.keys():
            raise ValueError(f"Incomplete references or procedures in {split}.")
        counts = Counter()
        for row, case in sampled_problems(split, benchmark.manifest.seed):
            if rows[row.id] != row:
                raise ValueError(f"Regenerated task differs from {row.id}.")
            if row.input_sha256 in seen_inputs or row.prompt in seen_prompts:
                raise ValueError(f"Duplicate inputs or prompt at {row.id}.")
            seen_inputs.add(row.input_sha256)
            seen_prompts.add(row.prompt)
            gold = references[row.id]
            if not grade_answer(row, gold, Answer(answers=case.expected)).success:
                raise ValueError(f"Reference implementation disagrees for {row.id}.")
            if not grade_answer(row, gold, Answer(answers=case.solved)).success:
                raise ValueError(f"Deterministic calculator solver disagrees for {row.id}.")
            plan = plans[row.id]
            episode = plan.episode(row.public())
            for event in plan.events:
                if not _same_observation(
                    episode.invoke(event.call).model_dump(), event.observation.model_dump()
                ):
                    raise ValueError(f"Workflow replay disagrees for {row.id} / {event.call.id}.")
            counts[row.distribution] += 1
        split_counts[split] = dict(counts)
    return {
        "dataset_sha256": benchmark.fingerprint,
        "tasks": len(seen_inputs),
        "exact_solutions": len(seen_inputs),
        "counts": split_counts,
        "method": "Deterministic calculators with structured arguments and reference routing.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    benchmark = generate(args.root) if args.action == "generate" else StudyBenchmark(args.root)
    report = verify(benchmark)
    if args.report:
        write_json(args.report, report)
    print(report)


if __name__ == "__main__":
    main()
