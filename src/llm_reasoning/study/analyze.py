"""Independently regrade study traces and summarize matched comparisons."""

import argparse
import gzip
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..agent import qwen_generation
from ..dataset import Benchmark, write_json
from ..schema import Split
from .benchmark import StudyBenchmark
from .models import answer_text
from .trace import answer_from_trace, independently_grade


def load_run(path: Path) -> tuple[dict, list[dict]]:
    settings = json.loads((path / "settings.json").read_text())
    traces = path / "traces.jsonl"
    if traces.exists():
        payload = traces.read_text()
    else:
        with gzip.open(traces.with_suffix(".jsonl.gz"), "rt") as handle:
            payload = handle.read()
    records = [json.loads(line) for line in payload.splitlines()]
    ids = [record["id"] for record in records]
    if ids != settings["task_ids"] or len(set(ids)) != len(ids):
        raise ValueError(f"Missing, misordered or repeated task at {path}.")
    return settings, records


def regrade(settings: dict, trials: Sequence[dict]) -> int:
    benchmark = Benchmark() if settings["suite"] == "v1" else StudyBenchmark()
    if benchmark.fingerprint != settings["dataset_sha256"]:
        raise ValueError("Trace metadata does not match the frozen corpus.")
    split: Split = settings["split"]
    tasks = {row.id: row for row in benchmark.tasks(split)}
    references = benchmark.references(split)
    count = 0
    for trial in trials:
        if "infrastructure_error" in trial:
            continue
        task = tasks[trial["id"]]
        raw_generations = trial["generations"]
        turns = trial["attempt"]["turns"]
        for raw, turn in zip(raw_generations, turns, strict=True):
            content = answer_text(raw["text"], settings["condition"]["thinking"])
            parsed = qwen_generation(content, turn["tokens"])
            if parsed.content != turn["content"] or [
                (call.name, call.arguments) for call in parsed.calls
            ] != [(call["name"], call["arguments"]) for call in turn["calls"]]:
                raise ValueError(f"Parsed turn disagrees with the raw generation for {task.id}.")
        answer = answer_from_trace(trial["attempt"])
        grade = independently_grade(task, references[task.id], answer)
        if grade != trial["grade"]:
            raise ValueError(f"Saved grade disagrees with trace for {task.id}.")
        if (answer.model_dump() if answer else None) != trial["attempt"]["answer"]:
            raise ValueError(f"Saved answer disagrees with trace for {task.id}.")
        count += 1
    return count


def metrics(trials: Sequence[dict]) -> dict:
    finished = [trial for trial in trials if "grade" in trial]
    totals: Counter = Counter()
    correct_inputs = []
    feed = Counter()
    for trial in finished:
        semantic = trial["semantic"]
        if semantic is not None:
            totals.update(semantic)
            if (
                semantic["expected_steps"]
                and semantic["correct_steps"] == semantic["expected_steps"]
            ):
                correct_inputs.append(trial)
        if trial.get("feed_recovery") is not None:
            feed.update(trial["feed_recovery"])
            feed["eligible"] += 1

    return {
        "tasks": len(trials),
        "completed": len(finished),
        "solved": sum(trial["grade"]["success"] for trial in finished),
        "strict_format": sum(trial["strict_format"] for trial in finished),
        "relaxed_solved": sum(trial["relaxed_success"] for trial in finished),
        "correct_fields": sum(
            status == "correct"
            for trial in finished
            for status in trial["grade"]["fields"].values()
        ),
        "fields": sum(len(trial["grade"]["fields"]) for trial in finished),
        "stops": dict(Counter(trial["attempt"]["stop"] for trial in finished)),
        "median_seconds": statistics.median(trial["elapsed_ms"] for trial in finished) / 1000
        if finished
        else None,
        "p95_seconds": float(np.percentile([trial["elapsed_ms"] for trial in finished], 95)) / 1000
        if finished
        else None,
        "total_seconds": sum(trial["elapsed_ms"] for trial in finished) / 1000,
        "generated_tokens": sum(trial["attempt"]["generated_tokens"] for trial in finished),
        "prompt_tokens": sum(
            item["prompt_tokens"] for trial in finished for item in trial["generations"]
        ),
        "semantic_counts": dict(totals),
        "tasks_with_expected_steps_correct": len(correct_inputs),
        "solutions_given_expected_steps_correct": sum(
            trial["grade"]["success"] for trial in correct_inputs
        ),
        "feed_recovery": dict(feed),
    }


def _success(trial: dict) -> int:
    return int(trial.get("grade", {}).get("success", False))


def paired_delta(after: Sequence[dict], before: Sequence[dict], draws: int = 10000) -> dict:
    before_by_id = {trial["id"]: trial for trial in before}
    if before_by_id.keys() != {trial["id"] for trial in after} or not after:
        raise ValueError("A paired comparison requires identical task IDs.")
    strata = defaultdict(list)
    for trial in after:
        previous = before_by_id[trial["id"]]
        if (trial["family"], trial["distribution"]) != (
            previous["family"],
            previous["distribution"],
        ):
            raise ValueError("Mismatched strata for a paired task.")
        strata[trial["family"], trial["distribution"]].append(_success(trial) - _success(previous))

    rng = np.random.default_rng(9751)
    differences = np.zeros(draws)
    for _group, values in sorted(strata.items()):
        array = np.asarray(values)
        differences += rng.choice(array, size=(draws, len(values)), replace=True).sum(axis=1)
    n = len(after)
    lower, upper = np.percentile(differences / n * 100, [2.5, 97.5])
    counts = Counter(value for values in strata.values() for value in values)
    return {
        "tasks": n,
        "gained": counts[1],
        "lost": counts[-1],
        "difference_pp": 100 * (counts[1] - counts[-1]) / n,
        "ci95_pp": [float(lower), float(upper)],
        "bootstrap_draws": draws,
    }


def run_summary(path: Path) -> tuple[dict, list[dict]]:
    settings, trials = load_run(path)
    regraded = regrade(settings, trials)
    distribution = defaultdict(list)
    family = defaultdict(list)
    for row in trials:
        distribution[row["distribution"]].append(row)
        family[row["family"]].append(row)
    return {
        "settings": settings,
        "regraded": regraded,
        "overall": metrics(trials),
        "by_distribution": {key: metrics(rows) for key, rows in distribution.items()},
        "by_family": {key: metrics(rows) for key, rows in family.items()},
    }, trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs=2, action="append", metavar=("LABEL", "DIRECTORY"), required=True
    )
    parser.add_argument("--compare", nargs=2, action="append", metavar=("AFTER", "BEFORE"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries, rows = {}, {}
    for name, directory in args.run:
        if name in summaries:
            parser.error(f"Duplicate run label {name}")
        summaries[name], rows[name] = run_summary(Path(directory))
    deltas = {}
    for after, before in args.compare or []:
        if (
            summaries[after]["settings"]["dataset_sha256"]
            != summaries[before]["settings"]["dataset_sha256"]
        ):
            raise ValueError("A paired comparison requires identical benchmark hashes.")
        deltas[f"{after} vs {before}"] = paired_delta(rows[after], rows[before])
    write_json(args.output, {"runs": summaries, "comparisons": deltas})


if __name__ == "__main__":
    main()
