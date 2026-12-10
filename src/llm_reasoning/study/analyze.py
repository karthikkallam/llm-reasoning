"""Independently regrade study traces and summarize matched comparisons."""

import argparse
import gzip
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from ..agent import qwen_generation
from ..dataset import Benchmark, write_json
from ..grading import submission_matches_task
from ..schema import Split
from ..tools import SUBMIT, Invocation
from .audit_v1 import v1_plans
from .benchmark import HOLDOUT_ROOT, ROOT, StudyBenchmark, _same_observation
from .evaluate import feed_recovery, plan_from_events
from .models import answer_text
from .trace import answer_from_trace, call_metrics, independently_grade, relaxed_answer
from .workflow import workflow_metrics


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
    suite = settings["suite"]
    benchmark = (
        Benchmark() if suite == "v1" else StudyBenchmark(HOLDOUT_ROOT if suite == "v3" else ROOT)
    )
    if benchmark.fingerprint != settings["dataset_sha256"]:
        raise ValueError("Trace metadata does not match the frozen corpus.")
    split: Split = settings["split"]
    tasks = {row.id: row for row in benchmark.tasks(split)}
    references = benchmark.references(split)
    procedures = benchmark.procedures(split) if isinstance(benchmark, StudyBenchmark) else {}
    tools = settings["condition"]["tools"]
    legacy_plans = v1_plans(benchmark, split) if tools and isinstance(benchmark, Benchmark) else {}
    count = 0
    for trial in trials:
        task = tasks[trial["id"]]
        metadata = (task.family, task.group, getattr(task, "distribution", "v1"))
        if metadata != (trial["family"], trial["group"], trial["distribution"]):
            raise ValueError(f"Saved trial stratum disagrees with the benchmark for {task.id}.")
        if "infrastructure_error" in trial:
            continue
        raw_generations = trial["generations"]
        attempt = trial["attempt"]
        turns = attempt["turns"]
        generated = 0
        for raw, turn in zip(raw_generations, turns, strict=True):
            prompt_tokens, tokens = raw["prompt_tokens"], turn["tokens"]
            if type(prompt_tokens) is not int or prompt_tokens < 1:
                raise ValueError(f"Invalid prompt token count for {task.id}.")
            if type(tokens) is not int or tokens < 0:
                raise ValueError(f"Invalid completion token count for {task.id}.")
            generated += tokens
            content = answer_text(raw["text"], settings["condition"]["thinking"])
            parsed = qwen_generation(content, tokens)
            if parsed.content != turn["content"] or [
                (call.name, call.arguments) for call in parsed.calls
            ] != [(call["name"], call["arguments"]) for call in turn["calls"]]:
                raise ValueError(f"Parsed turn disagrees with the raw generation for {task.id}.")
        if type(attempt["generated_tokens"]) is not int or attempt["generated_tokens"] != generated:
            raise ValueError(f"Saved token total disagrees with the model turns for {task.id}.")
        if generated > settings["token_budget"]:
            raise ValueError(f"Generated tokens exceed the configured budget for {task.id}.")
        answer = answer_from_trace(attempt)
        grade = independently_grade(task, references[task.id], answer)
        if grade != trial["grade"]:
            raise ValueError(f"Saved grade disagrees with trace for {task.id}.")
        if (answer.model_dump() if answer else None) != attempt["answer"]:
            raise ValueError(f"Saved answer disagrees with trace for {task.id}.")
        if (answer is not None and submission_matches_task(task, answer)) != trial["strict_format"]:
            raise ValueError(f"Saved format verdict disagrees with trace for {task.id}.")
        if suite == "v3":
            relaxed = False
            if answer is None and turns and not turns[-1]["calls"]:
                recovered = relaxed_answer(task, turns[-1]["content"])
                relaxed = independently_grade(task, references[task.id], recovered)["success"]
            if (grade["success"] or relaxed) != trial["relaxed_success"]:
                raise ValueError(f"Saved relaxed verdict disagrees with trace for {task.id}.")
        events = [Invocation.model_validate(item) for item in attempt["invocations"]]
        procedure = procedures.get(task.id)
        semantic = None
        if tools:
            expected = plan_from_events(procedure.events) if procedure else legacy_plans[task.id]
            semantic = call_metrics(expected, events)
        if semantic != trial["semantic"]:
            raise ValueError(f"Saved tool metrics disagree with trace for {task.id}.")
        recovery = feed_recovery(events) if procedure and procedure.feed is not None else None
        if recovery != trial.get("feed_recovery"):
            raise ValueError(f"Saved feed recovery disagrees with trace for {task.id}.")
        if suite == "v3" and tools:
            episode = procedure.episode(task.public())
            calls = {
                call["id"]: (turn, call)
                for turn, item in enumerate(turns)
                for call in item["calls"]
            }
            if len(calls) != sum(len(turn["calls"]) for turn in turns):
                raise ValueError(f"Trace contains duplicate call IDs for {task.id}.")
            if [event.call.id for event in events] != list(calls)[: len(events)]:
                raise ValueError(
                    f"Invocation order differs from the model's call order for {task.id}."
                )
            if len(events) != len(calls) and attempt["stop"] not in {
                "submitted",
                "tool_limit",
            }:
                raise ValueError(f"Trace omitted an invocation for {task.id}.")
            for event in events:
                if event.call.model_dump() != calls[event.call.id][1]:
                    raise ValueError(f"Invocation differs from the model's call for {task.id}.")
                if not _same_observation(
                    episode.invoke(event.call).model_dump(), event.observation.model_dump()
                ):
                    raise ValueError(f"Replayed observation disagrees for {task.id}.")
            workflow = workflow_metrics(
                task.family,
                task,
                references[task.id],
                procedure,
                events,
                answer,
                call_turns={key: turn for key, (turn, _) in calls.items()},
            )
            if workflow != trial.get("workflow"):
                raise ValueError(f"Saved workflow metrics disagree with trace for {task.id}.")
        count += 1
    return count


def metrics(trials: Sequence[dict]) -> dict:
    finished = [trial for trial in trials if "grade" in trial]
    totals: Counter = Counter()
    correct_inputs = []
    feed = Counter()
    workflow = Counter()
    for trial in finished:
        semantic = trial["semantic"]
        if semantic is not None:
            totals.update(semantic)
            totals["schema_valid_calls"] += sum(
                event["call"]["name"] != SUBMIT
                and (
                    event["observation"]["ok"]
                    or event["observation"].get("error")
                    in {
                        "series_moved",
                        "unit_required",
                        "unknown_request",
                        "undefined_result",
                    }
                )
                for event in trial["attempt"]["invocations"]
            )
            if (
                semantic["expected_steps"]
                and semantic["correct_steps"] == semantic["expected_steps"]
            ):
                correct_inputs.append(trial)
        if trial.get("feed_recovery") is not None:
            feed.update(trial["feed_recovery"])
            feed["eligible"] += 1
        if trial.get("workflow") is not None:
            workflow.update(trial["workflow"])

    summary = {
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
    if workflow:
        summary["workflow_counts"] = dict(workflow)
    return summary


def paired_delta(after: Sequence[dict], before: Sequence[dict], draws: int = 10000) -> dict:
    after_ids = {trial["id"] for trial in after}
    before_by_id = {trial["id"]: trial for trial in before}
    if len(after_ids) != len(after) or len(before_by_id) != len(before):
        raise ValueError("A paired comparison cannot include repeated task IDs.")
    if before_by_id.keys() != after_ids or not after:
        raise ValueError("A paired comparison requires identical, nonempty sets of task IDs.")
    strata = defaultdict(list)
    for trial in after:
        previous = before_by_id[trial["id"]]
        if any(
            row.get("grade") is None or "infrastructure_error" in row for row in (trial, previous)
        ):
            raise ValueError(
                f"Both runs need a completed grade for {trial['id']}. Resume the incomplete run."
            )
        if (trial["family"], trial["distribution"]) != (
            previous["family"],
            previous["distribution"],
        ):
            raise ValueError("Mismatched strata for a paired task.")
        difference = int(trial["grade"]["success"]) - int(previous["grade"]["success"])
        strata[trial["family"], trial["distribution"]].append(difference)

    rng = np.random.default_rng(9751)
    differences = np.zeros(draws)
    for _group, values in sorted(strata.items()):
        array = np.asarray(values)
        differences += rng.choice(array, size=(draws, len(values)), replace=True).sum(axis=1)
    n = len(after)
    lower, upper = np.percentile(differences / n * 100, [2.5, 97.5])
    counts = Counter(value for values in strata.values() for value in values)
    discordant = counts[1] + counts[-1]
    return {
        "tasks": n,
        "gained": counts[1],
        "lost": counts[-1],
        "difference_pp": 100 * (counts[1] - counts[-1]) / n,
        "ci95_pp": [float(lower), float(upper)],
        "bootstrap_draws": draws,
        "exact_p_value": binomtest(counts[1], discordant).pvalue if discordant else 1.0,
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


def build_summary(run_paths: dict[str, str], comparisons: Sequence[dict]) -> dict:
    summaries, rows = {}, {}
    for name, directory in run_paths.items():
        summaries[name], rows[name] = run_summary(Path(directory))
    deltas = {}
    for comparison in comparisons:
        after, before = comparison["after"], comparison["before"]
        signature = summaries[after]["settings"]["dataset_sha256"]
        if signature != summaries[before]["settings"]["dataset_sha256"]:
            raise ValueError("A paired comparison requires identical benchmark hashes.")
        later, earlier = rows[after], rows[before]
        label = comparison.get("label", f"{after} vs {before}")
        if panel_path := comparison.get("panel"):
            panel = json.loads(Path(panel_path).read_text())
            if signature != panel["dataset_sha256"]:
                raise ValueError(f"{panel_path} belongs to a different benchmark.")
            ids = set(panel["task_ids"])
            later = [row for row in later if row["id"] in ids]
            earlier = [row for row in earlier if row["id"] in ids]
            if len(later) != len(ids) or len(earlier) != len(ids):
                raise ValueError("Both runs must cover every task in a restricted comparison.")
        if label in deltas:
            raise ValueError(f"Duplicate comparison label {label}")
        delta = paired_delta(later, earlier)
        regimes = sorted({row["distribution"] for row in later})
        if len(regimes) > 1:
            delta["by_distribution"] = {
                regime: paired_delta(
                    [row for row in later if row["distribution"] == regime],
                    [row for row in earlier if row["distribution"] == regime],
                )
                for regime in regimes
            }
        deltas[label] = delta
    return {"runs": summaries, "comparisons": deltas}


def verify_summary(saved: dict, computed: dict, prefix: str = "") -> None:
    """Check regenerated evidence, allowing roundoff in SciPy's binomial tails."""
    if saved.keys() != computed.keys():
        raise ValueError(f"Summary keys changed at {prefix or 'root'}.")
    for key, expected in saved.items():
        path = f"{prefix}.{key}" if prefix else key
        actual = computed[key]
        if isinstance(expected, dict) and isinstance(actual, dict):
            verify_summary(expected, actual, path)
        elif key == "exact_p_value" and math.isclose(expected, actual, rel_tol=1e-12):
            continue
        elif expected != actual:
            raise ValueError(f"Summary changed at {path}: expected {expected!r}, got {actual!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIRECTORY"))
    source.add_argument("--manifest", type=Path, help="Versioned run paths and paired comparisons")
    parser.add_argument("--compare", nargs=2, action="append", metavar=("AFTER", "BEFORE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--check", type=Path, help="Verify the calculations against a saved summary"
    )
    args = parser.parse_args()
    if args.manifest:
        if args.compare:
            parser.error("Declare paired comparisons inside the manifest.")
        settings = json.loads(args.manifest.read_text())
        paths = settings["runs"]
        comparisons = settings["comparisons"]
    else:
        paths = dict(args.run)
        if len(paths) != len(args.run):
            parser.error("Run labels must be distinct.")
        comparisons = [{"after": after, "before": before} for after, before in (args.compare or [])]
    summary = build_summary(paths, comparisons)
    if args.check:
        verify_summary(json.loads(args.check.read_text()), summary)
    write_json(args.output, summary)


if __name__ == "__main__":
    main()
