"""Audit the published V1 traces against the frozen dataset and training log."""

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..dataset import Benchmark, write_json
from ..evaluation import CONDITIONS
from ..generate import GENERATORS, PER_FAMILY, json_line
from ..schema import Split
from ..tools import Invocation
from .trace import (
    ExpectedCall,
    answer_from_trace,
    call_metrics,
    independently_grade,
    relaxed_answer,
)


def v1_plans(benchmark: Benchmark, split: Split) -> dict[str, list[ExpectedCall]]:
    rows = {row.id: row for row in benchmark.tasks(split)}
    variant = tuple(PER_FAMILY).index(split)
    plans = {}
    for family_index, (family, generate) in enumerate(GENERATORS.items()):
        rng = np.random.default_rng(
            np.random.SeedSequence([benchmark.manifest.seed, variant, family_index])
        )
        for index in range(PER_FAMILY[split]):
            row = rows[f"{split}-{family}-{index:03d}"]
            problem = generate(rng, variant, index)
            fingerprint = hashlib.sha256(
                json_line({"family": family, "inputs": problem.facts}).encode()
            ).hexdigest()
            if row.input_sha256 != fingerprint:
                raise ValueError(f"Regenerated inputs disagree for {row.id}")
            plans[row.id] = [ExpectedCall(step.name, step.arguments) for step in problem.steps]
    return plans


def _grpo_log(path: Path) -> dict:
    result = json.loads(path.read_text())
    steps = [row for row in result["history"] if "frac_reward_zero_std" in row]
    tied = [row for row in steps if row["frac_reward_zero_std"] == 1]
    varying = [row for row in steps if row["frac_reward_zero_std"] == 0]
    if len(steps) != len(tied) + len(varying):
        raise ValueError("V1 stores one rollout group per step.")
    return {
        "steps": len(steps),
        "tied_steps": len(tied),
        "zero_gradient_steps": sum(row["grad_norm"] == 0 for row in steps),
        "tied_reward_values": dict(Counter(str(round(row["reward"], 4)) for row in tied)),
        "mean_completion_length_tied": statistics.mean(
            row["completions/mean_length"] for row in tied
        ),
        "mean_completion_length_varying": statistics.mean(
            row["completions/mean_length"] for row in varying
        ),
        "mean_clipped_fraction_tied": statistics.mean(
            row["completions/clipped_ratio"] for row in tied
        ),
        "mean_clipped_fraction_varying": statistics.mean(
            row["completions/clipped_ratio"] for row in varying
        ),
        "runtime_seconds": result["history"][-1]["train_runtime"],
    }


def audit(
    benchmark: Benchmark,
    study: Path = Path("results/study"),
    training: Path = Path("results/training/grpo.json"),
) -> dict:
    rows = {row.id: row for row in benchmark.tasks("test")}
    references = benchmark.references("test")
    plans = v1_plans(benchmark, "test")
    conditions = {}
    for name, condition in CONDITIONS.items():
        totals: Counter = Counter()
        sharpe_periods: Counter = Counter()
        by_family: dict[str, Counter] = defaultdict(Counter)
        visited = set()
        for line in (study / name / "traces.jsonl").read_text().splitlines():
            trial = json.loads(line)
            row = rows[trial["id"]]
            if row.id in visited:
                raise ValueError(f"Duplicate trace for {name} / {row.id}")
            visited.add(row.id)
            attempt = trial["attempt"]
            events = [Invocation.model_validate(event) for event in attempt["invocations"]]
            answer = answer_from_trace(attempt)
            reference = references[row.id]
            grade = independently_grade(row, reference, answer)
            if grade != {"unexpected_fields": [], **trial["grade"]}:
                raise ValueError(f"Independent grade disagrees for {name} / {row.id}")
            if (None if answer is None else answer.model_dump()) != attempt.get("answer"):
                raise ValueError(f"Reconstructed answer disagrees for {name} / {row.id}")
            stats = {
                "tasks": 1,
                "solved": int(grade["success"]),
                "parseable": int(answer is not None),
                "fields_correct": sum(status == "correct" for status in grade["fields"].values()),
                "field_count": len(row.fields),
            }
            if answer is None and attempt["turns"]:
                recovered = relaxed_answer(row, attempt["turns"][-1]["content"])
                stats["relaxed_parseable"] = int(recovered is not None)
                stats["relaxed_solved"] = int(
                    independently_grade(row, reference, recovered)["success"]
                )
            if condition.tools:
                stats.update(call_metrics(plans[row.id], events))
                if row.family == "sharpe":
                    for event in events:
                        if event.call.name == "calculate_sharpe" and event.observation.ok:
                            args = json.loads(event.call.arguments)
                            sharpe_periods[str(args["periods_per_year"])] += 1
                if row.family == "revision":
                    stats["revision_argument_recovery"] = int(stats["correct_steps"] > 0)
                if stats["expected_steps"] and stats["correct_steps"] == stats["expected_steps"]:
                    stats["all_steps_correct"] = 1
                    stats["solved_given_all_steps_correct"] = int(grade["success"])
            totals.update(stats)
            by_family[row.family].update(stats)
        if visited != rows.keys():
            raise ValueError(f"Incomplete results for {name}.")
        conditions[name] = {
            "overall": dict(totals),
            "by_family": dict(by_family),
            "weekly_sharpe_reported_periods_per_year": dict(sharpe_periods),
        }
    return {
        "schema": 1,
        "dataset_sha256": benchmark.fingerprint,
        "regraded_trials": sum(result["overall"]["tasks"] for result in conditions.values()),
        "conditions": conditions,
        "grpo_log": _grpo_log(training),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(Benchmark()))


if __name__ == "__main__":
    main()
