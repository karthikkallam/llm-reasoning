"""Measure rollout diversity on training prompts before choosing a GRPO run."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..dataset import Benchmark, digest_file, write_json
from ..grading import Grade
from ..tools import Invocation
from .audit_v1 import v1_plans
from .benchmark import StudyBenchmark
from .calculators import STUDY_SCHEMAS
from .evaluate import CONDITIONS, StudyCase, plan_from_events, run_case
from .models import DEFAULT_SAMPLING, Sampling, StudyBackend
from .rewards import group_stats, invalid_calls, reward
from .train import training_rows

SETTINGS = {"default": DEFAULT_SAMPLING, "wide": Sampling(temperature=1.05, top_p=0.97, top_k=50)}


def cases_for(suite: str, per_family: int) -> tuple[list[StudyCase], str]:
    cases = []
    if suite == "v1":
        benchmark = Benchmark()
        plans = v1_plans(benchmark, "train")
        gold = benchmark.references("train")
        by_family = defaultdict(list)
        for row in benchmark.tasks("train"):
            by_family[row.family].append(row)
        for family in sorted(by_family):
            for row in by_family[family][5 : 5 + per_family]:
                cases.append(StudyCase(row, gold[row.id], plans[row.id]))
    else:
        benchmark = StudyBenchmark()
        plans = benchmark.procedures("train")
        gold = benchmark.references("train")
        for row in training_rows(benchmark, per_family):
            plan = plans[row.id]
            cases.append(
                StudyCase(
                    row,
                    gold[row.id],
                    plan_from_events(plan.events),
                    episode_factory=plan.episode,
                    schemas=STUDY_SCHEMAS,
                    feed_task=plan.feed is not None,
                )
            )
    return cases, benchmark.fingerprint


def summarize_groups(groups: list[dict], draws: int) -> dict:
    summary = {}
    for name in sorted({group["profile"] for group in groups}):
        cohorts = {
            count: [
                group for group in groups if group["profile"] == name and group["draws"] == count
            ]
            for count in sorted({4, draws})
        }
        summary[name] = {}
        for count, cohort in cohorts.items():
            scores = Counter()
            for group in cohort:
                for reward_name in ("grade_only", "semantic"):
                    stats = group[reward_name]
                    scores[f"{reward_name}_ties"] += stats["tied"]
                    scores[f"{reward_name}_perfect_ties"] += (
                        stats["tied"] and stats["mean_reward"] == 1
                    )
                    scores[f"{reward_name}_zero_ties"] += (
                        stats["tied"] and stats["mean_reward"] == 0
                    )
                stats = group["grade_only"]
                scores["unique_traces"] += stats["unique_traces"]
                scores["solved"] += stats["solved"]
                scores["tokens"] += stats["tokens"]
                scores["clipped"] += stats["clipped"]
            summary[name][count] = {
                "groups": len(cohort),
                "rollouts": len(cohort) * count,
                **scores,
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("v1", "v2"), required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=811)
    parser.add_argument("--draws", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()

    cases, fingerprint = cases_for(args.suite, args.per_family)
    settings = {
        "suite": args.suite,
        "dataset_sha256": fingerprint,
        "adapter_sha256": digest_file(args.adapter / "adapter_model.safetensors"),
        "seed": args.seed,
        "draws": args.draws,
        "completion_budget": args.tokens,
        "task_ids": [case.row.id for case in cases],
        "profiles": {name: asdict(settings) for name, settings in SETTINGS.items()},
    }
    destination = args.output / "settings.json"
    if destination.exists() and json.loads(destination.read_text()) != settings:
        raise ValueError("Existing probe settings differ.")
    write_json(destination, settings)
    backend = StudyBackend("0.6b", args.model_path, args.adapter, args.device)
    condition = CONDITIONS["plain_tools" if args.suite == "v1" else "tools"]

    groups = []
    for name, sampling in SETTINGS.items():
        for index, case in enumerate(cases, 1):
            raw = []
            for draw in range(args.draws):
                path = args.output / name / case.row.id / f"{draw}.json"
                if path.exists():
                    trial = json.loads(path.read_text())
                else:
                    trial = run_case(
                        case,
                        condition,
                        backend,
                        seed=args.seed + draw,
                        token_budget=args.tokens,
                        sampling=sampling,
                    )
                    grade = Grade.model_validate(trial["grade"])
                    events = [
                        Invocation.model_validate(event)
                        for event in trial["attempt"]["invocations"]
                    ]
                    invalid = invalid_calls(events)
                    trial.update(
                        grade_only_reward=reward(grade, invalid),
                        semantic_reward=reward(grade, invalid, trial["semantic"]),
                    )
                    write_json(path, trial)
                raw.append(trial)
            for count in sorted({4, args.draws}):
                prefix = raw[:count]
                group = {
                    "id": case.row.id,
                    "family": case.row.family,
                    "profile": name,
                    "draws": count,
                }
                for metric in ("grade_only", "semantic"):
                    group[metric] = group_stats(prefix, [row[f"{metric}_reward"] for row in prefix])
                groups.append(group)
            print(f"{name} {index}/{len(cases)}", flush=True)
    write_json(
        args.output / "summary.json",
        {
            "settings": settings,
            "totals": summarize_groups(groups, args.draws),
            "groups": groups,
        },
    )


if __name__ == "__main__":
    main()
