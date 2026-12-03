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
from .benchmark import HOLDOUT_ROOT, ROOT, StudyBenchmark
from .calculators import STUDY_SCHEMAS
from .evaluate import CONDITIONS, StudyCase, plan_from_events, run_case
from .models import CHECKPOINTS, DEFAULT_SAMPLING, Sampling, StudyBackend
from .rewards import group_stats, invalid_calls, reward
from .train import training_by_id, training_rows

SETTINGS = {"default": DEFAULT_SAMPLING, "wide": Sampling(temperature=1.05, top_p=0.97, top_k=50)}


def cases_for(
    suite: str, per_family: int, task_ids: list[str] | None = None
) -> tuple[list[StudyCase], str]:
    cases = []
    if suite == "v1":
        if task_ids is not None:
            raise ValueError("A task list requires the V2 or V3 benchmark.")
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
        benchmark = StudyBenchmark(HOLDOUT_ROOT if suite == "v3" else ROOT)
        plans = benchmark.procedures("train")
        gold = benchmark.references("train")
        rows = (
            training_rows(benchmark, per_family)
            if task_ids is None
            else training_by_id(benchmark, task_ids)
        )
        for row in rows:
            plan = plans[row.id]
            cases.append(
                StudyCase(
                    row,
                    gold[row.id],
                    plan_from_events(plan.events),
                    episode_factory=plan.episode,
                    schemas=STUDY_SCHEMAS,
                    feed_task=plan.feed is not None,
                    procedure=plan,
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
                for reward_name in ("grade_only", "semantic", "workflow"):
                    if reward_name not in group:
                        continue
                    stats = group[reward_name]
                    scores[f"{reward_name}_ties"] += stats["tied"]
                    scores[f"{reward_name}_perfect_ties"] += (
                        stats["tied"] and stats["mean_reward"] == 1
                    )
                    scores[f"{reward_name}_zero_ties"] += (
                        stats["tied"] and stats["mean_reward"] == 0
                    )
                    if reward_name == "workflow":
                        scores["workflow_groups_with_span_at_least_0_05"] += stats["span"] >= 0.05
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
    parser.add_argument("--suite", choices=("v1", "v2", "v3"), required=True)
    parser.add_argument("--model", choices=CHECKPOINTS, default="0.6b")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    cases_source = parser.add_mutually_exclusive_group()
    cases_source.add_argument("--per-family", type=int, default=2)
    cases_source.add_argument("--task-list", type=Path, help="JSON file of training task IDs")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=811)
    parser.add_argument("--draws", type=int, choices=(4, 8), default=8)
    parser.add_argument("--sampling", choices=SETTINGS, action="append")
    args = parser.parse_args()

    task_ids = json.loads(args.task_list.read_text())["task_ids"] if args.task_list else None
    cases, fingerprint = cases_for(args.suite, args.per_family, task_ids)
    profiles = {name: SETTINGS[name] for name in args.sampling} if args.sampling else SETTINGS
    settings = {
        "suite": args.suite,
        "dataset_sha256": fingerprint,
        "adapter_sha256": digest_file(args.adapter / "adapter_model.safetensors"),
        "seed": args.seed,
        "draws": args.draws,
        "completion_budget": args.tokens,
        "task_ids": [case.row.id for case in cases],
        "profiles": {name: asdict(settings) for name, settings in profiles.items()},
    }
    if args.suite == "v3" or args.model != "0.6b":
        settings["checkpoint"] = asdict(CHECKPOINTS[args.model])
    destination = args.output / "settings.json"
    if destination.exists() and json.loads(destination.read_text()) != settings:
        raise ValueError("Existing probe settings differ.")
    write_json(destination, settings)
    backend = StudyBackend(args.model, args.model_path, args.adapter, args.device)
    condition = CONDITIONS["plain_tools" if args.suite == "v1" else "tools"]

    groups = []
    for name, sampling in profiles.items():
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
                        measure_workflow=args.suite == "v3",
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
                    if args.suite == "v3":
                        trial["workflow_reward"] = reward(
                            grade, invalid, trial["semantic"], trial["workflow"]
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
                metrics = (
                    ("grade_only", "semantic", "workflow")
                    if args.suite == "v3"
                    else ("grade_only", "semantic")
                )
                for metric in metrics:
                    values = [row[f"{metric}_reward"] for row in prefix]
                    group[metric] = group_stats(prefix, values)
                    if metric == "workflow":
                        group[metric]["span"] = max(values) - min(values)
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
