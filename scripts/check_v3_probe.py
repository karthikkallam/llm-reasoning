"""Replay the archived V3 training probe and recover its rollout selection."""

import argparse
import gzip
import json
from pathlib import Path

from llm_reasoning.dataset import write_json
from llm_reasoning.grading import Grade
from llm_reasoning.study.analyze import regrade
from llm_reasoning.study.probe import summarize_groups
from llm_reasoning.study.rewards import group_stats, invalid_calls, reward
from llm_reasoning.tools import Invocation

REWARDS = ("grade_only", "semantic", "workflow")


def load_profile(path: Path, task_ids: list[str], draws: int) -> dict[str, list[dict]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        trials = [json.loads(line) for line in handle]
    keys = [(row["id"], row["draw"]) for row in trials]
    if keys != [(task, draw) for task in task_ids for draw in range(draws)]:
        raise ValueError(f"Wrong trial order or coverage in {path}.")
    return {
        task: trials[index * draws : (index + 1) * draws] for index, task in enumerate(task_ids)
    }


def grade_groups(profile: str, task_trials: dict[str, list[dict]]) -> list[dict]:
    groups = []
    for task_id, rows in task_trials.items():
        for row in rows:
            grade = Grade.model_validate(row["grade"])
            calls = [Invocation.model_validate(item) for item in row["attempt"]["invocations"]]
            invalid = invalid_calls(calls)
            expected = (
                reward(grade, invalid),
                reward(grade, invalid, row["semantic"]),
                reward(grade, invalid, row["semantic"], row["workflow"]),
            )
            if expected != tuple(row[f"{key}_reward"] for key in REWARDS):
                raise ValueError(f"Reward mismatch for {profile}/{task_id} draw {row['draw']}.")
        for draws in sorted({4, len(rows)}):
            sample = rows[:draws]
            group = {"id": task_id, "family": rows[0]["family"], "profile": profile, "draws": draws}
            for name in REWARDS:
                values = [row[f"{name}_reward"] for row in sample]
                group[name] = group_stats(sample, values)
                if name == "workflow":
                    group[name]["span"] = max(values) - min(values)
            groups.append(group)
    return groups


def curriculum_choice(groups: list[dict], families: list[str]) -> tuple[dict, list[str]]:
    selected = []
    for family in families:
        candidates = [row for row in groups if row["family"] == family]
        if len(candidates) != 8:
            raise ValueError(f"Expected eight sampled training groups for {family}.")
        candidates.sort(
            key=lambda row: (
                row["workflow"]["span"] < 0.05,
                not 0 < row["workflow"]["solved"] < row["draws"],
                -row["workflow"]["span"],
                row["id"],
            )
        )
        selected.append(candidates[:4])
    schedule = [row for band in zip(*selected, strict=True) for row in band]
    choice = {
        "profile": "wide",
        "draws": 4,
        "groups": len(schedule),
        "useful_spans": sum(row["workflow"]["span"] >= 0.05 for row in schedule),
        "groups_with_exact_solve": sum(row["workflow"]["solved"] > 0 for row in schedule),
    }
    return choice, [row["id"] for row in schedule]


def verify(directory: Path, curriculum_panel: dict | None = None) -> dict:
    settings = json.loads((directory / "settings.json").read_text())
    saved = json.loads((directory / "summary.json").read_text())
    tasks, draws, profiles = settings["task_ids"], settings["draws"], settings["profiles"]
    if settings != saved["settings"] or settings["suite"] != "v3" or len(set(tasks)) != len(tasks):
        raise ValueError("Probe settings differ from the frozen V3 design.")
    if curriculum_panel is None:
        if len(tasks) != 16 or draws != 8 or set(profiles) != {"default", "wide"}:
            raise ValueError("Wrong sampling plan for the balanced probe.")
    elif (
        len(tasks) != 32
        or tasks != curriculum_panel["task_ids"]
        or settings["dataset_sha256"] != curriculum_panel["dataset_sha256"]
        or draws != 4
        or set(profiles) != {"wide"}
    ):
        raise ValueError("Wrong sampling plan for the curriculum probe.")

    trials, groups = [], []
    for profile in profiles:
        panel = load_profile(directory / f"{profile}.jsonl.gz", tasks, draws)
        trials.extend(row for rows in panel.values() for row in rows)
        groups.extend(grade_groups(profile, panel))

    trace_settings = settings | {
        "split": "train",
        "condition": {"tools": True, "thinking": False},
        "token_budget": settings["completion_budget"],
    }
    verified = regrade(trace_settings, trials)
    if verified != len(trials):
        raise ValueError(f"Only {verified} of {len(trials)} probe rollouts could be replayed.")
    totals = json.loads(json.dumps(summarize_groups(groups, draws)))
    if groups != saved["groups"] or totals != saved["totals"]:
        raise ValueError("Replayed groups differ from the archived reward summary.")

    choices = []
    for profile in profiles:
        for count in sorted({4, draws}):
            sample = [
                g["workflow"] for g in groups if g["profile"] == profile and g["draws"] == count
            ]
            choices.append(
                {
                    "profile": profile,
                    "draws": count,
                    "groups": len(sample),
                    "useful_spans": sum(g["span"] >= 0.05 for g in sample),
                    "groups_with_exact_solve": sum(g["solved"] > 0 for g in sample),
                }
            )
    best = max(
        choices, key=lambda r: (r["useful_spans"], r["groups_with_exact_solve"], -r["draws"])
    )
    if curriculum_panel is not None:
        best, tasks = curriculum_choice(groups, curriculum_panel["families"])
    return {
        "verified_rollouts": verified,
        "choices": choices,
        "winner": best,
        "passed": best["useful_spans"] * 2 >= best["groups"],
        "task_ids": tasks,
        "adapter_sha256": settings["adapter_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--curriculum-panel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = json.loads(args.curriculum_panel.read_text()) if args.curriculum_panel else None
    write_json(args.output, verify(args.probe, panel))


if __name__ == "__main__":
    main()
