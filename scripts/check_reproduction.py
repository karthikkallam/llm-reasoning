"""Compare rerun model outputs with the original held-out transcripts."""

import argparse
import json
from pathlib import Path

from llm_reasoning.dataset import write_json
from llm_reasoning.study.analyze import load_run, regrade

RUNS = {
    "v2-sft": ("heldout/v2-sft/tools", "tools"),
    "qwen17b": ("scale/qwen17b/tool_shot", "tool_shot"),
}


def compare_pair(original_path: Path, replay_path: Path, panel_path: Path) -> dict:
    panel = json.loads(panel_path.read_text())
    original_settings, original = load_run(original_path)
    settings, trials = load_run(replay_path)
    if settings["task_ids"] != panel["task_ids"]:
        raise ValueError(f"{replay_path}: rerun tasks differ from the frozen panel.")
    expected_settings = original_settings | {"task_ids": panel["task_ids"]}
    if settings != expected_settings or settings["dataset_sha256"] != panel["dataset_sha256"]:
        raise ValueError(f"{replay_path}: rerun settings differ from the original experiment.")
    if regrade(settings, trials) != len(trials):
        raise ValueError(f"{replay_path}: rerun contains unfinished trials.")

    original_by_id = {row["id"]: row for row in original}
    pairs = [(row, original_by_id[row["id"]]) for row in trials]
    return {
        "tasks": len(trials),
        "matching_grades": sum(a["grade"] == b["grade"] for a, b in pairs),
        "matching_raw_generations": sum(a["generations"] == b["generations"] for a, b in pairs),
        "matching_submissions": sum(
            a["attempt"]["answer"] == b["attempt"]["answer"] for a, b in pairs
        ),
    }


def compare(root: Path) -> dict:
    return {
        name: compare_pair(
            root / path,
            root / "reproduction" / name / condition,
            Path(f"configs/study/replay-{name}.json"),
        )
        for name, (path, condition) in RUNS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/v2"))
    parser.add_argument("--pair", type=Path, nargs=3, metavar=("ORIGINAL", "REPLAY", "PANEL"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = compare_pair(*args.pair) if args.pair else compare(args.root)
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
