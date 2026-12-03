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


def compare(root: Path) -> dict:
    receipt = {}
    for name, (path, condition) in RUNS.items():
        panel = json.loads(Path(f"configs/study/replay-{name}.json").read_text())
        original_settings, original = load_run(root / path)
        settings, trials = load_run(root / "reproduction" / name / condition)
        if settings["task_ids"] != panel["task_ids"]:
            raise ValueError(f"{name}: rerun tasks differ from the frozen panel.")
        expected_settings = original_settings | {"task_ids": panel["task_ids"]}
        if settings != expected_settings or settings["dataset_sha256"] != panel["dataset_sha256"]:
            raise ValueError(f"{name}: rerun settings differ from the original experiment.")
        if regrade(settings, trials) != len(trials):
            raise ValueError(f"{name}: rerun contains unfinished trials.")

        original_by_id = {row["id"]: row for row in original}
        pairs = [(row, original_by_id[row["id"]]) for row in trials]
        receipt[name] = {
            "tasks": len(trials),
            "matching_grades": sum(a["grade"] == b["grade"] for a, b in pairs),
            "matching_raw_generations": sum(a["generations"] == b["generations"] for a, b in pairs),
            "matching_submissions": sum(
                a["attempt"]["answer"] == b["attempt"]["answer"] for a, b in pairs
            ),
        }
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, compare(args.root))


if __name__ == "__main__":
    main()
