"""Compare rerun model outputs with the original held-out transcripts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from llm_reasoning.dataset import write_json
from llm_reasoning.study.analyze import load_run, regrade
from llm_reasoning.study.evaluate import CONDITIONS
from llm_reasoning.study.models import CHECKPOINTS, DEFAULT_SAMPLING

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
    original_by_id = {row["id"]: row for row in original}
    if not trials or not all(row["id"] in original_by_id for row in trials):
        raise ValueError(f"{panel_path}: expected a nonempty subset of the original tasks.")
    matched_originals = [original_by_id[row["id"]] for row in trials]
    if regrade(original_settings, matched_originals) != len(matched_originals):
        raise ValueError(f"{original_path}: matched original trials are unfinished.")
    if regrade(settings, trials) != len(trials):
        raise ValueError(f"{replay_path}: rerun contains unfinished trials.")

    pairs = list(zip(trials, matched_originals, strict=True))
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


def compare_locked(root: Path, lock_path: Path) -> dict:
    lock = json.loads(lock_path.read_text())
    panel = json.loads(Path(lock["panel"]).read_text())
    condition = CONDITIONS[lock["condition"]]
    if lock["sampling"] != "default" or panel["dataset_sha256"] != lock["dataset_sha256"]:
        raise ValueError("The V3 lock uses an unexpected sampler or dataset.")
    flags = asdict(condition)
    if not flags["constrain_after_calls"]:
        del flags["constrain_after_calls"]
    shared = {
        "suite": "v3",
        "split": "test",
        "dataset_sha256": lock["dataset_sha256"],
        "task_ids": panel["task_ids"],
        "seed": lock["seed"],
        "token_budget": lock["tokens"],
        "system": condition.system,
        "condition": flags,
        "sampling": asdict(DEFAULT_SAMPLING),
        "device": "cuda",
        "dtype": "torch.bfloat16",
    }
    replays = {}
    hardware = set()
    for arm in lock["arms"]:
        original = root / "heldout" / arm["label"] / lock["condition"]
        settings, _ = load_run(original)
        expected = shared | {
            "checkpoint": asdict(CHECKPOINTS[arm["model"]]),
            "adapter_sha256": arm.get("adapter_sha256"),
        }
        if any(settings[key] != value for key, value in expected.items()):
            raise ValueError(f"Evaluation settings disagree with the freeze for {arm['label']}.")
        hardware.add((settings["platform"], settings["precision"]))
        if arm.get("replay"):
            replay = root / "reproduction" / arm["label"] / lock["condition"]
            replays[arm["label"]] = compare_pair(original, replay, Path(lock["replay_panel"]))
    if len(hardware) != 1:
        raise ValueError("Held-out inference requires one matched platform and precision.")
    return {
        "arms_checked": len(lock["arms"]),
        "panel_size": len(panel["task_ids"]),
        "replays": replays,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/v2"))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--pair", type=Path, nargs=3, metavar=("ORIGINAL", "REPLAY", "PANEL"))
    scope.add_argument(
        "--study-lock", type=Path, help="Verify the V3 freeze and its inference reruns"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.study_lock:
        receipt = compare_locked(args.root, args.study_lock)
    elif args.pair:
        receipt = compare_pair(*args.pair)
    else:
        receipt = compare(args.root)
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
