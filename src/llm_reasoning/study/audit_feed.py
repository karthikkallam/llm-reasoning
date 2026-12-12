"""Audit feed retries in the archived V3 holdout without running a model."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from ..dataset import write_json
from ..grading import load_json
from ..tools import MAX_TOOL_ARGUMENT_BYTES
from .analyze import load_run, regrade
from .benchmark import load_panel
from .models import CHECKPOINTS

RETRY_ERRORS = {"series_moved", "unit_required"}


def summarize_retries(trials: Sequence[dict]) -> dict:
    counts = {
        "tasks": len(trials),
        "first_retries": 0,
        "first_retry_series_correct": 0,
        "first_retry_unit_correct": 0,
        "first_retry_retrieved": 0,
        "retrieved_after_feedback": 0,
        "exact": sum(trial["grade"]["success"] for trial in trials),
    }
    errors: Counter[str] = Counter()
    units: Counter[str] = Counter()
    for trial in trials:
        attempt = trial["attempt"]
        turns = {
            call["id"]: index
            for index, turn in enumerate(attempt["turns"])
            for call in turn["calls"]
        }
        reads = [
            event for event in attempt["invocations"] if event["call"]["name"] == "read_closes"
        ]
        feedback = next(
            (event for event in reads if event["observation"].get("error") in RETRY_ERRORS),
            None,
        )
        if feedback is None:
            continue
        errors[feedback["observation"]["error"]] += 1
        feedback_turn = turns[feedback["call"]["id"]]
        retries = [event for event in reads if turns[event["call"]["id"]] > feedback_turn]
        if not retries:
            continue

        first = retries[0]
        counts["first_retries"] += 1
        counts["first_retry_retrieved"] += first["observation"]["ok"]
        counts["retrieved_after_feedback"] += any(event["observation"]["ok"] for event in retries)
        try:
            arguments = load_json(first["call"]["arguments"], limit=MAX_TOOL_ARGUMENT_BYTES)
        except (ValueError, RecursionError):
            arguments = None
        fields = arguments if isinstance(arguments, dict) else {}
        wanted = feedback["observation"]["value"]
        counts["first_retry_series_correct"] += fields.get("series") == wanted["series"]
        actual_unit = fields.get("unit")
        counts["first_retry_unit_correct"] += actual_unit == wanted["unit"]
        label = actual_unit if actual_unit in ("usd", "cents") else "invalid or missing"
        units[f"{wanted['unit']} -> {label}"] += 1

    return counts | {"feedback_errors": dict(errors), "first_retry_units": dict(units)}


def audit() -> dict:
    lock = json.loads(Path("configs/v3/heldout-lock.json").read_text())
    fingerprint = lock["dataset_sha256"]
    task_ids = load_panel(Path(lock["panel"]), fingerprint)
    shared = {"suite": "v3", "split": "test", "dataset_sha256": fingerprint, "task_ids": task_ids}
    arms = {arm["label"]: arm for arm in lock["arms"]}
    runs = {}
    for name in ("sft-17b", "upstream-4b"):
        arm = arms[name]
        source = Path("results/v3/heldout") / name / lock["condition"]
        settings, trials = load_run(source)
        expected = shared | {
            "checkpoint": asdict(CHECKPOINTS[arm["model"]]),
            "adapter_sha256": arm.get("adapter_sha256"),
        }
        if not settings["condition"]["tools"] or any(
            settings[key] != value for key, value in expected.items()
        ):
            raise ValueError(f"{source} does not match the frozen evaluation.")
        feed = [trial for trial in trials if trial["id"].startswith("test-revision-")]
        verified = regrade(settings, feed)
        if not feed or verified != len(feed):
            raise ValueError(f"{source} must contain completed feed trials.")
        runs[name] = {
            "source": str(source),
            "regraded": verified,
            "by_distribution": {
                regime: summarize_retries(
                    [trial for trial in feed if trial["distribution"] == regime]
                )
                for regime in ("id", "ood")
            },
        }
    return {"dataset_sha256": fingerprint, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_json(parser.parse_args().output, audit())
