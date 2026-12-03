"""Summarize measured optimizer costs and reward diagnostics from saved runs."""

import argparse
import json
from pathlib import Path

from llm_reasoning.dataset import write_json


def summarize(root: Path) -> dict:
    result = {}
    for path in sorted(root.glob("*/training.json")):
        train = json.loads(path.read_text())
        settings = train["settings"]
        steps = [row for row in train["history"] if "grad_norm" in row]
        invocation = {
            "stage": train["phase"],
            "seed": settings["seed"],
            "updates": train["optimizer_steps"],
            "wall_seconds": train["wall_seconds_this_invocation"],
            "adapter_sha256": train["adapter_sha256"],
            "device": train["device"],
            "initial_adapter_sha256": train["initial_adapter_sha256"],
            "logged_input_and_completion_tokens": round(steps[-1]["num_tokens"]),
            "zero_gradient_steps": sum(step["grad_norm"] == 0 for step in steps),
        }
        if train["phase"] == "sft":
            invocation["supervised_example_draws"] = round(
                steps[-1]["epoch"] * len(train["task_ids"])
            )
        else:
            audit = json.loads((path.parent / "audit.json").read_text())
            groups = {}
            for raw in (path.parent / "rollouts.jsonl").read_text().splitlines():
                group = json.loads(raw)
                if group["step"] <= train["optimizer_steps"]:
                    groups[group["step"]] = group
            invocation.update(audit)
            invocation["model_generated_tokens"] = sum(
                round(step["completions/mean_length"] * settings["rollouts"]) for step in steps
            )
            invocation["reward_spans_below_0_01"] = sum(
                max(group["rewards"]) - min(group["rewards"]) < 0.01 for group in groups.values()
            )
        result[path.parent.name] = invocation
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/v2/training"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, summarize(args.root))


if __name__ == "__main__":
    main()
