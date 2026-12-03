"""Regrade stored GRPO completions and verify the rewards used for optimization."""

import argparse
import json
import math
import statistics
from pathlib import Path

from ..dataset import write_json
from ..grading import Grade, parse_answer
from ..tools import SUBMIT, Invocation
from .benchmark import ROOT, StudyBenchmark, _same_observation
from .evaluate import plan_from_events
from .rewards import invalid_calls, reward
from .trace import call_metrics, independently_grade
from .workflow import rollout_call_turns, workflow_metrics


def _submitted_answer(completion, events):
    for event in events:
        if event.call.name == SUBMIT and event.observation.ok:
            return parse_answer(event.call.arguments)
    final = completion[-1] if completion else {}
    if final.get("role") != "assistant" or final.get("tool_calls"):
        return None
    try:
        return parse_answer(final.get("content") or "")
    except (ValueError, RecursionError):
        return None


def audit(benchmark: StudyBenchmark, directory: Path) -> dict:
    training = json.loads((directory / "training.json").read_text())
    if training["dataset_sha256"] != benchmark.fingerprint:
        raise ValueError("Training log belongs to a different benchmark.")
    settings = training["settings"]
    tasks = {task.id: task for task in benchmark.tasks("train")}
    references = benchmark.references("train")
    plans = benchmark.procedures("train")
    policy_steps = {}
    repeated_steps = 0
    discarded = 0
    for line in (directory / "rollouts.jsonl").read_text().splitlines():
        group = json.loads(line)
        step = group["step"]
        if step > training["optimizer_steps"]:
            discarded += 1
            continue
        if step in policy_steps:
            repeated_steps += 1
        policy_steps[step] = group
    if policy_steps.keys() != set(range(1, training["optimizer_steps"] + 1)):
        raise ValueError("Expected at least one rollout record per completed training step.")
    log = {row["step"]: row for row in training["history"] if "frac_reward_zero_std" in row}
    verified, ties, exact = 0, 0, 0
    for step, group in sorted(policy_steps.items()):
        batch = group["rollouts"]
        ids = {rollout["id"] for rollout in batch}
        if len(ids) != 1 or len(batch) != settings["rollouts"]:
            raise ValueError(f"Fragmented rollout group at step {step}.")
        task_id = next(iter(ids))
        schedule = training["task_ids"]
        if task_id != schedule[(step - 1) % len(schedule)]:
            raise ValueError(f"Training task {task_id} disagrees with the schedule at step {step}.")
        task = tasks[task_id]
        plan = plan_from_events(plans[task_id].events)
        scores = []
        for row in batch:
            events = [Invocation.model_validate(event) for event in row["invocations"]]
            if benchmark.manifest.version == 3:
                episode = plans[task_id].episode(task.public())
                for event in events:
                    if not _same_observation(
                        episode.invoke(event.call).model_dump(), event.observation.model_dump()
                    ):
                        raise ValueError(f"Tool replay differs at step {step} / {task_id}.")
            messages = row["completion"]
            answer = _submitted_answer(messages, events)
            independent = independently_grade(task, references[task_id], answer)
            if independent != row["grade"]:
                raise ValueError(f"Regraded answer differs for step {step} / {task_id}.")
            grade = Grade.model_validate(independent)
            semantic = call_metrics(plan, events)
            if semantic != row["semantic"]:
                raise ValueError(f"Call argument audit differs at step {step} / {task_id}.")
            invalid = invalid_calls(events) + sum(
                message.get("role") == "tool"
                and str(message.get("content", "")).startswith("{'error':")
                for message in messages
            )
            ordinary = reward(grade, invalid)
            shaped = reward(grade, invalid, semantic)
            if (ordinary, shaped) != (row["reward_grade"], row["reward_semantic"]):
                raise ValueError(f"Reward mismatch at step {step} / {task_id}.")
            if settings.get("workflow_reward"):
                workflow = workflow_metrics(
                    task.family,
                    task,
                    references[task_id],
                    plans[task_id],
                    events,
                    answer,
                    call_turns=rollout_call_turns(messages, events),
                )
                value = reward(grade, invalid, semantic, workflow)
                if workflow != row["workflow"] or value != row["reward_workflow"]:
                    raise ValueError(f"Workflow reward differs at step {step} / {task_id}.")
            else:
                value = shaped if settings["semantic"] else ordinary
            scores.append(value)
            verified += 1
            exact += grade.success
        variance = statistics.pvariance(scores)
        if scores != group["rewards"] or not math.isclose(
            variance, group["reward_variance"], abs_tol=1e-12
        ):
            raise ValueError(f"Group reward mismatch at step {step}.")
        tied = variance <= 1e-12
        if step in log and tied != bool(log[step]["frac_reward_zero_std"]):
            raise ValueError(f"Trainer reported a different reward tie at step {step}.")
        ties += tied
    return {
        "steps": len(policy_steps),
        "regraded_rollouts": verified,
        "exact_rollouts": exact,
        "reward_ties": ties,
        "repeated_step_records": repeated_steps,
        "unapplied_groups": discarded,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--benchmark", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(StudyBenchmark(args.benchmark), args.run)
    if args.output:
        write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
