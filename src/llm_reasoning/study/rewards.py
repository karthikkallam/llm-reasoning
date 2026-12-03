"""Measure reward ties and credit useful arguments without rewarding call volume."""

import hashlib
import json
import statistics
from collections import Counter
from collections.abc import Sequence

from ..grading import Grade
from ..tools import Invocation

EXPECTED_FEEDBACK = {"series_moved", "unit_required"}


def invalid_calls(events: Sequence[Invocation]) -> int:
    return sum(
        not event.observation.ok and event.observation.error not in EXPECTED_FEEDBACK
        for event in events
    )


def native_invalid_calls(
    events: Sequence[Invocation], messages: Sequence[dict], *, penalize_refusals: bool = False
) -> int:
    responses = (
        str(message.get("content", "")) for message in messages if message.get("role") == "tool"
    )
    return invalid_calls(events) + sum(
        response.startswith("{'error':")
        or (penalize_refusals and response.startswith('{"ok":false,"error":"tool_limit",'))
        for response in responses
    )


def reward(
    grade: Grade, invalid: int, semantic: dict | None = None, workflow: dict | None = None
) -> float:
    shape = 0.0
    if not grade.success and semantic and semantic["expected_steps"]:
        step_credit = semantic["correct_steps"] / semantic["expected_steps"]
        argument_credit = semantic["correct_arguments"] / max(1, semantic["expected_arguments"])
        if semantic["expected_units"]:
            units = semantic["correct_units"] / semantic["expected_units"]
            argument_credit = 0.75 * argument_credit + 0.25 * units
        credit = 0.5 * step_credit + 0.5 * argument_credit
        if workflow is not None:
            components = [
                credit,
                workflow["correct_observation_fields"] / workflow["expected_observation_fields"],
            ]
            dependencies = workflow["expected_dependencies"]
            if dependencies:
                components.append(workflow["correct_source_handoffs"] / dependencies)
            credit = statistics.mean(components)
        shape = 0.2 * credit
    result = 0.8 * grade.success + 0.2 * grade.field_accuracy + shape - 0.05 * invalid
    return round(max(0.0, min(1.0, result)), 10)


def rollout_signature(rollout: dict) -> str:
    turns = rollout["attempt"]["turns"]
    observed = {
        "text": [turn["content"] for turn in turns],
        "calls": [[call["name"], call["arguments"]] for turn in turns for call in turn["calls"]],
    }
    return hashlib.sha256(json.dumps(observed, sort_keys=True).encode()).hexdigest()


def group_stats(rollouts: Sequence[dict], values: Sequence[float]) -> dict:
    variance = statistics.pvariance(values)
    return {
        "rollouts": len(rollouts),
        "unique_traces": len({rollout_signature(row) for row in rollouts}),
        "tied": variance <= 1e-12,
        "variance": variance,
        "mean_reward": statistics.mean(values),
        "solved": sum(row["grade"]["success"] for row in rollouts),
        "clipped": sum(row["attempt"]["stop"] == "token_limit" for row in rollouts),
        "tokens": sum(row["attempt"]["generated_tokens"] for row in rollouts),
        "reward_values": dict(Counter(str(value) for value in values)),
    }
