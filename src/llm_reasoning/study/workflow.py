"""Score tool prerequisites and how saved observations reach the answer."""

from collections.abc import Mapping, Sequence
from itertools import permutations

from ..grading import _matches, load_json, well_typed
from ..schema import Answer, Reference, Scalar, Task
from ..tools import SUBMIT, Invocation
from .benchmark import Procedure
from .trace import _compare, _equal, _leaves

# Each entry connects a reference step's output keys to the next tool's input keys.
PREREQUISITES = {
    "volatility": ((0, 1, {"volatility": "volatility"}),),
    "options": ((0, 1, {"volatility": "volatility"}),),
    "sharpe": ((0, 1, {"period_returns": "returns"}),),
    "exposure": ((0, 1, {"beta_notional": "beta_notional", "hedge_contracts": "hedge_contracts"}),),
    "hypothesis": ((0, 2, {"p_value": "p_first"}), (1, 2, {"p_value": "p_second"})),
    "revision": ((0, 1, {"series": "series", "unit": "unit"}), (1, 2, {"closes": "prices"})),
}

# These fields can be reconstructed from actual tool outputs without seeing the gold answer.
RESULT_FIELDS = {
    "volatility": {
        "volatility_pct": (0, "volatility", 100),
        "notional_kusd": (1, "notional_usd", 0.001),
        "binding": (1, "binding", 1),
    },
    "options": {"fair_cents": (1, "model_price", 100)},
    "sharpe": {"net_pct": (0, "net_return", 100), "sharpe": (1, "sharpe", 1)},
    "lookahead": {},
    "exposure": {
        "contracts": (1, "contracts", 1),
        "residual_kusd": (1, "residual", 0.001),
        "shock_pnl_usd": (1, "pnl", 1),
    },
    "hypothesis": {"p_a": (0, "p_value", 1), "p_b": (1, "p_value", 1)},
    "audit": {"sigma_bps": (0, "sigma_bps", 1)},
    "revision": {"volatility_pct": (2, "volatility", 100)},
}
DERIVED_FIELDS = {"lookahead": 2, "hypothesis": 1, "revision": 2}


def _same_value(left: object, right: object) -> bool:
    left_leaves = _leaves(left)
    right_leaves = _leaves(right)
    return left_leaves.keys() == right_leaves.keys() and all(
        _equal(value, right_leaves[key]) for key, value in left_leaves.items()
    )


def _align(plan: Sequence[Invocation], events: Sequence[Invocation]) -> list[int | None]:
    """Match repeated calls by arguments and outcome before measuring their order."""
    args = [load_json(step.call.arguments) for step in plan]
    scores = {}
    for step, expected in enumerate(plan):
        for index, event in enumerate(events):
            if expected.call.name != event.call.name:
                continue
            match = _compare(args[step], event)
            outcome = (event.observation.ok, event.observation.error) == (
                expected.observation.ok,
                expected.observation.error,
            )
            scores[step, index] = (int(outcome), match.correct, match.complete, 1)

    slots = [*range(len(events)), *([None] * max(0, len(plan) - len(events)))]
    if not slots:
        return [None] * len(plan)

    def rank(assignment: tuple) -> tuple:
        return tuple(
            sum(
                scores.get((step, index), (0, 0, 0, 0))[column]
                for step, index in enumerate(assignment)
            )
            for column in range(4)
        )

    best = max(permutations(slots, len(plan)), key=rank)
    return [index if (step, index) in scores else None for step, index in enumerate(best)]


def _observable_answers(family: str, aligned: list[Invocation | None]) -> dict[str, Scalar]:
    values = [
        event.observation.value or {} if event and event.observation.ok else {} for event in aligned
    ]
    answers = {}
    for name, (step, key, scale) in RESULT_FIELDS[family].items():
        if key in values[step]:
            value = values[step][key]
            answers[name] = value if scale == 1 else value * scale
    if family == "lookahead" and "net_return" in values[-1]:
        causal = values[-1]["net_return"]
        answers["clean_pct"] = causal * 100
        if "net_return" in values[0]:
            answers["optimism_bps"] = (values[0]["net_return"] - causal) * 10000
    if family == "hypothesis" and "first" in values[2] and "second" in values[2]:
        labels = ("none", "a", "b", "both")
        answers["discovery"] = labels[int(values[2]["first"]) + 2 * int(values[2]["second"])]
    if family == "revision":
        if aligned[0] is not None and aligned[0].observation.error in {
            "series_moved",
            "unit_required",
        }:
            answers["feed_error"] = aligned[0].observation.error
        if values[1].get("closes") and values[1].get("unit") in {"usd", "cents"}:
            factor = 100 if values[1]["unit"] == "cents" else 1
            answers["last_close_usd"] = values[1]["closes"][-1] / factor
    return answers


def _handoffs(
    family: str,
    plan: Procedure,
    calls: list[Invocation],
    positions: list[int | None],
    call_turns: Mapping[str, int] | None,
) -> dict:
    links = PREREQUISITES.get(family, ())
    counts = {
        "expected_dependencies": len(links),
        "available_dependencies": 0,
        "ordered_dependencies": 0,
        "observable_dependencies": 0,
        "observation_handoffs": 0,
        "correct_source_handoffs": 0,
    }
    for source, target, mapping in links:
        i, j = positions[source], positions[target]
        if i is None or j is None:
            continue
        previous = calls[i].observation
        if not previous.value:
            continue
        counts["available_dependencies"] += 1
        if i >= j:
            continue
        counts["ordered_dependencies"] += 1
        if call_turns is not None:
            left, right = call_turns.get(calls[i].call.id), call_turns.get(calls[j].call.id)
            if left is None or right is None or left >= right:
                continue
        counts["observable_dependencies"] += 1
        try:
            arguments = load_json(calls[j].call.arguments, limit=24000)
        except (ValueError, RecursionError):
            continue
        if not isinstance(arguments, dict):
            continue
        if not all(key in previous.value for key in mapping):
            continue
        handoff = {key: previous.value[name] for name, key in mapping.items()}
        passed = all(
            key in arguments and _same_value(value, arguments[key])
            for key, value in handoff.items()
        )
        if (family, source) == ("revision", 1) and previous.value.get("unit") == "cents":
            converted = [value / 100 for value in previous.value["closes"]]
            passed |= "prices" in arguments and _same_value(converted, arguments["prices"])
        if passed:
            counts["observation_handoffs"] += 1
            wanted = plan.events[source].observation
            counts["correct_source_handoffs"] += wanted.error == previous.error and _same_value(
                wanted.value, previous.value
            )
    return counts


def rollout_call_turns(messages: Sequence[dict], events: Sequence[Invocation]) -> dict[str, int]:
    """Associate native trainer observations with the assistant turn that requested them."""
    turn = -1
    observed = iter(events)
    event = next(observed, None)
    positions = {}
    for message in messages:
        if message.get("role") == "assistant":
            turn += 1
        if (
            event is not None
            and message.get("role") == "tool"
            and event.call.name == message.get("name")
            and event.observation.render() == message.get("content")
        ):
            positions[event.call.id] = turn
            event = next(observed, None)
    return positions


def workflow_metrics(
    family: str,
    task: Task,
    reference: Reference,
    plan: Procedure,
    events: Sequence[Invocation],
    answer: Answer | None,
    *,
    call_turns: Mapping[str, int] | None = None,
) -> dict[str, int]:
    calls = [event for event in events if event.call.name != SUBMIT]
    positions = _align(plan.events, calls)
    aligned = [calls[index] if index is not None else None for index in positions]
    expected = _observable_answers(family, aligned)
    submitted = answer.answers if answer is not None else {}
    typed = [
        field
        for field in task.fields
        if field.name in expected
        and field.name in submitted
        and well_typed(field, submitted[field.name])
    ]
    consistent = [
        field for field in typed if _matches(field, submitted[field.name], expected[field.name])
    ]
    return {
        **_handoffs(family, plan, calls, positions, call_turns),
        "expected_observation_fields": len(RESULT_FIELDS[family]) + DERIVED_FIELDS.get(family, 0),
        "available_observation_fields": len(expected),
        "submitted_observation_fields": len(typed),
        "observation_consistent_fields": len(consistent),
        "correct_observation_fields": sum(
            _matches(field, submitted[field.name], reference.answers[field.name])
            for field in consistent
        ),
    }
