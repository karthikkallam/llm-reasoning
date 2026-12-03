"""Reconstruct submitted answers and compare observed calls with a reference plan."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

from ..grading import load_json, parse_answer
from ..schema import Answer, Reference, Task
from ..tools import SUBMIT, Invocation

UNIT_ARGUMENTS = frozenset(
    {
        "periods_per_year",
        "cash_return",
        "years",
        "rate",
        "dividend_yield",
        "volatility",
        "cost_bps",
        "hedge_multiplier",
        "multiplier",
        "alpha",
    }
)


@dataclass(frozen=True)
class ExpectedCall:
    name: str
    arguments: dict


def answer_from_trace(attempt: dict) -> Answer | None:
    """Read an accepted submission or the final raw model turn from a saved trace."""
    for event in attempt["invocations"]:
        if event["call"]["name"] == SUBMIT and event["observation"]["ok"]:
            return parse_answer(event["call"]["arguments"])
    turns = attempt["turns"]
    if attempt["stop"] not in {"final", "token_limit"} or not turns or turns[-1]["calls"]:
        return None
    try:
        return parse_answer(turns[-1]["content"])
    except (ValueError, RecursionError):
        return None


def independently_grade(task: Task, reference: Reference, answer: Answer | None) -> dict:
    values = answer.answers if answer else {}
    fields = {}
    for field in task.fields:
        if field.name not in values:
            fields[field.name] = "missing"
            continue
        actual = values[field.name]
        expected = reference.answers[field.name]
        match field.kind:
            case "number":
                typed = type(actual) in (int, float)
            case "integer":
                typed = type(actual) is int
            case "boolean":
                typed = type(actual) is bool
            case "category":
                typed = isinstance(actual, str) and actual in field.choices
        if not typed:
            fields[field.name] = "wrong_type"
            continue
        if field.kind == "number":
            try:
                limit = max(field.abs_tol, field.rel_tol * max(abs(actual), abs(expected)))
                close = abs(actual - expected) <= limit
            except OverflowError:
                close = False
        else:
            close = actual == expected
        fields[field.name] = "correct" if close else "wrong_value"
    correct = sum(status == "correct" for status in fields.values())
    extra = sorted(values.keys() - fields.keys())
    return {
        "success": correct == len(fields) and not extra,
        "field_accuracy": correct / len(fields),
        "fields": fields,
        "unexpected_fields": extra,
        "format_error": answer is None,
    }


def relaxed_answer(task: Task, text: str) -> Answer | None:
    """Diagnostic recovery from a single unambiguous embedded JSON answer."""
    decoder = json.JSONDecoder()
    candidates = []
    end = 0
    names = {field.name for field in task.fields}
    for start, char in enumerate(text[:16000]):
        if char != "{" or start < end:
            continue
        try:
            _, length = decoder.raw_decode(text[start:])
            end = start + length
            candidate = load_json(text[start:end])
        except (ValueError, RecursionError):
            continue
        if not isinstance(candidate, dict):
            continue
        if set(candidate) == names:
            candidate = {"answers": candidate}
        if set(candidate) == {"answers"}:
            try:
                candidates.append(Answer.model_validate(candidate))
            except ValueError:
                continue
    return candidates[0] if len(candidates) == 1 else None


def _leaves(value: object, prefix: tuple = ()) -> dict[tuple, object]:
    if isinstance(value, dict):
        return {
            path: leaf
            for key, item in value.items()
            for path, leaf in _leaves(item, (*prefix, key)).items()
        }
    if isinstance(value, (list, tuple)):
        return {
            path: leaf
            for index, item in enumerate(value)
            for path, leaf in _leaves(item, (*prefix, index)).items()
        }
    return {prefix: value}


def _equal(left: object, right: object) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        try:
            return math.isclose(left, right, rel_tol=5e-5, abs_tol=5e-7)
        except OverflowError:
            return False
    return type(left) is type(right) and left == right


@dataclass(frozen=True)
class CallMatch:
    name: bool = False
    complete: int = 0
    correct: int = 0
    unit_correct: int = 0
    numeric_correct: int = 0
    exact: bool = False


def _compare(expected: dict, observed: Invocation | None) -> CallMatch:
    if observed is None:
        return CallMatch()
    try:
        arguments = load_json(observed.call.arguments, limit=24000)
    except (ValueError, RecursionError):
        return CallMatch(name=True)
    want = _leaves(expected)
    got = _leaves(arguments)
    matching = {path for path in want.keys() & got.keys() if _equal(want[path], got[path])}
    schema = observed.observation.ok
    return CallMatch(
        name=True,
        complete=len(want.keys() & got.keys()),
        correct=len(matching),
        unit_correct=sum(path[-1] in UNIT_ARGUMENTS for path in matching),
        numeric_correct=sum(type(want[path]) in (int, float) for path in matching),
        exact=schema and matching == want.keys() == got.keys(),
    )


def call_metrics(plan: Sequence[ExpectedCall], events: Sequence[Invocation]) -> dict[str, int]:
    """Align repeated tool calls one to one before assigning semantic credit."""
    calls = [event for event in events if event.call.name != SUBMIT]
    # Bounded episodes and reference plans keep the matching space small.
    slots = max(len(calls), len(plan))
    best: tuple[CallMatch, ...] = ()
    best_rank = (0, 0, 0, 0)
    for assignment in permutations([*calls, *([None] * (slots - len(calls)))], len(plan)):
        matches = tuple(
            _compare(step.arguments, event)
            if event and event.call.name == step.name
            else CallMatch()
            for step, event in zip(plan, assignment, strict=True)
        )
        rank = (
            sum(match.exact for match in matches),
            sum(match.correct for match in matches),
            sum(match.complete for match in matches),
            sum(match.name for match in matches),
        )
        if rank > best_rank:
            best, best_rank = matches, rank
    leaves = [item for step in plan for item in _leaves(step.arguments).items()]
    return {
        "calls": len(calls),
        "valid_calls": sum(event.observation.ok for event in calls),
        "expected_steps": len(plan),
        "selected_steps": sum(match.name for match in best),
        "correct_steps": sum(match.exact for match in best),
        "expected_arguments": len(leaves),
        "complete_arguments": sum(match.complete for match in best),
        "correct_arguments": sum(match.correct for match in best),
        "expected_units": sum(path[-1] in UNIT_ARGUMENTS for path, _ in leaves),
        "correct_units": sum(match.unit_correct for match in best),
        "expected_numbers": sum(type(value) in (int, float) for _, value in leaves),
        "correct_numbers": sum(match.numeric_correct for match in best),
    }
