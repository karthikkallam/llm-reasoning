"""One deterministic grader for evaluation, reward, serving, and verification."""

import json
import math
from typing import Literal

from pydantic import ValidationError

from .schema import Answer, AnswerField, Contract, Reference, Scalar, Task

MAX_ANSWER_BYTES = 4096
FieldStatus = Literal["correct", "missing", "wrong_type", "wrong_value"]


class Grade(Contract):
    success: bool
    field_accuracy: float
    fields: dict[str, FieldStatus]
    unexpected_fields: tuple[str, ...] = ()
    format_error: bool = False


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def load_json(text: str, *, limit: int = MAX_ANSWER_BYTES) -> object:
    if len(text) > limit or len(text.encode("utf-8", errors="replace")) > limit:
        raise ValueError("JSON payload is too large.")
    return json.loads(text, object_pairs_hook=_object, parse_constant=_constant)


def parse_answer(text: str) -> Answer:
    return Answer.model_validate(load_json(text))


def well_typed(field: AnswerField, value: Scalar) -> bool:
    match field.kind:
        case "number":
            return type(value) in (float, int)
        case "integer":
            return type(value) is int
        case "boolean":
            return type(value) is bool
        case "category":
            return type(value) is str and value in field.choices


def submission_matches_task(task: Task, answer: Answer) -> bool:
    values = answer.answers
    return len(values) == len(task.fields) and all(
        field.name in values and well_typed(field, values[field.name]) for field in task.fields
    )


def _matches(field: AnswerField, value: Scalar, expected: Scalar) -> bool:
    if field.kind == "number":
        try:
            return math.isclose(value, expected, abs_tol=field.abs_tol, rel_tol=field.rel_tol)
        except OverflowError:
            return False
    return value == expected


def grade_answer(task: Task, reference: Reference, answer: Answer | None) -> Grade:
    if reference.id != task.id or not submission_matches_task(task, reference):
        raise ValueError(f"Invalid reference for task {task.id}")
    values = answer.answers if answer is not None else {}
    statuses: dict[str, FieldStatus] = {}
    for field in task.fields:
        name = field.name
        if name not in values:
            statuses[name] = "missing"
        elif not well_typed(field, values[name]):
            statuses[name] = "wrong_type"
        else:
            correct = _matches(field, values[name], reference.answers[name])
            statuses[name] = "correct" if correct else "wrong_value"
    unexpected = tuple(sorted(set(values) - statuses.keys()))
    accuracy = sum(value == "correct" for value in statuses.values()) / len(statuses)
    return Grade(
        success=accuracy == 1 and not unexpected,
        field_accuracy=accuracy,
        fields=statuses,
        unexpected_fields=unexpected,
        format_error=answer is None,
    )


def grade_text(task: Task, reference: Reference, text: str) -> Grade:
    try:
        answer = parse_answer(text)
    except (ValueError, ValidationError, RecursionError):
        answer = None
    return grade_answer(task, reference, answer)
