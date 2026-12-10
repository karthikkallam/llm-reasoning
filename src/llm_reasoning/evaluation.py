"""Run matched benchmark conditions and summarize reproducible paired comparisons."""

import hashlib
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .agent import (
    MAX_CALLS,
    MAX_GENERATED_TOKENS,
    MAX_TURNS,
    SYSTEM,
    TOOL_GUIDANCE,
    Attempt,
    Backend,
    BackendError,
    Message,
    run_agent,
)
from .backends import MODEL_ID, MODEL_REVISION, MODEL_SHA256, TEMPERATURE, TOP_K, TOP_P
from .dataset import Benchmark, write_atomic_text, write_json
from .grading import Grade, grade_answer
from .schema import Answer, Contract, Family, Split, Task, TaskRow
from .tools import SUBMIT, tool_schemas


@dataclass(frozen=True)
class Condition:
    model: str
    tools: bool
    few_shot: bool = False


CONDITIONS = {
    "base_zero": Condition("base", False),
    "base_few": Condition("base", False, True),
    "base_tools": Condition("base", True),
    "sft_zero": Condition("sft", False),
    "sft_tools": Condition("sft", True),
    "grpo_tools": Condition("grpo", True),
}

COMPARISONS = {
    "few_shot": ("base_few", "base_zero"),
    "tool_access": ("base_tools", "base_zero"),
    "sft_without_tools": ("sft_zero", "base_zero"),
    "sft_with_tools": ("sft_tools", "base_tools"),
    "grpo_with_tools": ("grpo_tools", "sft_tools"),
}


class Trial(Contract):
    id: str
    family: Family
    group: str
    attempt: Attempt | None = None
    grade: Grade | None = None
    infrastructure_error: str | None = None


def select_tasks(tasks: Sequence[TaskRow], per_family: int | None) -> list[TaskRow]:
    if per_family is None:
        return list(tasks)
    result = []
    counts: Counter = Counter()
    for task in tasks:
        if counts[task.family] < per_family:
            result.append(task)
            counts[task.family] += 1
    return result


def few_shot_examples(benchmark: Benchmark) -> dict[str, dict[str, list[Message]]]:
    gold = benchmark.references("train")
    shots: dict[str, dict[str, list[Message]]] = defaultdict(dict)
    for row in benchmark.tasks("train"):
        if row.id.endswith(("-011", "-037", "-059")):
            answer = Answer(answers=gold[row.id].answers)
            shots[row.family][row.id] = [
                {"role": "user", "content": row.prompt},
                {"role": "assistant", "content": answer.model_dump_json()},
            ]
    return dict(shots)


def shots_for(task: Task, examples: dict[str, dict[str, list[Message]]]) -> list[Message]:
    others = [
        messages
        for task_id, messages in examples.get(task.family, {}).items()
        if task_id != task.id
    ]
    return [message for example in others[:2] for message in example]


def _protocol_fingerprint() -> str:
    data = json.dumps([SYSTEM, TOOL_GUIDANCE, tool_schemas()], sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def evaluate(
    benchmark: Benchmark,
    output: Path,
    condition_name: str,
    make_backend: Callable[[], Backend],
    *,
    split: Split,
    per_family: int | None,
    seed: int,
    backend_info: dict,
) -> list[Trial]:
    condition = CONDITIONS[condition_name]
    rows = select_tasks(benchmark.tasks(split), per_family)
    gold = benchmark.references(split)
    shots = few_shot_examples(benchmark) if condition.few_shot else {}
    path = output / condition_name
    settings_path = path / "settings.json"
    settings = {
        "condition": condition_name,
        "split": split,
        "task_ids": [row.id for row in rows],
        "dataset_sha256": benchmark.fingerprint,
        "protocol_sha256": _protocol_fingerprint(),
        "base_model": MODEL_ID,
        "revision": MODEL_REVISION,
        "base_weights_sha256": MODEL_SHA256,
        "backend": backend_info,
        "platform": platform.platform(),
        "seed": seed,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_generated_tokens": MAX_GENERATED_TOKENS,
        "max_tool_calls": MAX_CALLS if condition.tools else 0,
        "max_turns": MAX_TURNS if condition.tools else 1,
        "shots_per_family": 2 if shots else 0,
    }
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError(f"{settings_path} contains different settings. Use a fresh output path.")
    write_json(settings_path, settings)
    backend = None
    trials = []
    for index, row in enumerate(rows, start=1):
        trial_path = path / "trials" / f"{row.id}.json"
        existing = (
            Trial.model_validate_json(trial_path.read_bytes()) if trial_path.exists() else None
        )
        if existing is not None and (existing.id, existing.family, existing.group) != (
            row.id,
            row.family,
            row.group,
        ):
            raise ValueError(f"Saved trial metadata in {trial_path} does not match the task.")
        if existing is not None and existing.grade is not None:
            trial = existing
        else:
            if backend is None:
                backend = make_backend()
            try:
                attempt = run_agent(
                    backend,
                    row.public(),
                    tools_enabled=condition.tools,
                    shots=shots_for(row, shots),
                    seed=seed,
                )
                trial = Trial(
                    id=row.id,
                    family=row.family,
                    group=row.group,
                    attempt=attempt,
                    grade=grade_answer(row, gold[row.id], attempt.answer),
                )
            except BackendError as error:
                trial = Trial(
                    id=row.id, family=row.family, group=row.group, infrastructure_error=str(error)
                )
            write_json(trial_path, trial.model_dump(mode="json", exclude_none=True))
        trials.append(trial)
        if index % 20 == 0 or index == len(rows):
            print(f"{condition_name}: {index}/{len(rows)}", flush=True)
    traces = path / "traces.jsonl"
    write_atomic_text(
        traces, "".join(trial.model_dump_json(exclude_none=True) + "\n" for trial in trials)
    )
    return trials


def failure(trial: Trial) -> str:
    if trial.grade is None or trial.attempt is None:
        return "infrastructure"
    if trial.grade.success:
        return "solved"
    if trial.attempt.stop.endswith("_limit"):
        return trial.attempt.stop
    if any(not event.observation.ok for event in trial.attempt.invocations):
        return "invalid_tool_call"
    if trial.grade.format_error:
        return "answer_format"
    if trial.grade.unexpected_fields or any(
        status in {"missing", "wrong_type"} for status in trial.grade.fields.values()
    ):
        return "answer_fields"
    return "incorrect_result"


def metrics(trials: Sequence[Trial]) -> dict:
    grades = [trial.grade for trial in trials if trial.grade is not None]
    attempts = [trial.attempt for trial in trials if trial.attempt is not None]
    elapsed = [attempt.elapsed_ms for attempt in attempts]
    calls = [call for attempt in attempts for call in attempt.invocations]
    analytical = [call for call in calls if call.call.name != SUBMIT]
    successes = sum(grade.success for grade in grades)
    return {
        "tasks": len(trials),
        "scored": len(grades),
        "infrastructure_errors": len(trials) - len(grades),
        "solved": successes,
        "accuracy": successes / len(grades) if grades else None,
        "field_accuracy": float(np.mean([grade.field_accuracy for grade in grades]))
        if grades
        else None,
        "calls": len(calls),
        "valid_calls": sum(call.observation.ok for call in calls),
        "analytical_calls": len(analytical),
        "valid_analytical_calls": sum(call.observation.ok for call in analytical),
        "p50_ms": float(np.percentile(elapsed, 50)) if elapsed else None,
        "p95_ms": float(np.percentile(elapsed, 95)) if elapsed else None,
        "generated_tokens": sum(attempt.generated_tokens for attempt in attempts),
        "failure_counts": dict(sorted(Counter(failure(trial) for trial in trials).items())),
    }


def paired_interval(after: Sequence[Trial], before: Sequence[Trial], seed: int = 20261202) -> dict:
    original = {trial.id: trial.grade.success for trial in before if trial.grade is not None}
    differences: dict[str, list[int]] = defaultdict(list)
    for trial in after:
        if trial.grade is not None and trial.id in original:
            differences[trial.family].append(int(trial.grade.success) - int(original[trial.id]))
    count = sum(len(values) for values in differences.values())
    if count == 0:
        return {"pairs": 0, "delta": None, "interval_95": None}
    rng = np.random.default_rng(seed)
    sums = np.zeros(2000)
    for family in sorted(differences):
        values = differences[family]
        sums += rng.choice(values, size=(len(sums), len(values))).sum(axis=1)
    return {
        "pairs": count,
        "delta": sum(map(sum, differences.values())) / count,
        "interval_95": np.percentile(sums / count, [2.5, 97.5]).tolist(),
    }


def summarize(output: Path) -> dict:
    conditions = {}
    settings = {}
    results = {}
    for name in CONDITIONS:
        root = output / name
        traces = root / "traces.jsonl"
        if not traces.exists():
            continue
        trials = [Trial.model_validate_json(line) for line in traces.read_text().splitlines()]
        manifest = json.loads((root / "settings.json").read_text())
        if [trial.id for trial in trials] != manifest["task_ids"]:
            raise ValueError(f"Trace order or task IDs disagree with {name}'s settings.")
        settings[name] = manifest
        results[name] = trials
        by_family: dict[str, list[Trial]] = defaultdict(list)
        for trial in trials:
            by_family[trial.family].append(trial)
        conditions[name] = {
            "overall": metrics(trials),
            "by_family": {family: metrics(items) for family, items in by_family.items()},
        }
    if not results:
        raise ValueError(f"No completed evaluation conditions in {output}")
    fingerprints = {
        (row["dataset_sha256"], row["split"], row["protocol_sha256"], row["seed"])
        for row in settings.values()
    }
    if len(fingerprints) != 1:
        raise ValueError("The evaluation conditions use different datasets, protocols, or seeds.")
    comparisons = {
        name: {"after": after, "before": before, **paired_interval(results[after], results[before])}
        for name, (after, before) in COMPARISONS.items()
        if after in results and before in results
    }
    return {"conditions": conditions, "comparisons": comparisons, "settings": settings}
