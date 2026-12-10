"""Matched prompt, tool, and model comparisons with resumable transcripts."""

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..agent import SYSTEM, BackendError, Message, run_agent
from ..backends import select_device
from ..dataset import Benchmark, digest_file, write_atomic_text, write_json
from ..grading import grade_answer, load_json, submission_matches_task
from ..schema import Answer, Reference, Split, Task, TaskRow
from ..tools import SUBMIT, Episode, Invocation, calculate
from .audit_v1 import v1_plans
from .benchmark import HOLDOUT_ROOT, ROOT, Procedure, StudyBenchmark, StudyRow
from .calculators import STUDY_SCHEMAS
from .models import CHECKPOINTS, DEFAULT_SAMPLING, Sampling, StudyBackend
from .trace import ExpectedCall, call_metrics, independently_grade, relaxed_answer
from .workflow import workflow_metrics

STRONG_SYSTEM = (
    "You are checking a quantitative research result. Use the conventions in this question. "
    "Check the frequency, units, sign, and whether an input is available at the time it is used. "
    "Keep full precision through intermediate calculations. Compare the final numbers with the "
    "specified threshold or rule before answering. Return exactly one JSON object with an "
    '"answers" object containing only the exact requested keys and correctly typed values.'
)
TOOL_SYSTEM = (
    " If a calculator applies, use it with every required argument. Match time scales and "
    "units; do not use a default that conflicts with the question. Use intermediate results to "
    "build later calls when needed. Check each tool result and use error feedback to correct inputs."
)


@dataclass(frozen=True)
class Condition:
    strong: bool = False
    tools: bool = False
    shots: bool = False
    thinking: bool = False
    constrained: bool = False
    observations: bool = False
    constrain_after_calls: bool = False

    @property
    def system(self) -> str:
        if not self.strong:
            return SYSTEM
        return STRONG_SYSTEM + (TOOL_SYSTEM if self.tools else "")


CONDITIONS = {
    "plain": Condition(),
    "strong": Condition(strong=True),
    "tools": Condition(strong=True, tools=True),
    "plain_tools": Condition(tools=True),
    "tool_shot": Condition(strong=True, tools=True, shots=True),
    "think": Condition(strong=True, thinking=True),
    "think_tools": Condition(strong=True, tools=True, thinking=True),
    "schema": Condition(strong=True, constrained=True),
    "observations": Condition(strong=True, observations=True),
    "schema_observations": Condition(strong=True, constrained=True, observations=True),
    "tools_final_schema": Condition(
        strong=True, tools=True, constrained=True, constrain_after_calls=True
    ),
}


@dataclass
class StudyCase:
    row: TaskRow
    reference: Reference
    plan: Sequence[ExpectedCall]
    demonstrations: Sequence[Message] = ()
    observed: Sequence[dict] = ()
    episode_factory: Callable[[Task], Episode] | None = None
    schemas: list[dict] | None = None
    feed_task: bool = False
    procedure: Procedure | None = None


def demonstration(prompt: str, events: Sequence[Invocation], answer: Answer) -> list[Message]:
    messages: list[Message] = [{"role": "user", "content": prompt}]
    for event in events:
        if event.call.name == SUBMIT:
            continue
        messages.extend(
            (
                {"role": "assistant", "content": "", "tool_calls": [event.call.message()]},
                {
                    "role": "tool",
                    "name": event.call.name,
                    "tool_call_id": event.call.id,
                    "content": event.observation.render(),
                },
            )
        )
    messages.append({"role": "assistant", "content": answer.model_dump_json()})
    return messages


def answer_for_training(reference: Reference) -> Answer:
    return Answer(
        answers={
            name: round(value, 8) if type(value) is float else value
            for name, value in reference.answers.items()
        }
    )


def v1_cases(benchmark: Benchmark, split: Split, per_family: int | None) -> list[StudyCase]:
    rows = benchmark.tasks(split)
    references = benchmark.references(split)
    plans = v1_plans(benchmark, split)
    train = benchmark.demonstrations("train")
    train_rows = {row.family: row for row in benchmark.tasks("train") if row.id.endswith("-012")}
    train_gold = benchmark.references("train")
    counts = Counter()
    cases = []
    for row in rows:
        if per_family is not None and counts[row.family] >= per_family:
            continue
        counts[row.family] += 1
        example = train_rows[row.family]
        observed = [
            {step.name: calculate(step.name, step.arguments).value} for step in plans[row.id]
        ]
        cases.append(
            StudyCase(
                row,
                references[row.id],
                plans[row.id],
                demonstration(
                    example.prompt,
                    train[example.id].invocations,
                    answer_for_training(train_gold[example.id]),
                ),
                observed,
            )
        )
    return cases


PANEL_SEED = 71317


def paired_panel(rows: Sequence[StudyRow], per_family: int | None) -> list[StudyRow]:
    if per_family is None:
        return list(rows)
    rng = np.random.default_rng(PANEL_SEED)
    strata = defaultdict(list)
    for row in rows:
        strata[row.family, row.distribution].append(row)
    panel = []
    for group in sorted(strata):
        members = sorted(strata[group], key=lambda row: row.id)
        selected = rng.choice(len(members), size=min(per_family, len(members)), replace=False)
        panel.extend(members[i] for i in sorted(selected))
    return panel


def plan_from_events(events: Sequence[Invocation]) -> list[ExpectedCall]:
    return [
        ExpectedCall(event.call.name, load_json(event.call.arguments))
        for event in events
        if event.observation.ok and event.call.name != SUBMIT
    ]


def v2_cases(benchmark: StudyBenchmark, split: Split, per_family: int | None) -> list[StudyCase]:
    rows = paired_panel(benchmark.tasks(split), per_family)
    references = benchmark.references(split)
    plans = benchmark.procedures(split)
    train = benchmark.procedures("train")
    train_gold = benchmark.references("train")
    exemplars = {
        row.family: demonstration(
            row.prompt, train[row.id].events, answer_for_training(train_gold[row.id])
        )
        for row in benchmark.tasks("train")
        if row.id.endswith("-012")
    }
    cases = []
    for row in rows:
        procedure = plans[row.id]
        cases.append(
            StudyCase(
                row=row,
                reference=references[row.id],
                plan=plan_from_events(procedure.events),
                demonstrations=exemplars[row.family],
                observed=[
                    {event.call.name: event.observation.model_dump(exclude_none=True)}
                    for event in procedure.events
                ],
                episode_factory=procedure.episode,
                schemas=STUDY_SCHEMAS,
                feed_task=procedure.feed is not None,
                procedure=procedure,
            )
        )
    return cases


def feed_recovery(events: Sequence[Invocation]) -> dict:
    retrieved = False
    received_feedback = False
    recovered = False
    for event in events:
        if event.call.name == "read_closes":
            if event.observation.ok:
                retrieved = True
                recovered |= received_feedback
            elif event.observation.error in {"series_moved", "unit_required"}:
                received_feedback = True
    return {"received_feedback": received_feedback, "retrieved": retrieved, "recovered": recovered}


def run_case(
    case: StudyCase,
    condition: Condition,
    backend: StudyBackend,
    *,
    seed: int,
    token_budget: int,
    sampling: Sampling,
    measure_workflow: bool = False,
) -> dict:
    row = case.row
    task = row.public()
    if condition.observations and case.observed:
        task = task.model_copy(
            update={
                "prompt": task.prompt
                + "\n\nVerified calculator observations (use these as inputs):\n"
                + json.dumps(case.observed, separators=(",", ":")),
            }
        )
    started = time.perf_counter()
    backend.begin(
        thinking=condition.thinking,
        sampling=sampling,
        constrained_task=task if condition.constrained else None,
        constrain_after_calls=condition.constrain_after_calls,
    )
    attempt = run_agent(
        backend,
        task,
        tools_enabled=condition.tools,
        shots=case.demonstrations if condition.shots else (),
        system=condition.system,
        episode=case.episode_factory(task) if case.episode_factory is not None else None,
        schemas=case.schemas,
        seed=seed,
        token_budget=token_budget,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    grade = grade_answer(row, case.reference, attempt.answer)
    recovery = None
    if attempt.answer is None and attempt.turns and not attempt.turns[-1].calls:
        recovery = relaxed_answer(row, attempt.turns[-1].content)
    trial = {
        "id": row.id,
        "family": row.family,
        "group": row.group,
        "distribution": getattr(row, "distribution", "v1"),
        "attempt": attempt.model_dump(mode="json"),
        "elapsed_ms": elapsed_ms,
        "grade": grade.model_dump(mode="json"),
        "strict_format": attempt.answer is not None
        and submission_matches_task(row, attempt.answer),
        "relaxed_success": grade.success
        or independently_grade(row, case.reference, recovery)["success"],
        "semantic": call_metrics(case.plan, attempt.invocations) if condition.tools else None,
        "feed_recovery": feed_recovery(attempt.invocations) if case.feed_task else None,
        "generations": backend.generations,
    }
    if measure_workflow and condition.tools:
        if case.procedure is None:
            raise ValueError("Workflow metrics require a verified case procedure.")
        trial["workflow"] = workflow_metrics(
            row.family,
            row,
            case.reference,
            case.procedure,
            attempt.invocations,
            attempt.answer,
            call_turns={
                call.id: turn for turn, output in enumerate(attempt.turns) for call in output.calls
            },
        )
    return trial


def run_panel(
    cases: Sequence[StudyCase],
    condition: Condition,
    backend: StudyBackend,
    output: Path,
    settings: dict,
    *,
    seed: int,
    token_budget: int,
    sampling: Sampling = DEFAULT_SAMPLING,
) -> None:
    settings = {
        **settings,
        "system": condition.system,
        "condition": {
            key: value
            for key, value in asdict(condition).items()
            if key != "constrain_after_calls" or value
        },
        "seed": seed,
        "token_budget": token_budget,
        "sampling": asdict(sampling),
        "task_ids": [case.row.id for case in cases],
    }
    settings_path = output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError(f"Existing run in {output} uses different settings.")
    write_json(settings_path, settings)
    traces = []
    for index, case in enumerate(cases, 1):
        row = case.row
        path = output / "trials" / f"{row.id}.json"
        metadata = {
            "id": row.id,
            "family": row.family,
            "group": row.group,
            "distribution": getattr(row, "distribution", "v1"),
        }
        trial = json.loads(path.read_text()) if path.exists() else {}
        if not isinstance(trial, dict) or (
            trial and any(trial.get(key) != value for key, value in metadata.items())
        ):
            raise ValueError(f"Saved trial metadata in {path} does not match the task.")
        if not trial or "infrastructure_error" in trial:
            try:
                trial = run_case(
                    case,
                    condition,
                    backend,
                    seed=seed,
                    token_budget=token_budget,
                    sampling=sampling,
                    measure_workflow=settings["suite"] == "v3",
                )
            except BackendError as error:
                trial = {**metadata, "infrastructure_error": str(error)}
            write_json(path, trial)
        traces.append(json.dumps(trial, ensure_ascii=False, allow_nan=False) + "\n")
        if index % 10 == 0 or index == len(cases):
            print(f"{output.name} {index}/{len(cases)}", flush=True)
    write_atomic_text(output / "traces.jsonl", "".join(traces))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("v1", "v2", "v3"), default="v2")
    parser.add_argument("--model", choices=CHECKPOINTS, default="0.6b")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weight-int8", action="store_true")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--per-family", type=int)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", choices=("default", "greedy"), default="default")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--condition", choices=CONDITIONS, action="append", required=True)
    args = parser.parse_args()

    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.per_family is not None and args.per_family < 1:
        parser.error("--per-family must be at least 1")
    if args.suite == "v1":
        benchmark = Benchmark(args.benchmark) if args.benchmark else Benchmark()
        cases = v1_cases(benchmark, args.split, args.per_family)
    else:
        benchmark = StudyBenchmark(args.benchmark or (HOLDOUT_ROOT if args.suite == "v3" else ROOT))
        if benchmark.manifest.version != int(args.suite[-1]):
            raise ValueError(f"The {args.suite} suite requires its corresponding manifest.")
        cases = v2_cases(benchmark, args.split, args.per_family)
    if args.panel is not None:
        try:
            panel = json.loads(args.panel.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"Could not read panel {args.panel}: {error}")
        if not isinstance(panel, dict):
            parser.error("Panel must be a JSON object.")
        if panel.get("dataset_sha256") != benchmark.fingerprint:
            parser.error("Panel must contain the selected benchmark's dataset_sha256.")
        ids = panel.get("task_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
            parser.error("Panel task_ids must be a nonempty list of strings.")
        by_id = {case.row.id: case for case in cases}
        if len(ids) != len(set(ids)) or any(task_id not in by_id for task_id in ids):
            parser.error("Panel contains duplicate IDs or IDs outside the selected split.")
        cases = [by_id[task_id] for task_id in ids]
    checkpoint = CHECKPOINTS[args.model]
    backend = StudyBackend(
        args.model, args.model_path, args.adapter, args.device, weight_int8=args.weight_int8
    )
    settings = {
        "suite": args.suite,
        "dataset_sha256": benchmark.fingerprint,
        "split": args.split,
        "checkpoint": asdict(checkpoint),
        "adapter_sha256": digest_file(args.adapter / "adapter_model.safetensors")
        if args.adapter
        else None,
        "platform": platform.platform(),
        "device": select_device(args.device),
        "dtype": str(backend.dtype),
    }
    if args.suite != "v1" or args.weight_int8:
        settings.update(precision=backend.precision, parameters=backend.parameter_count)
    sampling = DEFAULT_SAMPLING if args.sampling == "default" else Sampling(temperature=0)
    for name in args.condition:
        run_panel(
            cases,
            CONDITIONS[name],
            backend,
            args.output / name,
            settings,
            seed=args.seed,
            token_budget=args.tokens,
            sampling=sampling,
        )


if __name__ == "__main__":
    main()
