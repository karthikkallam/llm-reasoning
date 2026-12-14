"""Compare quote-feed retries and cents-to-dollars demonstrations on paired cases."""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np

from ..agent import MAX_CALLS, MAX_TURNS, Backend, Generation, Message, qwen_generation, run_agent
from ..backends import select_device
from ..dataset import digest_file, write_json
from ..generate import json_line
from ..grading import grade_answer
from ..schema import Answer, Reference
from ..tools import Observation, make_call
from .audit_feed import RETRY_ERRORS, summarize_retries
from .benchmark import HOLDOUT_ROOT, Procedure, StudyBenchmark, StudyRow
from .calculators import STUDY_SCHEMAS, ReadArgs
from .evaluate import CONDITIONS, answer_for_training, demonstration
from .feed_panel import (
    HOLDOUT_PANEL,
    FeedCase,
    load_development_panel,
    load_holdout_panel,
    panel_digest,
)
from .models import CHECKPOINTS, Sampling, StudyBackend, checkpoint_dtype
from .problems import quote_feed_problem
from .trace import answer_from_trace, independently_grade

ARMS = ("native", "copy_metadata")
DEMONSTRATION_ARMS = ("copy_metadata", "conversion_demo")
CONVERSION_RESULTS = Path("results/feed-recovery/conversion")
DEMO_ID = "train-revision-012"
TOKEN_BUDGET = 640
SEED = 42
SAMPLING = Sampling(temperature=0)


def conversion_demonstration(
    row: StudyRow, procedure: Procedure, reference: Reference
) -> list[Message]:
    feed = procedure.feed
    if (
        feed is None
        or feed.original.unit != "usd"
        or feed.replacement.unit != "usd"
        or feed.original.series == feed.replacement.series
    ):
        raise ValueError(f"{row.id} must demonstrate a rename with dollar closes.")
    calculator = procedure.events[-1]
    periods = json.loads(calculator.call.arguments)["periods_per_year"]
    replacement = feed.replacement.model_copy(update={"unit": "cents"})
    example = quote_feed_problem(
        feed.model_copy(update={"replacement": replacement}),
        weekly=periods == 52,
        layout=row.layout,
    )
    if not row.prompt.startswith(example.prompt):
        raise ValueError(f"{row.id} changed wording in the cents demonstration.")
    if not grade_answer(row, reference, Answer(answers=example.solved)).success:
        raise ValueError(f"{row.id} changed its dollar answers in the cents demonstration.")
    return demonstration(row.prompt, example.workflow.events, answer_for_training(reference))


class CopyMetadata:
    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.turn = 0
        self.edit: dict | None = None

    def generate(
        self, messages: Sequence[Message], tools: list[dict], max_tokens: int, seed: int
    ) -> Generation:
        generated = self.backend.generate(messages, tools, max_tokens, seed)
        turn = self.turn
        self.turn += 1
        if self.edit is not None or not any(call.name == "read_closes" for call in generated.calls):
            return generated

        responses = []
        for message in reversed(messages):
            if message["role"] == "user":
                break
            if message["role"] == "tool":
                responses.append(message)
        retry = next(
            (
                (index, call)
                for index, call in enumerate(generated.calls[: MAX_CALLS - len(responses)])
                if call.name == "read_closes"
            ),
            None,
        )
        if retry is None:
            return generated
        index, call = retry
        for response in reversed(responses):
            if response["name"] != "read_closes":
                continue
            observation = Observation.model_validate_json(response["content"])
            if observation.ok or observation.error not in RETRY_ERRORS:
                continue
            requested = ReadArgs.model_validate(observation.value).model_dump()
            original = json.loads(call.arguments)
            amended = original | requested
            self.edit = {
                "call_id": f"call-{turn}-{index}",
                "feedback_call_id": response["tool_call_id"],
                "original_arguments": original,
                "amended_arguments": amended,
            }
            calls = list(generated.calls)
            calls[index] = make_call(call.name, amended, call.id)
            return generated.model_copy(update={"calls": tuple(calls)})
        return generated


def evaluate_trial(backend: Backend, case: FeedCase, shots: Sequence[Message], arm: str) -> dict:
    task = case.row.public()
    editor = CopyMetadata(backend) if arm in DEMONSTRATION_ARMS else None
    attempt = run_agent(
        editor if editor is not None else backend,
        task,
        tools_enabled=True,
        shots=shots,
        system=CONDITIONS["tool_shot"].system,
        episode=case.procedure.episode(task),
        schemas=STUDY_SCHEMAS,
        seed=SEED,
        token_budget=TOKEN_BUDGET,
    )
    edit = editor.edit if editor is not None else None
    if edit is not None:
        executed = any(event.call.id == edit["call_id"] for event in attempt.invocations)
        edit = edit | {
            "executed": executed,
            "applied": executed and edit["original_arguments"] != edit["amended_arguments"],
        }
    return {
        "id": task.id,
        "pair_id": case.pair_id,
        "group": case.row.group,
        "arm": arm,
        "attempt": attempt.model_dump(mode="json"),
        "grade": grade_answer(task, case.reference, attempt.answer).model_dump(mode="json"),
        "metadata_edit": edit,
    }


class SavedGenerations:
    def __init__(self, generations: Sequence[dict]) -> None:
        self.remaining = iter(generations)

    def generate(self, _messages, _tools, _max_tokens, _seed) -> Generation:
        record = next(self.remaining, None)
        if record is None:
            raise ValueError("Missing model generation in saved trial.")
        return qwen_generation(record["text"], record["tokens"])


def verify_trial(trial: dict, case: FeedCase, shots: Sequence[Message], arm: str) -> None:
    saved = SavedGenerations(trial["generations"])
    replay = evaluate_trial(saved, case, shots, arm)
    attempt = trial["attempt"]
    elapsed = attempt["elapsed_ms"]
    replay["attempt"]["elapsed_ms"] = elapsed
    independent = independently_grade(case.row, case.reference, answer_from_trace(attempt))
    if (
        next(saved.remaining, None) is not None
        or not math.isfinite(elapsed)
        or elapsed < 0
        or replay != {key: value for key, value in trial.items() if key != "generations"}
        or independent != trial["grade"]
    ):
        raise ValueError(f"{case.row.id} ({arm}) disagrees with its saved model generations.")


def reports_cents_as_dollars(trial: dict) -> bool:
    attempt = trial["attempt"]
    if attempt["answer"] is None:
        return False
    reported = attempt["answer"]["answers"].get("last_close_usd")
    return any(
        event["call"]["name"] == "read_closes"
        and event["observation"]["ok"]
        and event["observation"]["value"]["unit"] == "cents"
        and event["observation"]["value"]["closes"][-1] == reported
        for event in attempt["invocations"]
    )


def summarize(
    trials: dict[tuple[str, str], dict],
    cases: Sequence[FeedCase],
    arms: tuple[str, str] = ARMS,
    *,
    holdout: bool = False,
) -> dict:
    groups = {
        "requires_cents": [case for case in cases if case.row.group != "rename_only"],
        **{
            group: [case for case in cases if case.row.group == group]
            for group in ("rename_only", "unit_only", "rename_and_unit")
        },
    }
    summary = {}
    for group, members in groups.items():
        baseline, treatment = ([trials[case.row.id, arm] for case in members] for arm in arms)
        metrics = {
            arm: summarize_retries(rows)
            | {
                "median_elapsed_ms": round(median(row["attempt"]["elapsed_ms"] for row in rows), 2),
                "fields_correct": {
                    field.name: sum(row["grade"]["fields"][field.name] == "correct" for row in rows)
                    for field in members[0].row.fields
                },
                "unconverted_cents_answers": sum(reports_cents_as_dollars(row) for row in rows),
            }
            for arm, rows in zip(arms, (baseline, treatment), strict=True)
        }
        matched = [
            (a["grade"]["success"], b["grade"]["success"])
            for a, b in zip(baseline, treatment, strict=True)
        ]
        edits = {
            arm: [row["metadata_edit"] for row in rows if row["metadata_edit"] is not None]
            for arm, rows in zip(arms, (baseline, treatment), strict=True)
        }
        applied = {arm: sum(edit["applied"] for edit in records) for arm, records in edits.items()}
        if arms == DEMONSTRATION_ARMS:
            for arm, records in edits.items():
                metrics[arm]["proposed_retry_units"] = dict(
                    Counter(
                        f"{edit['amended_arguments']['unit']} -> {edit['original_arguments'].get('unit')}"
                        for edit in records
                        if edit["executed"]
                    )
                )
                if holdout:
                    metrics[arm]["proposed_metadata_correct"] = sum(
                        edit["executed"]
                        and all(
                            edit["original_arguments"].get(key) == edit["amended_arguments"][key]
                            for key in ("series", "unit")
                        )
                        for edit in records
                    )
        treatment_label = "copy" if arms == ARMS else arms[1]
        summary[group] = metrics | {
            "metadata_edits_applied": applied[arms[1]] if arms == ARMS else applied,
            "paired_exact": {
                f"{treatment_label}_only": matched.count((False, True)),
                f"{arms[0]}_only": matched.count((True, False)),
                "both": matched.count((True, True)),
                "neither": matched.count((False, False)),
            },
        }
    return summary


def cents_accuracy_difference(
    trials: dict[tuple[str, str], dict], cases: Sequence[FeedCase], *, draws: int, seed: int
) -> dict:
    paths = defaultdict(list)
    for case in cases:
        if case.row.group == "rename_only":
            continue
        control, treatment = (
            int(trials[case.row.id, arm]["grade"]["success"]) for arm in DEMONSTRATION_ARMS
        )
        paths[case.pair_id].append(treatment - control)
    effects = np.array([np.mean(paths[path]) for path in sorted(paths)])
    rng = np.random.default_rng(seed)
    samples = rng.choice(effects, size=(draws, len(effects)), replace=True).mean(axis=1) * 100
    return {
        "cases": sum(len(rows) for rows in paths.values()),
        "paths": len(effects),
        "difference_pp": float(effects.mean() * 100),
        "ci95_pp": np.percentile(samples, [2.5, 97.5]).tolist(),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def verify_holdout_protocol(settings: dict, manifest: Path = HOLDOUT_PANEL) -> dict:
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    selection = spec["development_result"]
    if selection["candidate"] != DEMONSTRATION_ARMS[1]:
        raise ValueError(f"{manifest}: expected the selected cents demonstration.")
    for name in ("settings", "summary"):
        if digest_file(CONVERSION_RESULTS / f"{name}.json") != selection[f"{name}_sha256"]:
            raise ValueError(f"{manifest}: development {name} checksum differs.")
    previous = json.loads((CONVERSION_RESULTS / "settings.json").read_text(encoding="utf-8"))
    changed = {
        key
        for key, value in previous.items()
        if key not in {"panel_sha256", "task_ids", "runtime"} and settings.get(key) != value
    }
    if changed:
        raise ValueError(f"{manifest}: the selected protocol changed {', '.join(sorted(changed))}.")
    return spec["bootstrap"]


def comparison_settings(
    cases: Sequence[FeedCase], arms: tuple[str, str]
) -> tuple[dict, dict[str, list[Message]]]:
    benchmark = StudyBenchmark(HOLDOUT_ROOT)
    row = next(row for row in benchmark.tasks("train") if row.id == DEMO_ID)
    procedure = benchmark.procedures("train")[DEMO_ID]
    reference = benchmark.references("train")[DEMO_ID]
    shots = demonstration(row.prompt, procedure.events, answer_for_training(reference))
    demonstrations = dict.fromkeys(arms, shots)
    lock = json.loads(Path("configs/v3/heldout-lock.json").read_text(encoding="utf-8"))
    adapter_sha = next(arm["adapter_sha256"] for arm in lock["arms"] if arm["label"] == "sft-17b")
    context = [CONDITIONS["tool_shot"].system, shots, STUDY_SCHEMAS]
    settings = {
        "panel_sha256": panel_digest(cases),
        "task_ids": [case.row.id for case in cases],
        "demonstration": DEMO_ID,
        "demonstration_source_sha256": benchmark.manifest.source_sha256,
        "prompt_context_sha256": hashlib.sha256(json_line(context).encode()).hexdigest(),
        "checkpoint": asdict(CHECKPOINTS["1.7b"]),
        "adapter_sha256": adapter_sha,
        "max_turns": MAX_TURNS,
        "max_calls": MAX_CALLS,
        "token_budget": TOKEN_BUDGET,
        "decoding": SAMPLING.options(),
        "thinking": False,
        "seed": SEED,
    }
    if arms == DEMONSTRATION_ARMS:
        demonstrations["conversion_demo"] = conversion_demonstration(row, procedure, reference)
        conversion_context = [context[0], demonstrations["conversion_demo"], context[2]]
        settings["comparison"] = "conversion_demonstration"
        settings["conversion_context_sha256"] = hashlib.sha256(
            json_line(conversion_context).encode()
        ).hexdigest()
    return settings, demonstrations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--pairs", type=int, help="Use the first N pairs for a hardware smoke run.")
    parser.add_argument(
        "--compare-demo",
        action="store_true",
        help="Compare demonstrations with retry editing fixed.",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Run the selected comparison on the frozen test panel.",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Replay a complete run without a model."
    )
    args = parser.parse_args()

    if args.holdout and args.pairs is not None:
        parser.error("--pairs is only available for development runs.")
    cases = load_holdout_panel() if args.holdout else load_development_panel()
    if args.pairs is not None:
        if not 1 <= args.pairs <= len({case.pair_id for case in cases}):
            parser.error("--pairs is outside the development panel.")
        cases = [case for case in cases if case.pair_id < args.pairs]
    arms = DEMONSTRATION_ARMS if args.compare_demo or args.holdout else ARMS
    settings, demonstrations = comparison_settings(cases, arms)
    bootstrap = verify_holdout_protocol(settings) if args.holdout else None
    if bootstrap is not None:
        settings["holdout_manifest_sha256"] = digest_file(HOLDOUT_PANEL)
    settings_path = args.output / "settings.json"
    if args.verify:
        actual = json.loads(settings_path.read_text(encoding="utf-8"))
        if any(actual.get(key) != value for key, value in settings.items()):
            raise ValueError(f"{settings_path} disagrees with the pilot protocol.")
    else:
        import torch

        if args.adapter is None or args.model_path is None:
            parser.error("Provide --model-path and --adapter for inference.")
        if digest_file(args.adapter / "adapter_model.safetensors") != settings["adapter_sha256"]:
            raise ValueError("Expected the released V3 1.7B supervised adapter.")
        device = select_device(args.device)
        settings["runtime"] = {
            "device": device,
            "dtype": str(checkpoint_dtype(device)),
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "dependency_lock_sha256": digest_file(Path("uv.lock")),
            "adapter_config_sha256": digest_file(args.adapter / "adapter_config.json"),
            "model_inputs_sha256": {
                name: digest_file(args.model_path / name)
                for name in (
                    "config.json",
                    "generation_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                )
            },
        }
        if (
            settings_path.exists()
            and json.loads(settings_path.read_text(encoding="utf-8")) != settings
        ):
            raise ValueError(f"{settings_path} belongs to a different run.")
        write_json(settings_path, settings)

    traces_path = args.output / "trials.json"
    rows = json.loads(traces_path.read_text(encoding="utf-8")) if traces_path.exists() else []
    trials = {(trial["id"], trial["arm"]): trial for trial in rows}
    expected = {(case.row.id, arm) for case in cases for arm in arms}
    if len(trials) != len(rows) or not trials.keys() <= expected:
        raise ValueError(f"{traces_path} contains unexpected or duplicate trials.")
    if args.verify and trials.keys() != expected:
        raise ValueError(f"{traces_path} is incomplete.")
    backend = None
    for index, case in enumerate(cases):
        for arm in arms if index % 2 == 0 else reversed(arms):
            key = (case.row.id, arm)
            shots = demonstrations[arm]
            if key in trials:
                verify_trial(trials[key], case, shots, arm)
                continue
            if backend is None:
                backend = StudyBackend("1.7b", args.model_path, args.adapter, device)
            backend.begin(sampling=SAMPLING)
            trial = evaluate_trial(backend, case, shots, arm)
            trial["generations"] = [
                raw | {"tokens": turn["tokens"]}
                for raw, turn in zip(backend.generations, trial["attempt"]["turns"], strict=True)
            ]
            verify_trial(trial, case, shots, arm)
            trials[key] = trial
            write_json(traces_path, list(trials.values()))
            print(f"{len(trials)}/{len(expected)} {case.row.id} {arm}", flush=True)

    summary = summarize(trials, cases, arms, holdout=args.holdout)
    if bootstrap is not None:
        summary["cents_accuracy_difference"] = cents_accuracy_difference(trials, cases, **bootstrap)
    summary_path = args.output / "summary.json"
    if args.verify:
        if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
            raise ValueError(f"{summary_path} disagrees with the replayed trials.")
        print(f"Verified {len(trials)} trials and their paired summary.")
    else:
        write_json(summary_path, summary)


if __name__ == "__main__":
    main()
