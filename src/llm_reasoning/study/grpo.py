"""Run GRPO from a supervised adapter with per-rollout calculator state."""

import argparse
import functools
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..agent import messages_for
from ..backends import load_tokenizer
from ..grading import grade_answer, grade_text
from ..training import TrainingRun, _setup
from .benchmark import ROOT, StudyBenchmark
from .environment import StudyEnvironment
from .evaluate import CONDITIONS, plan_from_events
from .probe import SETTINGS
from .rewards import invalid_calls, reward
from .trace import call_metrics
from .train import _load_policy, _run_settings, _save_result, training_by_id, training_rows


@dataclass(frozen=True)
class GRPOSettings:
    steps: int = 16
    rollouts: int = 4
    seed: int = 42
    save_steps: int = 8
    completion_tokens: int = 640
    learning_rate: float = 2e-5
    beta: float = 0.0
    sampling: str = "default"
    curriculum: bool = False
    semantic: bool = False


def ordered_tasks(benchmark: StudyBenchmark, procedures: dict, settings: GRPOSettings):
    # Select the same multiset for treatments at a given step count.
    per_family = (settings.steps + 7) // 8
    rows = training_rows(benchmark, per_family)
    rng = np.random.default_rng(64312)
    rng.shuffle(rows)
    rows = rows[: settings.steps]
    if settings.curriculum:
        rows.sort(key=lambda row: len(procedures[row.id].events))
    return rows


def train(
    benchmark: StudyBenchmark,
    run: TrainingRun,
    settings: GRPOSettings,
    initializer: Path,
    *,
    task_ids: list[str] | None = None,
) -> dict:
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    device = _setup(run)
    procedures = benchmark.procedures("train")
    if task_ids is None:
        rows = ordered_tasks(benchmark, procedures, settings)
    else:
        rows = training_by_id(benchmark, task_ids)
        if settings.curriculum:
            rows.sort(key=lambda row: len(procedures[row.id].events))
    task_ids = [row.id for row in rows]
    sampling = SETTINGS[settings.sampling]
    metadata = _run_settings(
        run,
        "grpo",
        {**asdict(settings), "sampling_options": asdict(sampling)},
        benchmark,
        initializer,
        task_ids,
    )
    set_seed(settings.seed)
    tokenizer = load_tokenizer(run.model_path)
    policy = _load_policy(run.model_path, device, initializer)
    tasks = {row.id: row.public() for row in rows}
    refs = benchmark.references("train")
    procedures = {task_id: procedures[task_id] for task_id in tasks}
    plans = {
        task_id: plan_from_events(procedure.events) for task_id, procedure in procedures.items()
    }
    dataset = Dataset.from_list(
        [
            {
                "task_id": task.id,
                "prompt": messages_for(task, True, system=CONDITIONS["tools"].system),
            }
            for task in tasks.values()
        ]
    )

    def verified_reward(completions, environments, trainer_state, **_kwargs):
        values = []
        traces = []
        tasks_in_batch = []
        for completion, environment in zip(completions, environments, strict=True):
            episode = environment.episode
            task_id = episode.task.id
            tasks_in_batch.append(task_id)
            if episode.submission is not None:
                grade = grade_answer(episode.task, refs[task_id], episode.submission)
            else:
                final = completion[-1] if completion else {}
                text = (
                    final.get("content")
                    if final.get("role") == "assistant" and not final.get("tool_calls")
                    else ""
                )
                grade = grade_text(episode.task, refs[task_id], text or "")
            invalid = invalid_calls(episode.invocations) + sum(
                message.get("role") == "tool"
                and str(message.get("content", "")).startswith("{'error':")
                for message in completion
            )
            semantic = call_metrics(plans[task_id], episode.invocations)
            grade_only = reward(grade, invalid)
            shaped = reward(grade, invalid, semantic)
            values.append(shaped if settings.semantic else grade_only)
            traces.append(
                {
                    "id": task_id,
                    "completion": completion,
                    "invocations": [event.model_dump(mode="json") for event in episode.invocations],
                    "grade": grade.model_dump(mode="json"),
                    "semantic": semantic,
                    "reward_grade": grade_only,
                    "reward_semantic": shaped,
                }
            )
        if len(set(tasks_in_batch)) != 1 or len(tasks_in_batch) != settings.rollouts:
            raise RuntimeError("Expected one complete group of rollouts from the same task.")
        line = {
            "step": trainer_state.global_step + 1,
            "rewards": values,
            "reward_variance": statistics.pvariance(values),
            "rollouts": traces,
        }
        with (run.output / "rollouts.jsonl").open("a") as log:
            log.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
        return values

    config = GRPOConfig(
        output_dir=str(run.output),
        seed=settings.seed,
        data_seed=settings.seed,
        max_steps=settings.steps,
        learning_rate=settings.learning_rate,
        num_generations=settings.rollouts,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=settings.rollouts,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=settings.completion_tokens,
        max_tool_calling_iterations=3,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        top_k=sampling.top_k,
        chat_template_kwargs={"enable_thinking": False},
        remove_unused_columns=False,
        shuffle_dataset=False,
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        torch_empty_cache_steps=1 if device == "mps" else None,
        use_vllm=False,
        beta=settings.beta,
        save_strategy="steps",
        save_steps=settings.save_steps,
        logging_steps=1,
        disable_tqdm=True,
        report_to=["wandb"],
        run_name=run.output.name,
    )
    trainer = GRPOTrainer(
        model=policy,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        environment_factory=functools.partial(StudyEnvironment, tasks, procedures),
        reward_funcs=verified_reward,
    )
    if settings.beta:
        for name, parameter in policy.named_parameters():
            if ".default." in name:
                reference = policy.get_parameter(name.replace(".default.", ".ref."))
                if reference.requires_grad or not torch.equal(reference, parameter):
                    raise RuntimeError(
                        "KL reference differs from the frozen supervised initialization."
                    )
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(run.resume) if run.resume else None)
    return _save_result(
        run,
        trainer,
        tokenizer,
        metadata,
        device=device,
        runtime=time.perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--initializer", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--task-list", type=Path, help="Reuse the train IDs from another run configuration"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rollouts", type=int, choices=(4, 8), default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=8)
    parser.add_argument("--completion-tokens", type=int, default=640)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--sampling", choices=SETTINGS, default="default")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    args = parser.parse_args()
    if not (
        args.steps > 0 and args.save_steps > 0 and args.completion_tokens > 0 and args.beta >= 0
    ):
        parser.error(
            "Steps, save interval and completion budget must be positive. Beta must be nonnegative."
        )
    run = TrainingRun(args.output, args.model_path, args.device, resume=args.resume)
    settings = GRPOSettings(
        steps=args.steps,
        rollouts=args.rollouts,
        seed=args.seed,
        save_steps=args.save_steps,
        completion_tokens=args.completion_tokens,
        learning_rate=args.learning_rate,
        beta=args.beta,
        sampling=args.sampling,
        curriculum=args.curriculum,
        semantic=args.semantic,
    )
    result = train(
        StudyBenchmark(args.benchmark),
        run,
        settings,
        args.initializer,
        task_ids=json.loads(args.task_list.read_text())["task_ids"] if args.task_list else None,
    )
    print(f"{result['optimizer_steps']} steps, adapter SHA-256 {result['adapter_sha256']}")


if __name__ == "__main__":
    main()
