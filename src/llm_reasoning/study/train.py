"""Train and resume versioned LoRA experiments using training data only."""

import argparse
import json
import platform
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..agent import messages_for
from ..backends import load_model, load_tokenizer
from ..dataset import digest_file, write_json
from ..training import TrainingRun, _serializable, _setup
from .benchmark import ROOT, StudyBenchmark, StudyRow
from .calculators import STUDY_SCHEMAS
from .evaluate import CONDITIONS, answer_for_training, demonstration
from .models import CHECKPOINTS, checkpoint_dir, load_checkpoint_weights
from .supervision import annotate_calls, encode_supervision, rounded_target

DATA_SEED = 91643
FINAL_ONLY_MIXES = ("grounded", "final-mix")
TRAJECTORIES = ("mixed", "direct", "tools", *FINAL_ONLY_MIXES)
LORA_PROFILES = ("query-value", "all-linear")


@dataclass(frozen=True)
class SFTSettings:
    examples_per_family: int = 40
    seed: int = 42
    batch: int = 1
    accumulation: int = 2
    steps: int = -1
    save_steps: int = 10
    learning_rate: float = 8e-5
    max_length: int = 4096
    trajectory: str = "mixed"
    lora_profile: str = "query-value"
    checkpointing: bool = True
    wandb: bool = True


def training_rows(benchmark: StudyBenchmark, per_family: int) -> list[StudyRow]:
    groups = defaultdict(list)
    for row in benchmark.tasks("train"):
        groups[row.family].append(row)
    rng = np.random.default_rng(DATA_SEED)
    selected = []
    for family in sorted(groups):
        rows = groups[family]
        if not 1 <= per_family <= len(rows):
            raise ValueError("Requested training example count is outside the benchmark.")
        indices = rng.choice(len(rows), per_family, replace=False)
        selected.extend(rows[index] for index in indices)
    return selected


def training_by_id(benchmark: StudyBenchmark, task_ids: list[str]) -> list[StudyRow]:
    by_id = {row.id: row for row in benchmark.tasks("train")}
    if (
        not task_ids
        or len(set(task_ids)) != len(task_ids)
        or any(key not in by_id for key in task_ids)
    ):
        raise ValueError("The task list must contain distinct training IDs from the frozen corpus.")
    return [by_id[key] for key in task_ids]


def supervised_records(
    benchmark: StudyBenchmark, rows: list[StudyRow], trajectory: str
) -> list[dict]:
    references = benchmark.references("train")
    procedures = benchmark.procedures("train")
    schemas = json.dumps(STUDY_SCHEMAS, ensure_ascii=False)
    examples = []
    for index, row in enumerate(rows):
        tools = trajectory in ("tools", *FINAL_ONLY_MIXES) or (
            trajectory == "mixed" and (index % 2 == 0 or row.family == "revision")
        )
        if row.family == "revision" and not tools:
            continue
        system = CONDITIONS["tools" if tools else "strong"].system
        messages = messages_for(row.public(), tools, system=system)
        reference = references[row.id]
        answer = (
            rounded_target(row, reference)
            if trajectory == "grounded"
            else answer_for_training(reference)
        )
        events = procedures[row.id].events if tools else ()
        trace = demonstration(row.prompt, events, answer)
        example = {
            "id": row.id,
            "messages": messages,
            "tools": schemas if tools else "[]",
            "chat_template_kwargs": {"enable_thinking": False},
            "final_only": trajectory in FINAL_ONLY_MIXES and index % 4 == 3,
        }
        if trajectory == "grounded":
            annotate_calls(trace, events)
        messages.extend(trace[1:])
        examples.append(example)
    return examples


def _load_policy(
    model_path: Path | None,
    device: str,
    initializer: Path | None,
    quantize: bool = False,
    model_size: str = "0.6b",
):
    from peft import PeftConfig, PeftModel, prepare_model_for_kbit_training

    checkpoint = CHECKPOINTS[model_size]
    if initializer is not None:
        config = PeftConfig.from_pretrained(str(initializer))
        if (
            config.base_model_name_or_path != checkpoint.model
            or config.revision != checkpoint.revision
        ):
            raise ValueError(
                f"The initialization adapter must match {checkpoint.model} at its pinned revision."
            )
    if model_size == "0.6b":
        base = load_model(model_path, device, quantize=quantize)
    else:
        base = load_checkpoint_weights(model_path, device, quantize=quantize)
    if quantize:
        base = prepare_model_for_kbit_training(base)
    if initializer is None:
        return base
    return PeftModel.from_pretrained(base, str(initializer), is_trainable=True)


def _run_settings(
    run: TrainingRun,
    phase: str,
    settings: dict,
    benchmark: StudyBenchmark,
    initializer: Path | None,
    task_ids: list[str],
    *,
    model_size: str = "0.6b",
) -> dict:
    checkpoint = CHECKPOINTS[model_size]
    metadata = {
        "phase": phase,
        "settings": settings,
        "dataset_sha256": benchmark.fingerprint,
        "base_model": checkpoint.model,
        "base_revision": checkpoint.revision,
        "initial_adapter_sha256": digest_file(initializer / "adapter_model.safetensors")
        if initializer
        else None,
        "task_ids": task_ids,
    }
    path = run.output / "configuration.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if phase == "sft":
            stored["settings"].setdefault("wandb", True)
        if stored != metadata:
            raise ValueError(f"{path} describes a different experiment.")
        if run.resume is None:
            raise ValueError(
                "Use --resume with an existing checkpoint or a fresh output directory."
            )
    elif run.resume is not None:
        raise ValueError("Resumption requires the original run configuration.")
    write_json(path, metadata)
    return metadata


def pin_adapter(model, metadata: dict) -> None:
    for config in model.peft_config.values():
        config.base_model_name_or_path = metadata["base_model"]
        config.revision = metadata["base_revision"]


def _save_result(
    run: TrainingRun, trainer, tokenizer, metadata: dict, *, device: str, runtime: float
) -> dict:
    import torch
    import wandb

    adapter = run.output / "adapter"
    pin_adapter(trainer.model, metadata)
    trainer.model.save_pretrained(adapter, safe_serialization=True, selected_adapters=["default"])
    tokenizer.save_pretrained(adapter)
    summary = {
        **metadata,
        "device": device,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "optimizer_steps": trainer.state.global_step,
        "wall_seconds_this_invocation": runtime,
        "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
        "history": _serializable(trainer.state.log_history),
    }
    write_json(run.output / "training.json", summary)
    if wandb.run is not None:
        wandb.finish()
    return summary


def train_sft(
    benchmark: StudyBenchmark,
    run: TrainingRun,
    settings: SFTSettings,
    initializer: Path | None = None,
    *,
    qlora: bool = False,
    task_ids: list[str] | None = None,
    model_size: str = "0.6b",
) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    device = _setup(run)
    rows = (
        training_rows(benchmark, settings.examples_per_family)
        if task_ids is None
        else training_by_id(benchmark, task_ids)
    )
    run_settings = {**asdict(settings), "qlora": qlora}
    if settings.lora_profile == "query-value":
        del run_settings["lora_profile"]
    model_path = (
        run.model_path if model_size == "0.6b" else checkpoint_dir(model_size, run.model_path)
    )
    tokenizer = load_tokenizer(model_path)
    examples = supervised_records(benchmark, rows, settings.trajectory)
    verified_labels = settings.trajectory in FINAL_ONLY_MIXES or model_size != "0.6b"
    if verified_labels:
        examples, totals = encode_supervision(examples, tokenizer, settings.max_length)
        run_settings["supervision"] = totals
    metadata = _run_settings(
        run,
        "sft",
        run_settings,
        benchmark,
        initializer,
        [row.id for row in rows if settings.trajectory != "direct" or row.family != "revision"],
        model_size=model_size,
    )
    set_seed(settings.seed)
    model = _load_policy(model_path, device, initializer, qlora, model_size)
    dataset = Dataset.from_list(examples)
    del examples
    arguments = SFTConfig(
        output_dir=str(run.output),
        seed=settings.seed,
        data_seed=DATA_SEED,
        num_train_epochs=1,
        max_steps=settings.steps,
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.batch,
        gradient_accumulation_steps=settings.accumulation,
        activation_checkpointing=settings.checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=settings.max_length,
        assistant_only_loss=not verified_labels,
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        torch_empty_cache_steps=1 if device == "mps" else None,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=settings.save_steps,
        logging_steps=1,
        disable_tqdm=True,
        report_to=["wandb"] if settings.wandb else [],
        run_name=run.output.name,
    )
    wide_lora = settings.lora_profile == "all-linear"
    rank = 16 if wide_lora else 8
    lora = (
        None
        if initializer
        else LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            lora_dropout=0.05,
            target_modules="all-linear" if wide_lora else ["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
    )
    trainer = SFTTrainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora,
    )
    if len(trainer.train_dataset) != len(dataset):
        raise ValueError("At least one conversation has no usable assistant labels.")
    pin_adapter(trainer.model, metadata)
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
    parser.add_argument("--model", choices=CHECKPOINTS, default="0.6b")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--initializer", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--task-list", type=Path, help="Reuse the train IDs from another run configuration"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--examples-per-family", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--trajectory", choices=TRAJECTORIES, default="mixed")
    parser.add_argument("--lora-profile", choices=LORA_PROFILES, default="query-value")
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if (
        min(
            args.batch,
            args.accumulation,
            args.save_steps,
            args.examples_per_family,
            args.max_length,
        )
        < 1
    ):
        parser.error(
            "Batch, accumulation, save interval, examples and sequence length must be positive."
        )
    run = TrainingRun(args.output, args.model_path, args.device, resume=args.resume)
    settings = SFTSettings(
        examples_per_family=args.examples_per_family,
        seed=args.seed,
        batch=args.batch,
        accumulation=args.accumulation,
        steps=args.steps,
        save_steps=args.save_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        trajectory=args.trajectory,
        lora_profile=args.lora_profile,
        checkpointing=args.checkpointing,
        wandb=args.wandb,
    )
    result = train_sft(
        StudyBenchmark(args.benchmark),
        run,
        settings,
        args.initializer,
        qlora=args.qlora,
        task_ids=json.loads(args.task_list.read_text())["task_ids"] if args.task_list else None,
        model_size=args.model,
    )
    print(f"{result['optimizer_steps']} steps, adapter SHA-256 {result['adapter_sha256']}")


if __name__ == "__main__":
    main()
