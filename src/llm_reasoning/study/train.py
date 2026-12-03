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
from ..backends import MODEL_ID, MODEL_REVISION, load_model, load_tokenizer
from ..dataset import digest_file, write_json
from ..training import TrainingRun, _serializable, _setup
from .benchmark import ROOT, StudyBenchmark, StudyRow
from .calculators import STUDY_SCHEMAS
from .evaluate import CONDITIONS, answer_for_training, demonstration

DATA_SEED = 91643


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
        tools = trajectory == "tools" or (
            trajectory == "mixed" and (index % 2 == 0 or row.family == "revision")
        )
        if row.family == "revision" and not tools:
            continue
        system = CONDITIONS["tools" if tools else "strong"].system
        messages = messages_for(row.public(), tools, system=system)
        answer = answer_for_training(references[row.id])
        trace = demonstration(row.prompt, procedures[row.id].events if tools else (), answer)
        examples.append(
            {
                "messages": [*messages, *trace[1:]],
                "tools": schemas if tools else "[]",
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
    return examples


def _load_policy(
    model_path: Path | None, device: str, initializer: Path | None, quantize: bool = False
):
    from peft import PeftConfig, PeftModel, prepare_model_for_kbit_training

    base = load_model(model_path, device, quantize=quantize)
    if quantize:
        base = prepare_model_for_kbit_training(base)
    if initializer is None:
        return base
    config = PeftConfig.from_pretrained(str(initializer))
    if config.base_model_name_or_path != MODEL_ID or config.revision != MODEL_REVISION:
        raise ValueError("The initialization adapter must match the pinned Qwen3-0.6B checkpoint.")
    return PeftModel.from_pretrained(base, str(initializer), is_trainable=True)


def _run_settings(
    run: TrainingRun,
    phase: str,
    settings: dict,
    benchmark: StudyBenchmark,
    initializer: Path | None,
    task_ids: list[str],
) -> dict:
    metadata = {
        "phase": phase,
        "settings": settings,
        "dataset_sha256": benchmark.fingerprint,
        "base_model": MODEL_ID,
        "base_revision": MODEL_REVISION,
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


def _save_result(
    run: TrainingRun, trainer, tokenizer, metadata: dict, *, device: str, runtime: float
) -> dict:
    import torch
    import wandb

    adapter = run.output / "adapter"
    for config in trainer.model.peft_config.values():
        config.base_model_name_or_path = MODEL_ID
        config.revision = MODEL_REVISION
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
    metadata = _run_settings(
        run,
        "sft",
        {**asdict(settings), "qlora": qlora},
        benchmark,
        initializer,
        [row.id for row in rows if settings.trajectory != "direct" or row.family != "revision"],
    )
    set_seed(settings.seed)
    tokenizer = load_tokenizer(run.model_path)
    model = _load_policy(run.model_path, device, initializer, qlora)
    records = supervised_records(benchmark, rows, settings.trajectory)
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
        assistant_only_loss=True,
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
    lora = (
        None
        if initializer
        else LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
    )
    trainer = SFTTrainer(
        model=model,
        args=arguments,
        train_dataset=Dataset.from_list(records),
        processing_class=tokenizer,
        peft_config=lora,
    )
    if len(trainer.train_dataset) != len(records):
        raise ValueError("At least one conversation has no usable assistant labels.")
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
    parser.add_argument("--trajectory", choices=("mixed", "direct", "tools"), default="mixed")
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.batch, args.accumulation, args.save_steps, args.examples_per_family) < 1:
        parser.error("Batch, accumulation, save interval and examples must be positive.")
    run = TrainingRun(args.output, args.model_path, args.device, resume=args.resume)
    settings = SFTSettings(
        examples_per_family=args.examples_per_family,
        seed=args.seed,
        batch=args.batch,
        accumulation=args.accumulation,
        steps=args.steps,
        save_steps=args.save_steps,
        learning_rate=args.learning_rate,
        trajectory=args.trajectory,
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
    )
    print(f"{result['optimizer_steps']} steps, adapter SHA-256 {result['adapter_sha256']}")


if __name__ == "__main__":
    main()
