"""Reproducible LoRA supervised training and grouped verifiable-reward training."""

import functools
import json
import math
import os
import platform
from dataclasses import dataclass
from pathlib import Path

from .agent import MAX_CALLS, messages_for, run_agent
from .backends import (
    MODEL_ID,
    MODEL_REVISION,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    TransformersBackend,
    load_model,
    load_tokenizer,
    select_device,
)
from .dataset import Benchmark, digest_file, write_json
from .grading import grade_answer
from .rollouts import ResearchEnvironment, reward_rollouts
from .schema import Answer, Split, TaskRow
from .tools import SUBMIT, tool_schemas


@dataclass(frozen=True)
class TrainingRun:
    output: Path
    model_path: Path | None = None
    device: str = "auto"
    pilot: bool = False
    resume: Path | None = None


def _setup(run: TrainingRun) -> str:
    import torch

    device = select_device(run.device)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    run.output.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_MODE"] = "offline"
    for name, value in {
        "WANDB_DIR": str(run.output.resolve()),
        "WANDB_CONFIG_DIR": str(run.output.resolve() / "wandb" / "config"),
        "WANDB_CACHE_DIR": str(run.output.resolve() / "wandb" / "cache"),
        "WANDB_DATA_DIR": str(run.output.resolve() / "wandb" / "data"),
        "WANDB_CONSOLE": "off",
        "WANDB_DISABLE_CODE": "true",
        "WANDB_SILENT": "true",
        "WANDB_PROJECT": "llm-reasoning",
    }.items():
        os.environ.setdefault(name, value)
    return device


def _configuration(path: Path) -> dict:
    import yaml

    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Invalid configuration file: {path}")
    return result


def _balanced(rows: list[TaskRow], per_family: int) -> list[TaskRow]:
    selected: dict[str, list[TaskRow]] = {}
    for row in rows:
        family = selected.setdefault(row.family, [])
        if len(family) < per_family:
            family.append(row)
    return [row for family in selected.values() for row in family]


def _conversations(benchmark: Benchmark, split: Split, pilot: bool):
    from datasets import Dataset

    rows = benchmark.tasks(split)
    references = benchmark.references(split)
    demos = benchmark.demonstrations(split)
    if pilot:
        rows = _balanced(rows, 2)
    schemas = json.dumps(tool_schemas(), ensure_ascii=False)
    examples = []
    for row in rows:
        demo = demos.get(row.id)
        messages = messages_for(row.public(), demo is not None)
        if demo is None:
            answer = Answer(
                answers={
                    key: round(value, 6) if type(value) is float else value
                    for key, value in references[row.id].answers.items()
                }
            )
            messages.append({"role": "assistant", "content": answer.model_dump_json()})
        else:
            for call in demo.invocations:
                messages.append(
                    {"role": "assistant", "content": "", "tool_calls": [call.call.message()]}
                )
                if call.call.name != SUBMIT:
                    messages.append(
                        {
                            "role": "tool",
                            "name": call.call.name,
                            "tool_call_id": call.call.id,
                            "content": call.observation.render(),
                        }
                    )
        examples.append(
            {
                "messages": messages,
                "tools": schemas if demo else "[]",
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
    return Dataset.from_list(examples)


def _validation(benchmark: Benchmark, run: TrainingRun, tokenizer, model, device: str) -> dict:
    rows = benchmark.tasks("validation")
    if run.pilot:
        rows = _balanced(rows, 1)
    answers = benchmark.references("validation")
    backend = TransformersBackend(device, tokenizer=tokenizer, model=model)
    grades = []
    calls = invalid = 0
    for row in rows:
        attempt = run_agent(backend, row.public(), tools_enabled=True)
        grades.append(grade_answer(row, answers[row.id], attempt.answer))
        calls += len(attempt.invocations)
        invalid += sum(not event.observation.ok for event in attempt.invocations)
    return {
        "validation_tasks": len(grades),
        "validation_successes": sum(grade.success for grade in grades),
        "validation_field_accuracy": sum(grade.field_accuracy for grade in grades) / len(grades),
        "validation_calls": calls,
        "validation_invalid_calls": invalid,
    }


def _serializable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serializable(item) for item in value]
    return value


def _save(
    trainer,
    tokenizer,
    benchmark: Benchmark,
    run: TrainingRun,
    device: str,
    settings: dict,
    stage: str,
    **details,
) -> dict:
    import torch
    import wandb

    adapter = run.output / "adapter"
    for config in trainer.model.peft_config.values():
        config.base_model_name_or_path = MODEL_ID
        config.revision = MODEL_REVISION
    trainer.model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    if trainer.model.generation_config is not None:
        trainer.model.generation_config.save_pretrained(adapter)
    summary = {
        "stage": stage,
        "pilot": run.pilot,
        "settings": settings,
        "device": device,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "dataset_sha256": benchmark.fingerprint,
        "base_model": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
        "optimizer_steps": trainer.state.global_step,
        "history": _serializable(trainer.state.log_history),
        **details,
    }
    write_json(run.output / "training.json", summary)
    summary.update(_validation(benchmark, run, tokenizer, trainer.model, device))
    write_json(run.output / "training.json", summary)
    if wandb.run is not None:
        wandb.run.summary.update(
            {key: value for key, value in summary.items() if key.startswith("validation_")}
        )
        wandb.finish()
    return summary


def train_sft(
    benchmark: Benchmark,
    run: TrainingRun,
    config_path: Path,
    *,
    qlora: bool = False,
) -> dict:
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    settings = _configuration(config_path)
    device = _setup(run)
    set_seed(settings["seed"])
    tokenizer = load_tokenizer(run.model_path)
    model = load_model(run.model_path, device, quantize=qlora)
    if qlora:
        model = prepare_model_for_kbit_training(model)
    train = _conversations(benchmark, "train", run.pilot)
    validation = _conversations(benchmark, "validation", run.pilot)
    arguments = SFTConfig(
        output_dir=str(run.output),
        seed=settings["seed"],
        data_seed=settings["seed"],
        num_train_epochs=settings["num_train_epochs"],
        max_steps=2 if run.pilot else -1,
        learning_rate=settings["learning_rate"],
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=2 if run.pilot else settings["gradient_accumulation_steps"],
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=settings["max_length"],
        assistant_only_loss=True,
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=2 if run.pilot else settings["save_steps"],
        save_total_limit=2,
        logging_steps=1 if run.pilot else 5,
        logging_first_step=True,
        disable_tqdm=True,
        report_to=["wandb"],
        run_name="sft-pilot" if run.pilot else "sft",
    )
    lora = LoraConfig(
        r=settings["lora_rank"],
        lora_alpha=settings["lora_alpha"],
        lora_dropout=settings["lora_dropout"],
        target_modules=settings["lora_targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=arguments,
        train_dataset=train,
        eval_dataset=validation,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train(resume_from_checkpoint=str(run.resume) if run.resume else None)
    return _save(
        trainer,
        tokenizer,
        benchmark,
        run,
        device,
        settings,
        "sft",
        qlora=qlora,
        train_examples=len(train),
        validation_examples=len(validation),
    )


def train_grpo(benchmark: Benchmark, run: TrainingRun, config_path: Path, adapter: Path) -> dict:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    settings = _configuration(config_path)
    device = _setup(run)
    set_seed(settings["seed"])
    tokenizer = load_tokenizer(run.model_path)
    policy = PeftModel.from_pretrained(
        load_model(run.model_path, device), str(adapter), is_trainable=True
    )
    rows = benchmark.tasks("train")
    if run.pilot:
        rows = _balanced(rows, 2)
    tasks = {row.id: row.public() for row in rows}
    gold = benchmark.references("train")
    train = Dataset.from_list(
        [{"task_id": task.id, "prompt": messages_for(task, True)} for task in tasks.values()]
    )

    def verified_reward(completions, environments, **_kwargs) -> list[float]:
        return reward_rollouts(completions, environments, gold)

    arguments = GRPOConfig(
        output_dir=str(run.output),
        seed=settings["seed"],
        data_seed=settings["seed"],
        max_steps=2 if run.pilot else settings["max_steps"],
        learning_rate=settings["learning_rate"],
        num_generations=settings["num_generations"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=settings["num_generations"],
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=settings["max_completion_length"],
        max_tool_calling_iterations=MAX_CALLS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        chat_template_kwargs={"enable_thinking": False},
        remove_unused_columns=False,
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        use_vllm=False,
        beta=0.0,
        save_strategy="steps",
        save_steps=2 if run.pilot else settings["save_steps"],
        logging_steps=1,
        disable_tqdm=True,
        report_to=["wandb"],
        run_name="grpo-pilot" if run.pilot else "grpo",
    )
    trainer = GRPOTrainer(
        model=policy,
        args=arguments,
        train_dataset=train,
        processing_class=tokenizer,
        environment_factory=functools.partial(ResearchEnvironment, tasks),
        reward_funcs=verified_reward,
    )
    trainer.train(resume_from_checkpoint=str(run.resume) if run.resume else None)
    return _save(
        trainer,
        tokenizer,
        benchmark,
        run,
        device,
        settings,
        "grpo",
        sft_adapter_sha256=digest_file(adapter / "adapter_model.safetensors"),
    )


def export_model(adapter: Path, output: Path, model_path: Path | None) -> None:
    import torch
    from peft import PeftConfig, PeftModel

    from .study.models import CHECKPOINTS, checkpoint_dir, load_checkpoint_weights

    # Merge on CPU in float32 and store bf16, which vLLM can load on Linux CPU or CUDA.
    config = PeftConfig.from_pretrained(str(adapter))
    size = next(
        (
            key
            for key, checkpoint in CHECKPOINTS.items()
            if checkpoint.model == config.base_model_name_or_path
        ),
        None,
    )
    if size is None:
        raise ValueError(f"Unsupported adapter base model: {config.base_model_name_or_path!r}.")
    checkpoint = CHECKPOINTS[size]
    if config.revision != checkpoint.revision:
        raise ValueError(f"Adapter does not match the pinned revision for {checkpoint.model}.")
    if size == "0.6b":
        base = load_model(model_path, "cpu")
    else:
        model_path = checkpoint_dir(size, model_path)
        base = load_checkpoint_weights(model_path, "cpu")
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload(safe_merge=True)
    model.to(dtype=torch.bfloat16).save_pretrained(output, safe_serialization=True)
    load_tokenizer(model_path).save_pretrained(output)
