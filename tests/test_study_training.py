import functools
import inspect
import json
import shutil
from pathlib import Path

import pytest

from llm_reasoning import training
from llm_reasoning.agent import messages_for
from llm_reasoning.study import grpo, models, train
from llm_reasoning.study.benchmark import StudyBenchmark
from llm_reasoning.study.calculators import STUDY_SCHEMAS
from llm_reasoning.study.environment import StudyEnvironment
from llm_reasoning.study.evaluate import CONDITIONS, feed_recovery
from llm_reasoning.study.rewards import invalid_calls, native_invalid_calls
from llm_reasoning.study.supervision import encode_supervision
from llm_reasoning.training import TrainingRun

pytestmark = pytest.mark.training


def _tiny_lm():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(93)
        return Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=4096,
                pad_token_id=0,
                bos_token_id=2,
                eos_token_id=3,
            )
        )


def _tiny_tokenizer():
    pytest.importorskip("trl")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    markers = [
        "[pad]",
        "[unk]",
        "[bos]",
        "[eos]",
        "[system]",
        "[user]",
        "[assistant]",
        "[tool]",
        "[inventory]",
        "[call]",
        "[answer]",
    ]
    backend = Tokenizer(WordLevel({token: i for i, token in enumerate(markers)}, unk_token="[unk]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[pad]",
        unk_token="[unk]",
        bos_token="[bos]",
        eos_token="[eos]",
        additional_special_tokens=markers[4:],
        model_max_length=4096,
    )
    tokenizer.chat_template = """
{%- if tools %}{{ "[inventory] " ~ (tools | tojson) ~ " " }}{% endif -%}
{%- for message in messages %}
{{ "[" ~ message.role ~ "] " }}
{%- if message.role == "assistant" %}
{% generation %}{% if message.tool_calls %}{{ "[call] " }}{% else %}{{ "[answer] " }}{% endif %}{{ message.content ~ " [eos] " }}{% endgeneration %}
{%- else %}{{ message.content ~ " [eos] " }}{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{ "[assistant] " }}{% endif %}
""".strip()
    return tokenizer


@pytest.mark.parametrize("trajectory", ["grounded", "final-mix"])
def test_supervision_masks_the_verified_prefix_for_final_only_examples(trajectory):
    benchmark = StudyBenchmark()
    tokenizer = _tiny_tokenizer()
    rows = train.training_rows(benchmark, 4)
    records = train.supervised_records(benchmark, rows, trajectory)
    if trajectory == "final-mix":
        original = train.supervised_records(benchmark, rows, "tools")
        assert [record["messages"] for record in records] == [
            record["messages"] for record in original
        ]
    encoded, totals = encode_supervision(records, tokenizer, 4096)
    assert totals["final_only_records"] == 8
    for example, tokens in zip(records, encoded, strict=True):
        expected = tokenizer.convert_tokens_to_ids("[answer]")
        labels = tokens["labels"]
        assert expected in labels
        call = tokenizer.convert_tokens_to_ids("[call]")
        assert (call in labels) is not example["final_only"]
        assert tokenizer.convert_tokens_to_ids("[tool]") not in labels
    with pytest.raises(ValueError, match="tokens, limit"):
        encode_supervision(records, tokenizer, 1)


def test_real_trainer_masks_prompts_updates_lora_and_reloads(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    tokenizer = _tiny_tokenizer()
    benchmark = StudyBenchmark()
    ordered = train.training_rows(benchmark, 1)
    records = train.supervised_records(benchmark, ordered, "tools")
    first = records[0]
    initial = ordered[0].public()
    prompt = messages_for(initial, True, system=CONDITIONS["tools"].system)
    inference = tokenizer.apply_chat_template(
        prompt,
        tools=STUDY_SCHEMAS,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    supervision = tokenizer.apply_chat_template(
        first["messages"],
        tools=STUDY_SCHEMAS,
        return_assistant_tokens_mask=True,
        tokenize=True,
    )
    assert supervision["input_ids"][: len(inference)] == inference
    assert not any(supervision["assistant_masks"][: len(inference)])

    settings = train.SFTSettings(
        examples_per_family=1,
        steps=2,
        save_steps=1,
        batch=1,
        accumulation=1,
        trajectory="tools",
        wandb=False,
    )
    monkeypatch.setattr(train, "_load_policy", lambda *_args: _tiny_lm())
    monkeypatch.setattr(train, "load_tokenizer", lambda _path: tokenizer)
    output = tmp_path / "fit"
    save = train._save_result
    final_logits = None

    def check_trainer(run, trainer, processing, metadata, **kwargs):
        nonlocal final_logits
        sample = trainer.train_dataset[0]
        ids = sample["input_ids"]
        labels = sample["labels"]
        for marker in ("[inventory]", "[user]", "[tool]"):
            marker_id = tokenizer.convert_tokens_to_ids(marker)
            assert any(
                token == marker_id and label == -100
                for token, label in zip(ids, labels, strict=True)
            )
        for marker in ("[call]", "[answer]"):
            marker_id = tokenizer.convert_tokens_to_ids(marker)
            assert any(
                token == marker_id and label == marker_id
                for token, label in zip(ids, labels, strict=True)
            )
        trainer.model.eval()
        with torch.no_grad():
            final_logits = trainer.model(torch.tensor([[2, 5, 6]])).logits.detach().clone()
        return save(run, trainer, processing, metadata, **kwargs)

    monkeypatch.setattr(train, "_save_result", check_trainer)
    result = train.train_sft(benchmark, TrainingRun(output, device="cpu"), settings)
    assert result["optimizer_steps"] == 2
    assert any(row.get("grad_norm", 0) > 0 for row in result["history"])
    tensors = load_file(output / "adapter/adapter_model.safetensors")
    assert any(
        name.endswith("lora_B.weight") and value.abs().max() > 0 for name, value in tensors.items()
    )
    stored = models.StudyBackend(
        "0.6b", adapter=output / "adapter", device="cpu", tokenizer=tokenizer, model=_tiny_lm()
    ).model
    with torch.no_grad():
        torch.testing.assert_close(stored(torch.tensor([[2, 5, 6]])).logits, final_logits)

    monkeypatch.setattr(training, "load_model", lambda _path, _device: _tiny_lm())
    monkeypatch.setattr(training, "load_tokenizer", lambda _path: tokenizer)
    merged = tmp_path / "merged"
    training.export_model(output / "adapter", merged, None)
    weights = load_file(merged / "model.safetensors")
    expected = stored.merge_and_unload(safe_merge=True).to(dtype=torch.bfloat16).state_dict()
    assert weights
    for name, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[name])
    assert (merged / "tokenizer.json").is_file()

    resumed = tmp_path / "resumed"
    resumed.mkdir()
    shutil.copyfile(output / "configuration.json", resumed / "configuration.json")
    checkpoint = output / "checkpoint-1"
    before_resume = final_logits
    result = train.train_sft(
        benchmark, TrainingRun(resumed, device="cpu", resume=checkpoint), settings
    )
    assert result["optimizer_steps"] == 2
    torch.testing.assert_close(final_logits, before_resume)


def test_resume_rejects_a_checkpoint_from_another_experiment(tmp_path):
    benchmark = StudyBenchmark()
    output = tmp_path / "intended"
    other = tmp_path / "other"
    settings = {"seed": 42, "wandb": False}
    task_ids = ["train-volatility-000"]
    train._run_settings(TrainingRun(output), "sft", settings, benchmark, None, task_ids)
    train._run_settings(
        TrainingRun(other), "sft", settings | {"seed": 77}, benchmark, None, task_ids
    )
    checkpoint = other / "checkpoint-1"
    checkpoint.mkdir()

    run = TrainingRun(output, resume=checkpoint)
    with pytest.raises(
        ValueError, match=r"other/configuration[.]json describes a different experiment"
    ):
        train._run_settings(run, "sft", settings, benchmark, None, task_ids)


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({"base_model_name_or_path": "other/model"}, "Unsupported adapter base model"),
        ({"revision": "main"}, "does not match the pinned revision"),
    ],
)
def test_model_export_rejects_incompatible_adapter_before_loading(
    tmp_path, monkeypatch, metadata, error
):
    pytest.importorskip("peft")
    config = json.loads(Path("adapters/sft/adapter_config.json").read_text())
    (tmp_path / "adapter_config.json").write_text(json.dumps(config | metadata))

    def should_not_load(*args):
        pytest.fail("An incompatible adapter must be rejected before loading weights.")

    monkeypatch.setattr(training, "load_model", should_not_load)
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match=error):
        training.export_model(tmp_path, output, None)
    assert not output.exists()


@pytest.mark.parametrize("stage", ["inference", "sft", "grpo"])
def test_study_rejects_a_mismatched_adapter_before_resolving_weights(tmp_path, monkeypatch, stage):
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    adapter = Path("adapters/sft")
    run = TrainingRun(tmp_path / "run", device="cpu")
    benchmark = StudyBenchmark()

    def unexpected_download(*args, **kwargs):
        pytest.fail("An incompatible adapter must be rejected before resolving weights.")

    for module in (models, train, grpo):
        monkeypatch.setattr(module, "checkpoint_dir", unexpected_download)

    with pytest.raises(ValueError, match=r"must match Qwen/Qwen3-1\.7B at revision"):
        if stage == "inference":
            models.StudyBackend("1.7b", adapter=adapter, device="cpu")
        elif stage == "sft":
            train.train_sft(benchmark, run, train.SFTSettings(), adapter, model_size="1.7b")
        else:
            grpo.train(benchmark, run, grpo.GRPOSettings(), adapter, model_size="1.7b")
    assert not run.output.exists()


def test_rollout_tool_contract_and_state_match_inference():
    pytest.importorskip("transformers")
    from transformers.utils import get_json_schema

    benchmark = StudyBenchmark()
    task = next(row.public() for row in benchmark.tasks("train") if row.id == "train-revision-000")
    plan = benchmark.procedures("train")[task.id]
    factory = functools.partial(StudyEnvironment, {task.id: task}, {task.id: plan})
    left, right = factory(), factory()
    left.reset(task.id)
    right.reset(task.id)
    expected = {tool["function"]["name"]: tool["function"]["parameters"] for tool in STUDY_SCHEMAS}
    methods = {
        name: method
        for name, method in inspect.getmembers(left, predicate=inspect.ismethod)
        if not name.startswith("_") and name != "reset"
    }
    assert methods.keys() == expected.keys()
    for name, method in methods.items():
        schema = get_json_schema(method)["function"]["parameters"]
        assert set(schema["required"]) == set(expected[name]["required"])
    inference = plan.episode(task)
    for event in plan.events:
        result = methods[event.call.name](**json.loads(event.call.arguments))
        assert result == inference.invoke(event.call).render()
    assert right.episode.invocations == []
    assert invalid_calls(left.episode.invocations) == 0
    assert feed_recovery(left.episode.invocations)["recovered"]
    call = plan.events[0].call
    overflow = methods[call.name](**json.loads(call.arguments))
    assert json.loads(overflow)["error"] == "tool_limit"
    messages = [{"role": "tool", "content": overflow}]
    assert native_invalid_calls(left.episode.invocations, messages) == 0
    assert native_invalid_calls(left.episode.invocations, messages, penalize_refusals=True) == 1
    left.reset(task.id)
    assert left.episode.invocations == right.episode.invocations == []


def test_hugging_face_reads_v2_public_splits_offline(tmp_path):
    datasets = pytest.importorskip("datasets")
    from pathlib import Path

    root = Path("data/v2").resolve()
    files = {split: str(root / f"{split}.jsonl") for split in ("train", "validation", "test")}
    splits = datasets.load_dataset("json", data_files=files, cache_dir=tmp_path)
    assert {split: len(rows) for split, rows in splits.items()} == {
        "train": 4000,
        "validation": 400,
        "test": 800,
    }
    assert len(splits["test"].filter(lambda row: row["distribution"] == "ood")) == 400
    assert "answers" not in splits["test"].column_names


def test_grpo_step_updates_lora_with_distinct_group_rewards(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import GRPOConfig, GRPOTrainer

    torch.set_num_threads(2)
    tokenizer = _tiny_tokenizer()
    policy = get_peft_model(
        _tiny_lm(),
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM"),
    )
    watched = next(parameter for name, parameter in policy.named_parameters() if "lora_B" in name)
    initial = watched.detach().clone()
    groups = []

    def score(prompts, completion_ids, **_kwargs):
        assert prompts == ["[user]"] * 2
        groups.append(completion_ids)
        # A fixed reward contrast ensures a reproducible optimizer check.
        return [0.0, 1.0]

    trainer = GRPOTrainer(
        model=policy,
        processing_class=tokenizer,
        args=GRPOConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            seed=81,
            max_steps=1,
            max_completion_length=6,
            num_generations=2,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            report_to=[],
            save_strategy="no",
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_list([{"prompt": "[user]"}]),
        reward_funcs=score,
    )
    trainer.train()
    assert len(groups) == 1
    assert groups[0][0] != groups[0][1]
    assert trainer.state.global_step == 1
    assert not torch.equal(watched, initial)
