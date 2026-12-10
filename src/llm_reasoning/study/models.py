"""Pinned Qwen checkpoints and matched decoding for the study."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..agent import MAX_CALLS, BackendError, Generation, Message, qwen_generation
from ..backends import MODEL_ID, MODEL_REVISION, MODEL_SHA256, select_device
from ..dataset import digest_file
from ..schema import Task

CONTEXT_TOKENS = 8192


@dataclass(frozen=True)
class Checkpoint:
    model: str
    revision: str
    files: dict[str, str]


CHECKPOINTS = {
    "0.6b": Checkpoint(MODEL_ID, MODEL_REVISION, {"model.safetensors": MODEL_SHA256}),
    "1.7b": Checkpoint(
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        {
            "model-00001-of-00002.safetensors": (
                "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"
            ),
            "model-00002-of-00002.safetensors": (
                "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"
            ),
        },
    ),
    "4b": Checkpoint(
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        {
            "model-00001-of-00003.safetensors": (
                "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223"
            ),
            "model-00002-of-00003.safetensors": (
                "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5"
            ),
            "model-00003-of-00003.safetensors": (
                "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1"
            ),
        },
    ),
}


def verify_adapter_checkpoint(adapter: Path | None, size: str) -> None:
    if adapter is None:
        return
    from peft import PeftConfig

    checkpoint = CHECKPOINTS[size]
    config = PeftConfig.from_pretrained(str(adapter))
    if config.base_model_name_or_path != checkpoint.model or config.revision != checkpoint.revision:
        raise ValueError(
            f"Adapter at {adapter} must match {checkpoint.model} at revision {checkpoint.revision}."
        )


def checkpoint_dir(size: str, local: Path | None) -> Path:
    checkpoint = CHECKPOINTS[size]
    if local is None:
        from huggingface_hub import snapshot_download

        local = Path(
            snapshot_download(
                checkpoint.model,
                revision=checkpoint.revision,
                allow_patterns=[
                    *checkpoint.files,
                    "model.safetensors.index.json",
                    "config.json",
                    "generation_config.json",
                    "tokenizer*.json",
                    "merges.txt",
                    "vocab.json",
                ],
                token=False,
            )
        )
    for filename, sha in checkpoint.files.items():
        if digest_file(local / filename) != sha:
            raise ValueError(f"Unexpected SHA-256 for {local / filename}.")
    return local


def checkpoint_dtype(device: str):
    import torch

    if device == "cpu":
        return torch.float32
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def load_checkpoint_weights(path: Path, device: str, *, quantize: bool = False):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = checkpoint_dtype(device)
    options = {}
    if quantize:
        if device != "cuda":
            raise ValueError("The QLoRA profile requires a compatible CUDA device.")
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    return AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        device_map={"": device},
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=True,
        **options,
    )


def answer_schema(task: Task) -> dict:
    field_types = {"number": "number", "integer": "integer", "boolean": "boolean"}
    shape = {}
    for field in task.fields:
        if field.kind == "category":
            shape[field.name] = {"type": "string", "enum": list(field.choices)}
        else:
            shape[field.name] = {"type": field_types[field.kind]}
    return {
        "type": "object",
        "properties": {
            "answers": {
                "type": "object",
                "properties": shape,
                "required": list(shape),
                "additionalProperties": False,
            }
        },
        "required": ["answers"],
        "additionalProperties": False,
    }


def qwen_grammar_tokens(tokenizer):
    """Adapt Qwen's byte-level tokenizer to the format enforcer's public core."""
    from lmformatenforcer import TokenEnforcerTokenizerData

    special = set(tokenizer.all_special_ids)
    ids = sorted(set(tokenizer.get_vocab().values()) - special)
    fragments = tokenizer.batch_decode([[i] for i in ids], clean_up_tokenization_spaces=False)
    tokens = [
        (token, fragment, False)
        for token, fragment in zip(ids, fragments, strict=True)
        if fragment and "\ufffd" not in fragment
    ]

    def decode(sequence):
        return tokenizer.decode(sequence, clean_up_tokenization_spaces=False)

    return TokenEnforcerTokenizerData(tokens, decode, tokenizer.eos_token_id, False, len(tokenizer))


def answer_text(text: str, thinking: bool) -> str:
    if thinking and "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip()
    if thinking and text.lstrip().startswith("<think>"):
        return ""
    return text


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20

    def options(self) -> dict:
        if self.temperature == 0:
            return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        return {
            "do_sample": True,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": 0.0,
        }


DEFAULT_SAMPLING = Sampling()


class StudyBackend:
    def __init__(
        self,
        size: str,
        model_path: Path | None = None,
        adapter: Path | None = None,
        device: str = "auto",
        *,
        tokenizer=None,
        model=None,
        weight_int8: bool = False,
    ) -> None:
        import torch

        from ..backends import load_tokenizer

        self.device = select_device(device)
        if weight_int8 and self.device != "cpu":
            raise ValueError("Dynamic INT8 runs on CPU. Choose --device cpu.")
        verify_adapter_checkpoint(adapter, size)
        if self.device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 6))
        self.dtype = checkpoint_dtype(self.device)
        if tokenizer is None or model is None:
            model_path = checkpoint_dir(size, model_path)
        self.tokenizer = tokenizer if tokenizer is not None else load_tokenizer(model_path)
        self.model = (
            model if model is not None else load_checkpoint_weights(model_path, self.device)
        )
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self.precision = str(self.dtype)
        if weight_int8:
            if adapter is not None:
                self.model = self.model.merge_and_unload(safe_merge=True)
            engines = [
                name for name in torch.backends.quantized.supported_engines if name != "none"
            ]
            if not engines:
                raise ValueError("This PyTorch build has no quantized CPU engine.")
            engine = torch.backends.quantized.engine
            if engine == "none":
                engine = engines[0]
                torch.backends.quantized.engine = engine
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model,
                {torch.nn.Linear},
                dtype=torch.qint8,
                inplace=True,
            )
            if not any(
                isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
                for layer in self.model.modules()
            ):
                raise ValueError("No linear layers were quantized.")
            self.precision = f"dynamic_int8_{engine}"
        self._lock = threading.Lock()
        self._grammar_tokenizer = None
        self.begin()

    def begin(
        self,
        *,
        thinking: bool = False,
        sampling: Sampling = DEFAULT_SAMPLING,
        constrained_task: Task | None = None,
        constrain_after_calls: bool = False,
    ) -> None:
        self.thinking = thinking
        self.sampling = sampling
        self.generations: list[dict] = []
        self.prefix_allowed = None
        self.constrain_after_calls = constrain_after_calls
        if constrained_task is not None:
            from lmformatenforcer import JsonSchemaParser, TokenEnforcer

            if self._grammar_tokenizer is None:
                self._grammar_tokenizer = qwen_grammar_tokens(self.tokenizer)
            enforcer = TokenEnforcer(
                self._grammar_tokenizer, JsonSchemaParser(answer_schema(constrained_task))
            )

            def allowed_tokens(_batch, prefix):
                return enforcer.get_allowed_tokens(prefix.tolist()).allowed_tokens

            self.prefix_allowed = allowed_tokens

    def generate(
        self, messages: Sequence[Message], tools: list[dict], max_tokens: int, seed: int
    ) -> Generation:
        import torch

        encoded = self.tokenizer.apply_chat_template(
            list(messages),
            tools=tools or None,
            enable_thinking=self.thinking,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_tokens = encoded["input_ids"].shape[-1]
        if prompt_tokens + max_tokens > CONTEXT_TOKENS:
            raise BackendError("The conversation exceeds the study context budget.")
        prefix_allowed = self.prefix_allowed
        if self.constrain_after_calls:
            responses = 0
            for message in reversed(messages):
                if message["role"] == "user":
                    break
                responses += message["role"] == "tool"
            if responses < MAX_CALLS:
                prefix_allowed = None
        with self._lock, torch.inference_mode():
            torch.manual_seed(seed)
            completion = self.model.generate(
                **encoded.to(self.device),
                max_new_tokens=max_tokens,
                prefix_allowed_tokens_fn=prefix_allowed,
                pad_token_id=self.tokenizer.pad_token_id,
                **self.sampling.options(),
            )
        new_tokens = completion[0, prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        self.generations.append({"text": text, "prompt_tokens": prompt_tokens})
        return qwen_generation(answer_text(text, self.thinking), len(new_tokens))
