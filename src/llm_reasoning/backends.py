"""Model generation through local Transformers and vLLM's chat API."""

import threading
from collections.abc import Sequence
from pathlib import Path

import httpx

from .agent import MAX_CONTEXT_TOKENS, BackendError, Generation, Message, qwen_generation
from .dataset import digest_file
from .tools import ToolCall

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20


def select_device(requested: str) -> str:
    import torch

    supported = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return next(name for name in supported if supported[name])
    if not supported.get(requested, False):
        raise ValueError(f"Requested device unavailable: {requested}")
    return requested


def model_source(model_path: Path | None) -> tuple[str, dict]:
    if model_path is None:
        return MODEL_ID, {"revision": MODEL_REVISION}
    if not model_path.is_dir():
        raise ValueError(f"Model directory does not exist: {model_path}")
    return str(model_path), {"local_files_only": True}


def load_tokenizer(model_path: Path | None):
    from transformers import AutoTokenizer
    from trl.chat_template_utils import get_training_chat_template

    source, options = model_source(model_path)
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **options)
    patched = get_training_chat_template(tokenizer)
    if patched is not None:
        tokenizer.chat_template = patched
    return tokenizer


def load_model(model_path: Path | None, device: str, *, quantize: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    source, options = model_source(model_path)
    if model_path is not None and digest_file(model_path / "model.safetensors") != MODEL_SHA256:
        raise ValueError("Local weights do not match the pinned Qwen3 checkpoint SHA-256.")
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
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
        source,
        dtype=dtype,
        device_map={"": device},
        use_safetensors=True,
        trust_remote_code=False,
        **options,
    )


class TransformersBackend:
    def __init__(
        self,
        device: str = "auto",
        *,
        model_path: Path | None = None,
        adapter: Path | None = None,
        tokenizer=None,
        model=None,
    ) -> None:
        self.device = select_device(device)
        self.tokenizer = tokenizer or load_tokenizer(model_path)
        self.model = model if model is not None else load_model(model_path, self.device)
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()
        self._lock = threading.Lock()

    def generate(
        self,
        messages: Sequence[Message],
        tools: list[dict],
        max_tokens: int,
        seed: int,
    ) -> Generation:
        import torch

        encoded = self.tokenizer.apply_chat_template(
            list(messages),
            tools=tools or None,
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_tokens = encoded["input_ids"].shape[-1]
        if prompt_tokens + max_tokens > MAX_CONTEXT_TOKENS:
            raise BackendError("The conversation exceeds the configured context window.")
        with self._lock, torch.inference_mode():
            torch.manual_seed(seed)
            completion = self.model.generate(
                **encoded.to(self.device),
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                min_p=0.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = completion[0, prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return qwen_generation(text, len(new_tokens))


class VLLMBackend:
    def __init__(self, base_url: str, model: str, *, api_key: str | None = None) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=120.0,
        )

    def close(self) -> None:
        self._client.close()

    def generate(
        self,
        messages: Sequence[Message],
        tools: list[dict],
        max_tokens: int,
        seed: int,
    ) -> Generation:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        try:
            response = self._client.post("chat/completions", json=payload)
            response.raise_for_status()
            output = response.json()
            message = output["choices"][0]["message"]
            tokens = output["usage"]["completion_tokens"]
            if not isinstance(message, dict) or type(tokens) is not int:
                raise ValueError("Expected a chat message and integer completion token usage.")
            if not 0 <= tokens <= max_tokens:
                raise ValueError("Completion token usage is outside the requested budget.")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("Expected text or null chat message content.")
            tool_calls = message.get("tool_calls")
            if tool_calls is not None and not isinstance(tool_calls, list):
                raise ValueError("Expected a list of tool calls.")
            calls = tuple(
                ToolCall(
                    id=item["id"],
                    name=item["function"]["name"],
                    arguments=item["function"]["arguments"],
                )
                for item in tool_calls or []
            )
            return Generation(content=content or "", calls=calls, tokens=tokens)
        except httpx.HTTPStatusError as error:
            raise BackendError(f"vLLM returned HTTP {error.response.status_code}.") from error
        except (httpx.RequestError, IndexError, KeyError, TypeError, ValueError) as error:
            raise BackendError("vLLM did not return a usable chat completion.") from error
