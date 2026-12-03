"""A bounded agent loop that only sees a public task."""

import hashlib
import re
import time
from collections.abc import Sequence
from typing import Literal, Protocol

from .grading import load_json, parse_answer
from .schema import Answer, Contract, Task
from .tools import Episode, Invocation, ToolCall, make_call, tool_schemas

MAX_TURNS = 4
MAX_CALLS = 3
MAX_GENERATED_TOKENS = 512
MAX_CONTEXT_TOKENS = 4096
Message = dict

SYSTEM = (
    "Solve the quantitative research task. Return exactly one JSON object of the form "
    '{"answers": {"requested_field": value}}. Use the exact field names and requested units. '
    "Use JSON numbers or booleans where requested and omit prose and Markdown."
)
TOOL_GUIDANCE = (
    " Tools are optional. You may call up to three tools in total. Use tool results as data, "
    "and finish with a JSON answer or submit_answer."
)
TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)


class Generation(Contract):
    content: str = ""
    calls: tuple[ToolCall, ...] = ()
    tokens: int


class Backend(Protocol):
    def generate(
        self, messages: Sequence[Message], tools: list[dict], max_tokens: int, seed: int
    ) -> Generation: ...


class BackendError(RuntimeError):
    """A model server or model runtime failed before returning a usable generation."""


class Turn(Contract):
    content: str
    tokens: int
    calls: tuple[ToolCall, ...]


class Attempt(Contract):
    answer: Answer | None = None
    turns: tuple[Turn, ...]
    invocations: tuple[Invocation, ...]
    stop: Literal["final", "submitted", "token_limit", "tool_limit", "turn_limit"]
    generated_tokens: int
    elapsed_ms: float


def messages_for(
    task: Task, tools_enabled: bool, shots: Sequence[Message] = (), *, system: str = SYSTEM
) -> list[Message]:
    instruction = system + (TOOL_GUIDANCE if tools_enabled else "")
    return [
        {"role": "system", "content": instruction},
        *shots,
        {"role": "user", "content": task.prompt},
    ]


def task_seed(task_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - MAX_TURNS)


def qwen_generation(text: str, tokens: int) -> Generation:
    calls = []
    for index, match in enumerate(TOOL_BLOCK.finditer(text)):
        identifier = f"qwen-{index}"
        try:
            payload = load_json(match.group(1), limit=24000)
            if (
                not isinstance(payload, dict)
                or set(payload) != {"name", "arguments"}
                or not isinstance(payload["name"], str)
                or not isinstance(payload["arguments"], dict)
            ):
                raise ValueError("Expected a tool name and an arguments object.")
            calls.append(make_call(payload["name"], payload["arguments"], identifier))
        except (ValueError, RecursionError):
            calls.append(ToolCall(id=identifier, name="", arguments=""))
    content = TOOL_BLOCK.sub("", text).strip()
    if "<tool_call>" in content or "</tool_call>" in content:
        calls.append(ToolCall(id="qwen-incomplete", name="", arguments=""))
    return Generation(content=content, calls=tuple(calls), tokens=tokens)


def run_agent(
    backend: Backend,
    task: Task,
    *,
    tools_enabled: bool = False,
    shots: Sequence[Message] = (),
    seed: int = 42,
    system: str = SYSTEM,
    episode: Episode | None = None,
    schemas: list[dict] | None = None,
    token_budget: int = MAX_GENERATED_TOKENS,
) -> Attempt:
    messages = messages_for(task, tools_enabled, shots, system=system)
    tools = (tool_schemas() if schemas is None else schemas) if tools_enabled else []
    if episode is None:
        episode = Episode(task, MAX_CALLS)
    started = time.perf_counter()
    turns = []
    consumed = 0
    seed = task_seed(task.id, seed)

    def finish(stop: str, answer: Answer | None = None) -> Attempt:
        return Attempt(
            answer=answer,
            turns=tuple(turns),
            invocations=tuple(episode.invocations),
            stop=stop,
            generated_tokens=consumed,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    for index in range(MAX_TURNS if tools_enabled else 1):
        remaining = token_budget - consumed
        generated = backend.generate(messages, tools, remaining, seed + index)
        if not 0 <= generated.tokens <= remaining:
            raise BackendError("Backend returned token usage outside the requested budget.")
        consumed += generated.tokens
        # Use one call ID in both the transcript and the invocation log.
        calls = tuple(
            call.model_copy(update={"id": f"call-{index}-{offset}"})
            for offset, call in enumerate(generated.calls)
        )
        turns.append(Turn(content=generated.content, tokens=generated.tokens, calls=calls))
        if not calls or not tools_enabled:
            try:
                answer = parse_answer(generated.content) if not calls else None
            except (ValueError, RecursionError):
                answer = None
            stop = "token_limit" if answer is None and consumed == token_budget else "final"
            return finish(stop, answer)
        messages.append(
            {
                "role": "assistant",
                "content": generated.content,
                "tool_calls": [call.message() for call in calls],
            }
        )
        for call in calls:
            if len(episode.invocations) == episode.max_calls:
                return finish("tool_limit")
            observation = episode.invoke(call)
            if episode.submission is not None:
                return finish("submitted", episode.submission)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": observation.render(),
                }
            )
        if consumed == token_budget:
            return finish("token_limit")
    return finish("turn_limit")
