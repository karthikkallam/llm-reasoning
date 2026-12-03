"""Typed tool dispatch and state shared by inference and training."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from . import analytics as math_tools
from .grading import load_json, submission_matches_task
from .schema import Answer, Contract, Scalar, Task

MAX_TOOL_ARGUMENT_BYTES = 24000
ObservationValue = Scalar | list[Scalar]


@dataclass(frozen=True)
class Tool:
    arguments: type[BaseModel]
    description: str
    calculate: Callable[[BaseModel], dict[str, ObservationValue]]


ANALYTICAL_TOOLS = {
    "calculate_volatility": Tool(
        math_tools.VolatilityArgs,
        "Annualized sample volatility of consecutive log price returns.",
        math_tools.calculate_volatility,
    ),
    "price_option": Tool(
        math_tools.OptionArgs,
        "Black–Scholes price per unit of a European call or put. Rates are decimals.",
        math_tools.price_option,
    ),
    "calculate_sharpe": Tool(
        math_tools.SharpeArgs,
        "Annualized Sharpe ratio from simple returns and fixed periodic cash return.",
        math_tools.calculate_sharpe,
    ),
    "run_backtest": Tool(
        math_tools.BacktestArgs,
        "Compound returns using one-period-lagged signals and costs in basis points.",
        math_tools.run_backtest,
    ),
    "analyze_exposure": Tool(
        math_tools.ExposureArgs,
        "Gross and signed beta-adjusted notionals, rounded hedge contracts, and residual beta.",
        math_tools.analyze_exposure,
    ),
    "test_hypothesis": Tool(
        math_tools.HypothesisArgs,
        "Two-sided Welch test for equality of means in two independent samples.",
        math_tools.test_hypothesis,
    ),
}

SUBMIT = "submit_answer"


def _prompt_schema(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()
    definitions = schema.get("$defs", {})

    def simplify(node: dict) -> dict:
        if "$ref" in node:
            return simplify(definitions[node["$ref"].rsplit("/", 1)[-1]])
        result = {key: node[key] for key in ("type", "enum", "required") if key in node}
        if "properties" in node:
            result["properties"] = {
                name: simplify(item) for name, item in node["properties"].items()
            }
        if "items" in node:
            result["items"] = simplify(node["items"])
        if "additionalProperties" in node:
            extra = node["additionalProperties"]
            result["additionalProperties"] = simplify(extra) if isinstance(extra, dict) else extra
        if "anyOf" in node:
            result["anyOf"] = [simplify(item) for item in node["anyOf"]]
        return result

    return simplify(schema)


def tool_schemas(registry: dict[str, Tool] | None = None) -> list[dict]:
    if registry is None:
        registry = ANALYTICAL_TOOLS
    specs = [(name, tool.description, tool.arguments) for name, tool in registry.items()]
    specs.append((SUBMIT, "Submit the requested answer fields and finish the task.", Answer))
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": _prompt_schema(arguments),
            },
        }
        for name, description, arguments in specs
    ]


class ToolCall(Contract):
    id: str
    name: str
    arguments: str

    def message(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


class Observation(Contract):
    ok: bool
    value: dict[str, ObservationValue] | None = None
    error: str | None = None
    message: str | None = None

    def render(self) -> str:
        return self.model_dump_json(exclude_none=True)


class Invocation(Contract):
    call: ToolCall
    observation: Observation


def _bad_arguments(error: ValidationError) -> Observation:
    issues = error.errors(include_url=False, include_context=False, include_input=False)
    message = ". ".join(
        f"{'.'.join(map(str, issue['loc'])) or 'arguments'}: {issue['msg']}" for issue in issues[:3]
    )
    return Observation(ok=False, error="invalid_arguments", message=message)


def calculate(
    name: str, arguments: object, *, registry: dict[str, Tool] | None = None
) -> Observation:
    if registry is None:
        registry = ANALYTICAL_TOOLS
    tool = registry.get(name)
    if tool is None:
        return Observation(ok=False, error="unknown_tool", message="Choose a listed tool.")
    try:
        return Observation(ok=True, value=tool.calculate(tool.arguments.model_validate(arguments)))
    except ValidationError as error:
        return _bad_arguments(error)
    except (ValueError, ArithmeticError) as error:
        return Observation(ok=False, error="undefined_result", message=str(error))


class Episode:
    def __init__(self, task: Task, max_calls: int) -> None:
        self.task = task
        self.max_calls = max_calls
        self.invocations: list[Invocation] = []
        self.submission: Answer | None = None

    def invoke(self, call: ToolCall) -> Observation:
        if self.submission is not None:
            return Observation(ok=False, error="closed", message="An answer was already accepted.")
        if len(self.invocations) >= self.max_calls:
            return Observation(
                ok=False, error="tool_limit", message="The tool budget is exhausted."
            )
        outcome = self._dispatch(call)
        self.invocations.append(Invocation(call=call, observation=outcome))
        return outcome

    def _dispatch(self, call: ToolCall) -> Observation:
        try:
            arguments = load_json(call.arguments, limit=MAX_TOOL_ARGUMENT_BYTES)
        except (ValueError, RecursionError):
            return Observation(ok=False, error="invalid_json", message="Send one JSON object.")
        if call.name != SUBMIT:
            return calculate(call.name, arguments)
        try:
            answer = Answer.model_validate(arguments)
        except ValidationError as error:
            return _bad_arguments(error)
        if not submission_matches_task(self.task, answer):
            return Observation(
                ok=False,
                error="invalid_submission",
                message="Include exactly the requested fields with their specified types.",
            )
        self.submission = answer
        return Observation(ok=True, value={"accepted": True})


def make_call(name: str, arguments: dict, identifier: str) -> ToolCall:
    return ToolCall(id=identifier, name=name, arguments=json.dumps(arguments, allow_nan=False))
