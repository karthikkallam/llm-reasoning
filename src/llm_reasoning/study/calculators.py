"""Calculators and a task-local quote feed for compositional problems."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError

from .. import analytics
from ..grading import load_json
from ..schema import Contract, Number, Task
from ..tools import (
    ANALYTICAL_TOOLS,
    MAX_TOOL_ARGUMENT_BYTES,
    SUBMIT,
    Episode,
    Observation,
    Tool,
    ToolCall,
    calculate,
    tool_schemas,
)

Positive = Annotated[Number, Field(gt=0)]
Probability = Annotated[Number, Field(ge=0, le=1)]
NonnegativeInteger = Annotated[int, Field(strict=True, ge=0)]


class RiskArgs(Contract):
    volatility: Positive
    annual_budget_usd: Positive
    cap_usd: Positive


def size_position(args: RiskArgs) -> dict:
    risk_size = args.annual_budget_usd / args.volatility
    return {
        "notional_usd": min(args.cap_usd, risk_size),
        "binding": "risk" if risk_size <= args.cap_usd else "cap",
    }


class ReplayArgs(analytics.BacktestArgs):
    lag: Literal[0, 1, 2]


def replay_returns(args: ReplayArgs) -> dict:
    net = analytics.strategy_path(args, args.lag)
    return {
        "period_returns": net.tolist(),
        "net_return": float(np.prod(1 + net) - 1),
    }


class StressArgs(Contract):
    beta_notional: Number
    hedge_contracts: analytics.Quantity
    beta_per_contract: Positive
    max_contracts: NonnegativeInteger
    market_move: analytics.Rate


def stress_hedge(args: StressArgs) -> dict:
    contracts = max(-args.max_contracts, min(args.max_contracts, args.hedge_contracts))
    residual = args.beta_notional + args.beta_per_contract * contracts
    return {"contracts": contracts, "residual": residual, "pnl": residual * args.market_move}


class CorrectionArgs(Contract):
    p_first: Probability
    p_second: Probability
    alpha: Annotated[Number, Field(gt=0, lt=1)]
    method: Literal["bonferroni", "holm"]


def adjust_p_values(args: CorrectionArgs) -> dict:
    pair = [("first", args.p_first), ("second", args.p_second)]
    if args.method == "bonferroni":
        return {name: value < args.alpha / 2 for name, value in pair}
    (first, low), (second, high) = sorted(pair, key=lambda entry: entry[1])
    return {first: low < args.alpha / 2, second: low < args.alpha / 2 and high < args.alpha}


class DispersionArgs(Contract):
    values: analytics.Sample
    clip_bps: Positive


def clipped_dispersion(args: DispersionArgs) -> dict:
    clip = args.clip_bps / 10000
    clipped = np.clip(args.values, -clip, clip)
    return {"sigma_bps": float(np.std(clipped, ddof=1) * 10000)}


class ReadArgs(Contract):
    series: Annotated[str, Field(min_length=1, max_length=48)]
    unit: Literal["usd", "cents"]


class QuoteFeed(Contract):
    original: ReadArgs
    replacement: ReadArgs
    closes_usd: analytics.Prices

    def read(self, args: ReadArgs) -> Observation:
        if args == self.replacement:
            values = (
                [round(price * 100) for price in self.closes_usd]
                if args.unit == "cents"
                else list(self.closes_usd)
            )
            return Observation(ok=True, value={"closes": values, "unit": args.unit})
        if args == self.original:
            renamed = args.series != self.replacement.series
            error = "series_moved" if renamed else "unit_required"
            return Observation(
                ok=False,
                error=error,
                value=self.replacement.model_dump(),
                message="Retry read_closes with the series and unit in value.",
            )
        return Observation(
            ok=False,
            error="unknown_request",
            message="Use the series and unit from the task or retry metadata.",
        )


def _no_catalog(_args: ReadArgs) -> dict:
    raise ValueError("There is no quote feed for this task.")


CALCULATORS = {
    **{name: tool for name, tool in ANALYTICAL_TOOLS.items() if name != "run_backtest"},
    "size_position": Tool(
        RiskArgs,
        "Size dollar notional from annual decimal volatility and an annual dollar risk budget, subject to a dollar cap.",
        size_position,
    ),
    "replay_returns": Tool(
        ReplayArgs,
        "Return decimal period returns and compounded return for a flat start, the given signal lag, and cost in bps per turnover unit.",
        replay_returns,
    ),
    "stress_hedge": Tool(
        StressArgs,
        "Clip signed hedge size to an absolute contract cap and compute residual beta dollars and P&L under a decimal market move.",
        stress_hedge,
    ),
    "adjust_p_values": Tool(
        CorrectionArgs,
        "Decide which of two p-values pass familywise Bonferroni or Holm correction under strict thresholds.",
        adjust_p_values,
    ),
    "clipped_dispersion": Tool(
        DispersionArgs,
        "Clip decimal returns symmetrically at the given bps and return sample standard deviation in bps.",
        clipped_dispersion,
    ),
    "read_closes": Tool(
        ReadArgs,
        "Read closing prices from the task's quote feed in usd or cents. Follow the returned retry metadata if the request is stale.",
        _no_catalog,
    ),
}


def dispatch(name: str, arguments: object, feed: QuoteFeed | None) -> Observation:
    if feed is not None and name == "read_closes":
        try:
            return feed.read(ReadArgs.model_validate(arguments))
        except ValidationError:
            return Observation(
                ok=False,
                error="invalid_arguments",
                message="Supply a series key and a unit of usd or cents.",
            )
    return calculate(name, arguments, registry=CALCULATORS)


class StudyEpisode(Episode):
    def __init__(self, task: Task, feed: QuoteFeed | None = None, max_calls: int = 3) -> None:
        super().__init__(task, max_calls)
        self.feed = feed

    def _dispatch(self, call: ToolCall) -> Observation:
        if call.name == SUBMIT:
            return super()._dispatch(call)
        try:
            arguments = load_json(call.arguments, limit=MAX_TOOL_ARGUMENT_BYTES)
        except (ValueError, RecursionError):
            return Observation(ok=False, error="invalid_json", message="Send one JSON object.")
        return dispatch(call.name, arguments, self.feed)


STUDY_SCHEMAS = tool_schemas(CALCULATORS)


def clipped_values(values: list[float], limit: float) -> list[float]:
    return [math.copysign(min(abs(value), limit), value) for value in values]
