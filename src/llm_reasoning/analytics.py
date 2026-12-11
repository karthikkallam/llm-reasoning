"""Financial calculations exposed as small, bounded analytical tools."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StrictInt, model_validator
from scipy.special import ndtr, stdtr

from .schema import Contract

Price = Annotated[float, Field(gt=0, le=1e9, strict=True, allow_inf_nan=False)]
Rate = Annotated[float, Field(ge=-1, le=1, strict=True, allow_inf_nan=False)]
PeriodCount = Annotated[StrictInt, Field(ge=1, le=100000)]
Prices = Annotated[tuple[Price, ...], Field(min_length=3, max_length=256)]
Returns = Annotated[tuple[Rate, ...], Field(min_length=2, max_length=256)]
Signals = Annotated[tuple[Rate, ...], Field(min_length=2, max_length=256)]
BasisPoints = Annotated[float, Field(ge=0, le=1000, strict=True, allow_inf_nan=False)]
Multiplier = Annotated[StrictInt, Field(ge=1, le=100000)]
Beta = Annotated[float, Field(ge=-20, le=20, strict=True, allow_inf_nan=False)]
PositiveBeta = Annotated[float, Field(ge=0.01, le=20, strict=True, allow_inf_nan=False)]
Quantity = Annotated[StrictInt, Field(ge=-1000000, le=1000000)]
SampleValue = Annotated[float, Field(ge=-1e6, le=1e6, strict=True, allow_inf_nan=False)]
Sample = Annotated[tuple[SampleValue, ...], Field(min_length=2, max_length=256)]


class VolatilityArgs(Contract):
    prices: Prices
    periods_per_year: PeriodCount


def calculate_volatility(args: VolatilityArgs) -> dict[str, float]:
    log_returns = np.diff(np.log(args.prices))
    return {"volatility": float(log_returns.std(ddof=1) * np.sqrt(args.periods_per_year))}


class OptionArgs(Contract):
    spot: Price
    strike: Price
    years: Annotated[float, Field(ge=1e-6, le=30, strict=True, allow_inf_nan=False)]
    rate: Rate
    volatility: Annotated[float, Field(ge=1e-6, le=10, strict=True, allow_inf_nan=False)]
    dividend_yield: Rate
    kind: Literal["call", "put"]


def price_option(args: OptionArgs) -> dict[str, float]:
    root_variance = args.volatility * math.sqrt(args.years)
    d1 = (
        math.log(args.spot / args.strike) + (args.rate - args.dividend_yield) * args.years
    ) / root_variance + root_variance / 2
    d2 = d1 - root_variance
    spot_pv = args.spot * math.exp(-args.dividend_yield * args.years)
    strike_pv = args.strike * math.exp(-args.rate * args.years)
    if args.kind == "call":
        price = spot_pv * ndtr(d1) - strike_pv * ndtr(d2)
    else:
        price = strike_pv * ndtr(-d2) - spot_pv * ndtr(-d1)
    return {"model_price": max(0.0, float(price))}


class SharpeArgs(Contract):
    returns: Returns
    cash_return: Rate
    periods_per_year: PeriodCount


def calculate_sharpe(args: SharpeArgs) -> dict[str, float]:
    excess = np.asarray(args.returns) - args.cash_return
    if np.ptp(excess) == 0:
        raise ValueError("Sharpe ratio is undefined for constant excess returns.")
    return {"sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(args.periods_per_year))}


class BacktestArgs(Contract):
    returns: Returns
    signals: Signals
    cost_bps: BasisPoints

    @model_validator(mode="after")
    def aligned_series(self) -> "BacktestArgs":
        if len(self.returns) != len(self.signals):
            raise ValueError("Returns and signals must have the same length.")
        return self


def strategy_path(args: BacktestArgs, lag: int) -> np.ndarray:
    positions = np.r_[np.zeros(lag), args.signals][: len(args.returns)]
    turnover = np.abs(np.diff(positions, prepend=0.0))
    net = positions * np.asarray(args.returns) - (args.cost_bps / 10000) * turnover
    if (net < -1).any():
        raise ValueError("The inputs imply a loss greater than capital in one period.")
    return net


def run_backtest(args: BacktestArgs) -> dict[str, float]:
    return {"net_return": float(np.prod(1 + strategy_path(args, lag=1)) - 1)}


class Position(Contract):
    quantity: Quantity
    price: Price
    multiplier: Multiplier
    beta: Beta


class ExposureArgs(Contract):
    positions: Annotated[tuple[Position, ...], Field(min_length=1, max_length=32)]
    hedge_price: Annotated[float, Field(ge=0.01, le=1e9, strict=True, allow_inf_nan=False)]
    hedge_multiplier: Multiplier
    hedge_beta: PositiveBeta


def analyze_exposure(args: ExposureArgs) -> dict[str, int | float]:
    notionals = [leg.quantity * leg.price * leg.multiplier for leg in args.positions]
    signed_beta = math.fsum(
        notional * leg.beta for notional, leg in zip(notionals, args.positions, strict=True)
    )
    per_contract = args.hedge_price * args.hedge_multiplier * args.hedge_beta
    raw = -signed_beta / per_contract
    contracts = int(math.copysign(math.floor(abs(raw) + 0.5), raw))
    return {
        "gross_notional": math.fsum(abs(notional) for notional in notionals),
        "beta_notional": signed_beta,
        "hedge_contracts": contracts,
        "residual_beta_notional": math.fsum((signed_beta, contracts * per_contract)),
    }


class HypothesisArgs(Contract):
    sample_a: Sample
    sample_b: Sample
    alpha: Annotated[float, Field(gt=0, lt=1, strict=True, allow_inf_nan=False)]


def test_hypothesis(args: HypothesisArgs) -> dict[str, float | bool]:
    a = np.asarray(args.sample_a)
    b = np.asarray(args.sample_b)
    a_term = a.var(ddof=1) / len(a)
    b_term = b.var(ddof=1) / len(b)
    variance = a_term + b_term
    if variance == 0:
        raise ValueError("Welch's test requires nonzero variance in at least one sample.")
    statistic = (a.mean() - b.mean()) / np.sqrt(variance)
    denominator = a_term**2 / (len(a) - 1) + b_term**2 / (len(b) - 1)
    if denominator >= np.finfo(float).tiny:
        df = variance**2 / denominator
    else:
        # Normalize the variance terms before squaring when the denominator underflows.
        a_weight, b_weight = a_term / variance, b_term / variance
        df = 1 / (a_weight**2 / (len(a) - 1) + b_weight**2 / (len(b) - 1))
    p_value = float(2 * stdtr(df, -abs(statistic)))
    return {"p_value": p_value, "reject_null": p_value < args.alpha}
