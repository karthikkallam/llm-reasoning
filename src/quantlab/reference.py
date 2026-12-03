"""Reference calculations use a separate path from the analytical tools."""

from decimal import ROUND_HALF_UP, Decimal
from math import log, prod, sqrt
from statistics import NormalDist, mean, stdev

from scipy.stats import ttest_ind


def realized_volatility(prices: list[float], periods_per_year: int) -> float:
    changes = [log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
    return stdev(changes) * sqrt(periods_per_year)


def european_option(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
    kind: str,
) -> float:
    # Black–Scholes in forward units, then discount back to the trade date.
    discount = pow(2.718281828459045, -rate * years)
    forward = spot * pow(2.718281828459045, -dividend_yield * years) / discount
    diffusion = volatility * sqrt(years)
    up = (log(forward / strike) + 0.5 * diffusion**2) / diffusion
    down = up - diffusion
    cdf = NormalDist().cdf
    if kind == "put":
        return discount * (strike * cdf(-down) - forward * cdf(-up))
    return discount * (forward * cdf(up) - strike * cdf(down))


def annual_sharpe(returns: list[float], cash_return: float, periods_per_year: int) -> float:
    return sqrt(periods_per_year) * (mean(returns) - cash_return) / stdev(returns)


def causal_equity_return(returns: list[float], signals: list[float], cost_bps: float) -> float:
    previous = 0.0
    growth = []
    for index, change in enumerate(returns):
        position = signals[index - 1] if index > 0 else 0.0
        cost = (cost_bps / 10000) * abs(position - previous)
        growth.append(1 + position * change - cost)
        previous = position
    return prod(growth) - 1


def portfolio_hedge(
    positions: list[dict], hedge_price: float, hedge_multiplier: int, hedge_beta: float
) -> dict[str, int | float]:
    contracts_dollars = Decimal(str(hedge_price)) * hedge_multiplier * Decimal(str(hedge_beta))
    gross = Decimal(0)
    net_beta = Decimal(0)
    for leg in positions:
        dollars = Decimal(str(leg["price"])) * leg["quantity"] * leg["multiplier"]
        gross += abs(dollars)
        net_beta += dollars * Decimal(str(leg["beta"]))
    hedge = (-net_beta / contracts_dollars).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return {
        "gross_notional": float(gross),
        "beta_notional": float(net_beta),
        "hedge_contracts": int(hedge),
        "residual_beta_notional": float(net_beta + hedge * contracts_dollars),
    }


def welch_test(
    sample_a: list[float], sample_b: list[float], alpha: float
) -> dict[str, float | bool]:
    p_value = float(ttest_ind(sample_a, sample_b, equal_var=False).pvalue)
    return {"p_value": p_value, "reject_null": p_value < alpha}
