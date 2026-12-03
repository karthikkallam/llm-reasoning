"""Translate the V2 calculator contract to TRL's stateful tool interface."""

from typing import Any, Literal

from ..schema import Task
from ..tools import make_call
from .benchmark import Procedure


class StudyEnvironment:
    def __init__(self, tasks: dict[str, Task], procedures: dict[str, Procedure]) -> None:
        self._tasks = tasks
        self._procedures = procedures
        self._episode = None

    @property
    def episode(self):
        if self._episode is None:
            raise RuntimeError("The rollout must reset its environment first.")
        return self._episode

    def reset(self, task_id: str, **_kwargs) -> None:
        self._episode = self._procedures[task_id].episode(self._tasks[task_id])

    def _call(self, name: str, **arguments) -> str:
        episode = self.episode
        call = make_call(name, arguments, f"rollout-{len(episode.invocations)}")
        return episode.invoke(call).render()

    def calculate_volatility(self, prices: list[float], periods_per_year: int) -> str:
        """Annualize sample volatility of log price returns.

        Args:
            prices: Positive closes in chronological order.
            periods_per_year: Number of sampling periods in a year.
        """
        return self._call("calculate_volatility", prices=prices, periods_per_year=periods_per_year)

    def price_option(
        self,
        spot: float,
        strike: float,
        years: float,
        rate: float,
        volatility: float,
        dividend_yield: float,
        kind: Literal["call", "put"],
    ) -> str:
        """Price a European option with continuous dividends.

        Args:
            spot: Underlying spot price.
            strike: Option strike price.
            years: Time to maturity in years.
            rate: Continuous risk-free rate as a decimal.
            volatility: Annual volatility as a decimal.
            dividend_yield: Continuous dividend yield as a decimal.
            kind: Option right, call or put.
        """
        return self._call(
            "price_option",
            spot=spot,
            strike=strike,
            years=years,
            rate=rate,
            volatility=volatility,
            dividend_yield=dividend_yield,
            kind=kind,
        )

    def calculate_sharpe(
        self,
        returns: list[float],
        cash_return: float,
        periods_per_year: int,
    ) -> str:
        """Compute annualized Sharpe from net periodic returns.

        Args:
            returns: Decimal simple returns.
            cash_return: Decimal cash return per period.
            periods_per_year: Number of periods in a year.
        """
        return self._call(
            "calculate_sharpe",
            returns=returns,
            cash_return=cash_return,
            periods_per_year=periods_per_year,
        )

    def analyze_exposure(
        self,
        positions: list[dict[str, Any]],
        hedge_price: float,
        hedge_multiplier: int,
        hedge_beta: float,
    ) -> str:
        """Compute signed beta exposure and the nearest unconstrained hedge.

        Args:
            positions: Legs with quantity, price, multiplier, and beta.
            hedge_price: Hedge price in dollars per unit.
            hedge_multiplier: Units per contract.
            hedge_beta: Beta of the hedge instrument.
        """
        return self._call(
            "analyze_exposure",
            positions=positions,
            hedge_price=hedge_price,
            hedge_multiplier=hedge_multiplier,
            hedge_beta=hedge_beta,
        )

    def test_hypothesis(self, sample_a: list[float], sample_b: list[float], alpha: float) -> str:
        """Perform a two-sided Welch test of the two sample means.

        Args:
            sample_a: Independent observations from the first sample.
            sample_b: Independent observations from the second sample.
            alpha: Individual-test significance threshold.
        """
        return self._call("test_hypothesis", sample_a=sample_a, sample_b=sample_b, alpha=alpha)

    def size_position(self, volatility: float, annual_budget_usd: float, cap_usd: float) -> str:
        """Size a position under annual dollar risk and capital limits.

        Args:
            volatility: Annual volatility as a decimal.
            annual_budget_usd: Annual dollar standard deviation limit.
            cap_usd: Maximum dollar notional.
        """
        return self._call(
            "size_position",
            volatility=volatility,
            annual_budget_usd=annual_budget_usd,
            cap_usd=cap_usd,
        )

    def replay_returns(
        self,
        returns: list[float],
        signals: list[float],
        cost_bps: float,
        lag: Literal[0, 1, 2],
    ) -> str:
        """Replay positions and return net periodic and compounded returns.

        Args:
            returns: Decimal simple market returns.
            signals: Signed signal for each period.
            cost_bps: One-way cost in bps per unit of turnover.
            lag: Number of periods by which to delay signals.
        """
        return self._call(
            "replay_returns", returns=returns, signals=signals, cost_bps=cost_bps, lag=lag
        )

    def stress_hedge(
        self,
        beta_notional: float,
        hedge_contracts: int,
        beta_per_contract: float,
        max_contracts: int,
        market_move: float,
    ) -> str:
        """Apply the hedge cap and calculate the residual and stressed P&L.

        Args:
            beta_notional: Initial signed beta notional in dollars.
            hedge_contracts: Unconstrained signed hedge order.
            beta_per_contract: Beta-adjusted dollar exposure per hedge contract.
            max_contracts: Absolute contract cap.
            market_move: Decimal market shock.
        """
        return self._call(
            "stress_hedge",
            beta_notional=beta_notional,
            hedge_contracts=hedge_contracts,
            beta_per_contract=beta_per_contract,
            max_contracts=max_contracts,
            market_move=market_move,
        )

    def adjust_p_values(
        self,
        p_first: float,
        p_second: float,
        alpha: float,
        method: Literal["bonferroni", "holm"],
    ) -> str:
        """Test two p-values under a familywise correction.

        Args:
            p_first: Raw p-value for the first test.
            p_second: Raw p-value for the second test.
            alpha: Familywise significance level.
            method: Bonferroni or Holm in lowercase.
        """
        return self._call(
            "adjust_p_values", p_first=p_first, p_second=p_second, alpha=alpha, method=method
        )

    def clipped_dispersion(self, values: list[float], clip_bps: float) -> str:
        """Clip both tails and return sample standard deviation in bps.

        Args:
            values: Decimal returns.
            clip_bps: Symmetric clipping threshold in basis points.
        """
        return self._call("clipped_dispersion", values=values, clip_bps=clip_bps)

    def read_closes(self, series: str, unit: Literal["usd", "cents"]) -> str:
        """Read closing prices and follow any returned retry metadata.

        Args:
            series: Feed key from the task or retry metadata.
            unit: usd or cents, as specified by the feed.
        """
        return self._call("read_closes", series=series, unit=unit)

    def submit_answer(self, answers: dict[str, Any]) -> str:
        """Submit only the requested answer fields.

        Args:
            answers: Object of field names and values.
        """
        return self._call("submit_answer", answers=answers)
