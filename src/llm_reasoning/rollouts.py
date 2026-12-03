"""Adapt the shared analytical tools to TRL's stateful rollout interface."""

from typing import Any

from .agent import MAX_CALLS
from .grading import grade_answer, grade_text
from .schema import Task
from .tools import Episode, make_call


class ResearchEnvironment:
    def __init__(self, tasks: dict[str, Task]) -> None:
        self._tasks = tasks
        self._episode: Episode | None = None
        self._invalid = 0

    def reset(self, task_id: str, **_kwargs) -> None:
        self._episode = Episode(self._tasks[task_id], MAX_CALLS)
        self._invalid = 0

    def _invoke(self, name: str, **arguments) -> str:
        if self._episode is None:
            raise RuntimeError("TRL must reset each environment before its rollout.")
        already_finished = self._episode.submission is not None
        call = make_call(name, arguments, f"rollout-{len(self._episode.invocations)}")
        outcome = self._episode.invoke(call)
        if not outcome.ok and not already_finished:
            self._invalid += 1
        return outcome.render()

    def calculate_volatility(self, prices: list[float], periods_per_year: int) -> str:
        """Calculate annualized sample volatility of log price returns.

        Args:
            prices: Consecutive positive closing prices, oldest first.
            periods_per_year: Number of intervals of this length in a year.
        """
        return self._invoke(
            "calculate_volatility", prices=prices, periods_per_year=periods_per_year
        )

    def price_option(
        self,
        spot: float,
        strike: float,
        years: float,
        rate: float,
        volatility: float,
        dividend_yield: float,
        kind: str,
    ) -> str:
        """Price a European option with continuous dividends.

        Args:
            spot: Current underlying price.
            strike: Option strike.
            years: Time to maturity in years.
            rate: Continuously compounded risk-free rate as a decimal.
            volatility: Annual volatility as a decimal.
            dividend_yield: Continuous dividend yield as a decimal.
            kind: Either call or put.
        """
        return self._invoke(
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
        """Calculate annualized Sharpe using the sample standard deviation.

        Args:
            returns: Decimal simple returns.
            cash_return: Fixed decimal cash return per period.
            periods_per_year: Number of periods in a year.
        """
        return self._invoke(
            "calculate_sharpe",
            returns=returns,
            cash_return=cash_return,
            periods_per_year=periods_per_year,
        )

    def run_backtest(self, returns: list[float], signals: list[float], cost_bps: float) -> str:
        """Compound a causal strategy that starts flat and trades lagged signals.

        Args:
            returns: Decimal simple returns by period.
            signals: Signals published at the end of each corresponding period.
            cost_bps: Cost in basis points per unit absolute turnover.
        """
        return self._invoke("run_backtest", returns=returns, signals=signals, cost_bps=cost_bps)

    def analyze_exposure(
        self,
        positions: list[dict[str, Any]],
        hedge_price: float,
        hedge_multiplier: int,
        hedge_beta: float,
    ) -> str:
        """Calculate beta exposure, rounded hedge contracts, and residual beta exposure.

        Args:
            positions: Legs with quantity, price, multiplier, and beta fields.
            hedge_price: Hedge instrument price in dollars per unit.
            hedge_multiplier: Units per hedge contract.
            hedge_beta: Beta of the hedge instrument.
        """
        return self._invoke(
            "analyze_exposure",
            positions=positions,
            hedge_price=hedge_price,
            hedge_multiplier=hedge_multiplier,
            hedge_beta=hedge_beta,
        )

    def test_hypothesis(self, sample_a: list[float], sample_b: list[float], alpha: float) -> str:
        """Run a two-sided Welch test for equality of two independent sample means.

        Args:
            sample_a: Independent observations in sample A.
            sample_b: Independent observations in sample B.
            alpha: Rejection threshold for the p-value.
        """
        return self._invoke("test_hypothesis", sample_a=sample_a, sample_b=sample_b, alpha=alpha)

    def submit_answer(self, answers: dict[str, Any]) -> str:
        """Submit the requested answer fields and finish the task.

        Args:
            answers: Object mapping each requested field to its answer value.
        """
        return self._invoke("submit_answer", answers=answers)


def reward_rollouts(completions, environments, references) -> list[float]:
    rewards = []
    for messages, environment in zip(completions, environments, strict=True):
        episode = environment._episode
        if episode is None:
            raise RuntimeError("A rollout reached scoring without a task.")
        task = episode.task
        reference = references[task.id]
        invalid = environment._invalid
        for message in messages:
            if message.get("role") == "tool":
                content = message.get("content") or ""
                if content == '{"ok":true,"value":{"accepted":true}}':
                    break
                # Calls rejected by TRL before argument dispatch have no Episode entry.
                if isinstance(content, str) and content.startswith("{'error':"):
                    invalid += 1
        if episode.submission is not None:
            grade = grade_answer(task, reference, episode.submission)
        else:
            final = messages[-1] if messages else {}
            content = (
                final.get("content") or ""
                if final.get("role") == "assistant" and not final.get("tool_calls")
                else ""
            )
            grade = grade_text(task, reference, content)
        reward = 0.8 * float(grade.success) + 0.2 * grade.field_accuracy - 0.05 * invalid
        rewards.append(max(0.0, min(1.0, reward)))
    return rewards
