"""A deterministic text baseline for the two risk-calculation families."""

import argparse
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from ..dataset import write_json
from ..grading import grade_answer
from ..schema import Answer, Task
from .benchmark import StudyBenchmark
from .calculators import dispatch


def _scalar(pattern: str, prompt: str) -> float:
    match = re.search(pattern, prompt)
    if match is None:
        raise ValueError(f"Missing input matching {pattern}")
    return float(match[1])


def _series(label: str, prompt: str) -> list[float]:
    match = re.search(r"^" + label + r"[^\n]*:([^\n]*)\n((?:\d+\. [^\n]*\n)*)", prompt, re.M)
    if match is None:
        raise ValueError(f"Missing series {label}")
    if match[2]:
        values = [re.split(r"\.\s+", line, maxsplit=1)[1] for line in match[2].splitlines()]
    else:
        values = re.split(r",|→", match[1].strip().strip("[]"))
    return [float(value) for value in values]


def _calculate(name: str, **arguments) -> dict:
    result = dispatch(name, arguments, None)
    if not result.ok or result.value is None:
        raise ValueError(result.message)
    return result.value


def _risk(prompt: str) -> Answer:
    closes = _series(r"(?:Daily|Weekly) closes in USD", prompt)
    periods = int(_scalar(r"Use (\d+) (?:weeks|trading days) per year", prompt))
    budget = _scalar(r"Risk budget (\d+) USD", prompt)
    if "monthly standard deviation" in prompt:
        budget *= 12**0.5
    cap = _scalar(r"Maximum notional (\d+) USD", prompt)
    sigma = _calculate("calculate_volatility", prices=closes, periods_per_year=periods)[
        "volatility"
    ]
    limits = _calculate("size_position", volatility=sigma, annual_budget_usd=budget, cap_usd=cap)
    return Answer(
        answers={
            "volatility_pct": 100 * sigma,
            "notional_kusd": limits["notional_usd"] / 1000,
            "binding": limits["binding"],
        }
    )


def _sharpe(prompt: str) -> Answer:
    returns = [value / 10000 for value in _series("Underlying simple returns in bps", prompt)]
    signals = _series("Signals published at each period close", prompt)
    periods = int(_scalar(r"Annualize with (\d+) periods", prompt))
    if "round trip" in prompt:
        fee = _scalar(r"round trip costs (\d+) bps", prompt) / 2
        cash = _scalar(r"Annual simple cash is (\d+) bps", prompt) / 10000 / periods
    else:
        fee = _scalar(r"turnover costs (\d+) bps", prompt)
        cash = _scalar(r"Cash earns (\d+) bps per day", prompt) / 10000
    hurdle = _scalar(r"hurdle (-?[\d.]+)\.", prompt)
    replay = _calculate("replay_returns", returns=returns, signals=signals, cost_bps=fee, lag=1)
    ratio = _calculate(
        "calculate_sharpe",
        returns=replay["period_returns"],
        cash_return=cash,
        periods_per_year=periods,
    )["sharpe"]
    return Answer(
        answers={
            "net_pct": replay["net_return"] * 100,
            "sharpe": ratio,
            "beats_hurdle": ratio > hurdle,
        }
    )


def solve(task: Task) -> Answer | None:
    # Dispatch from the public answer contract rather than a stored workflow label.
    fields = {field.name for field in task.fields}
    if fields == {"volatility_pct", "notional_kusd", "binding"}:
        return _risk(task.prompt)
    if fields == {"net_pct", "sharpe", "beats_hurdle"}:
        return _sharpe(task.prompt)
    return None


def evaluate(benchmark: StudyBenchmark, split: str) -> dict:
    references = benchmark.references(split)
    counters = {name: Counter() for name in ("id", "ood")}
    times = []
    for row in benchmark.tasks(split):
        counts = counters[row.distribution]
        counts["tasks"] += 1
        try:
            started = time.perf_counter()
            answer = solve(row.public())
            elapsed = time.perf_counter() - started
        except ValueError:
            counts["parse_failures"] += 1
            continue
        if answer is not None:
            counts["covered"] += 1
            counts["solved"] += grade_answer(row, references[row.id], answer).success
            times.append(elapsed)
    return {
        "benchmark_sha256": benchmark.fingerprint,
        "split": split,
        "by_distribution": {name: dict(counts) for name, counts in counters.items() if counts},
        "median_calculation_ms": statistics.median(times) * 1000 if times else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, evaluate(StudyBenchmark(), args.split))


if __name__ == "__main__":
    main()
