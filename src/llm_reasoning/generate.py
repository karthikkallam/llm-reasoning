"""Generate fixed research situations and independently scoreable answers."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.random import Generator

from . import reference
from .agent import MAX_CALLS
from .grading import grade_answer
from .schema import Answer, AnswerField, Family, Reference, Scalar, Split, TaskRow
from .tools import SUBMIT, Episode, calculate, make_call

SEED = 20261202
PER_FAMILY: dict[Split, int] = {"train": 100, "validation": 10, "test": 20}
GROUPS: dict[Family, tuple[str, str, str]] = {
    "volatility": ("daily_closes", "hourly_closes", "weekly_closes"),
    "options": ("near_money_call", "short_dated_call", "dividend_put"),
    "sharpe": ("daily_zero_cash", "intraday_flat_cash", "weekly_nonzero_cash"),
    "lookahead": ("shift_audit", "same_period_audit", "rolling_window_audit"),
    "exposure": ("cash_equity", "short_equity", "mixed_contracts"),
    "hypothesis": ("balanced_samples", "small_samples", "unequal_size_and_variance"),
    "audit": ("dispersion_audit", "scaling_audit", "multiple_testing_audit"),
    "revision": ("price_domain_feedback", "frequency_feedback", "contract_multiplier_feedback"),
}


@dataclass(frozen=True)
class Calculation:
    name: str
    arguments: dict
    # Map the tool's field names onto this particular question's answer fields.
    fields: dict[str, str]


@dataclass(frozen=True)
class Problem:
    question: str
    facts: dict
    fields: tuple[AnswerField, ...]
    answers: dict[str, Scalar]
    steps: tuple[Calculation, ...] = ()


def _number(name: str) -> AnswerField:
    return AnswerField(name=name, kind="number", abs_tol=0.000051)


def _category(name: str, *choices: str) -> AnswerField:
    return AnswerField(name=name, kind="category", choices=choices)


def _flag(name: str) -> AnswerField:
    return AnswerField(name=name, kind="boolean")


def _series(values) -> str:
    return json.dumps(values, separators=(", ", ": "))


def _table(**columns: list) -> str:
    return pd.DataFrame(columns).to_csv(index=False, lineterminator="\n").strip()


def _rounded(values, digits: int = 6) -> list[float]:
    return np.round(values, decimals=digits).astype(float).tolist()


def _price_path(rng: Generator, length: int, scale: float) -> list[float]:
    initial = float(rng.integers(50, 180))
    return _rounded(initial * np.exp(np.r_[0.0, rng.normal(0.001, scale, length - 1)]).cumprod(), 2)


def _volatility(rng: Generator, variant: int, index: int) -> Problem:
    frequency, periods, length, scale = (
        ("daily", 252, 8, 0.012),
        ("hourly", 1638, 9, 0.006),
        ("weekly", 52, 10, 0.038),
    )[variant]
    prices = _price_path(rng, length, scale)
    inputs = {"prices": prices, "periods_per_year": periods}
    question = (
        f"These are consecutive {frequency} closing prices in dollars, oldest first: "
        f"{_series(prices)}. Compute the sample standard deviation (ddof=1) of consecutive natural "
        f"log price ratios and annualize by multiplying by sqrt({periods}). Report volatility "
        "as a decimal, for example 0.15 for 15%."
    )
    return Problem(
        question,
        inputs,
        (_number("volatility"),),
        {"volatility": reference.realized_volatility(**inputs)},
        (Calculation("calculate_volatility", inputs, {"volatility": "volatility"}),),
    )


def _option(rng: Generator, variant: int, index: int) -> Problem:
    spot = float(rng.integers(75, 151))
    kind = ("call", "call", "put")[variant]
    inputs = {
        "spot": spot,
        "strike": round(
            spot * float(rng.uniform(*((0.95, 1.05) if variant == 0 else (0.8, 1.2)))), 2
        ),
        "years": round(float(rng.uniform(*((0.04, 0.2) if variant == 1 else (0.35, 1.5)))), 3),
        "rate": round(float(rng.uniform(0.015, 0.065)), 4),
        "volatility": round(float(rng.uniform(0.17, 0.45)), 4),
        "dividend_yield": round(float(rng.uniform(0.012, 0.06)), 4) if variant == 2 else 0.0,
        "kind": kind,
    }
    model_price = reference.european_option(**inputs)
    # Build examples on both sides of the quoted spread. Very cheap contracts stay positive.
    edge = (-0.35, 0.0, 0.4)[index % 3]
    if model_price < 0.42 and edge < 0:
        edge = 0.35
    quote = round(model_price + edge, 2)
    difference = quote - model_price
    status = (
        "fair" if abs(difference) <= 0.05 else ("underpriced" if difference < 0 else "overpriced")
    )
    question = (
        f"A European {kind} has a market quote of {quote:.2f} dollars per unit. Spot is {spot}, "
        f"strike is {inputs['strike']}, maturity is {inputs['years']} years, continuously "
        f"compounded rate is {inputs['rate']}, annual volatility is {inputs['volatility']}, "
        f"and continuous dividend yield is {inputs['dividend_yield']}. All rates are decimals. "
        "Use Black–Scholes with continuous dividends. Report the theoretical price in dollars "
        "per unit and label a quote within $0.05 as fair, below that band as underpriced, "
        "and above it as overpriced."
    )
    return Problem(
        question,
        {**inputs, "quote": quote},
        (_number("model_price"), _category("quote_status", "underpriced", "fair", "overpriced")),
        {"model_price": model_price, "quote_status": status},
        (Calculation("price_option", inputs, {"model_price": "model_price"}),),
    )


def _sharpe(rng: Generator, variant: int, index: int) -> Problem:
    periods = (252, 1638, 52)[variant]
    scale = (0.012, 0.006, 0.04)[variant]
    cash = (0.0, 0.0002, round(float(rng.uniform(0.0003, 0.002)), 5))[variant]
    a = _rounded(rng.normal(rng.uniform(-0.18, 0.2) * scale, scale, 8))
    b = _rounded(rng.normal(rng.uniform(-0.22, 0.3) * scale, 0.7 * scale, 8))
    a_args = {"returns": a, "cash_return": cash, "periods_per_year": periods}
    b_args = {**a_args, "returns": b}
    a_score, b_score = reference.annual_sharpe(**a_args), reference.annual_sharpe(**b_args)
    question = (
        f"Two strategies have the periodic simple returns below, expressed as decimals. A fixed "
        f"cash return of {cash} applies every period. Compute mean excess return divided by the "
        f"sample standard deviation of excess returns, multiplied by sqrt({periods}). "
        "Report both unitless Sharpe ratios and the strategy with the larger ratio.\n\n"
        f"{_table(a=a, b=b)}"
    )
    return Problem(
        question,
        {"a": a, "b": b, "cash": cash, "periods": periods},
        (_number("sharpe_a"), _number("sharpe_b"), _category("higher_sharpe", "a", "b", "tie")),
        {
            "sharpe_a": a_score,
            "sharpe_b": b_score,
            "higher_sharpe": "tie" if a_score == b_score else ("a" if a_score > b_score else "b"),
        },
        (
            Calculation("calculate_sharpe", a_args, {"sharpe": "sharpe_a"}),
            Calculation("calculate_sharpe", b_args, {"sharpe": "sharpe_b"}),
        ),
    )


def _lookahead(rng: Generator, variant: int, index: int) -> Problem:
    returns = _rounded(rng.normal(0.001, 0.02 + variant * 0.006, 8))
    signals = rng.choice([-1, 0, 1], size=len(returns)).tolist()
    cost = int(rng.integers(1, 19))
    broken = (index // 2) % 2 == 0
    broken_line = (
        'df["signal"].shift(-1).fillna(0)',
        'df["signal"].fillna(0)',
        'df["signal"].rolling(3, center=True, min_periods=1).mean()',
    )[variant]
    line = broken_line if broken else 'df["signal"].shift(1).fillna(0)'
    inputs = {"returns": returns, "signals": signals, "cost_bps": cost}
    question = (
        "A signal is published at the end of period t and may first be traded in t+1. "
        f"Audit this position assignment: position = {line}. Does it use a signal that is "
        "unavailable at the start of its trading period? Then replay the intended causal strategy "
        f"using the previous period's signal and starting flat. Deduct {cost} basis points per "
        "unit absolute position change, compound the resulting decimal returns, and do not "
        "liquidate at the end. Report the leakage flag and the corrected net return as a decimal."
        f"\n\n{_table(returns=returns, signal=signals)}"
    )
    return Problem(
        question,
        {**inputs, "line": line},
        (_flag("lookahead"), _number("net_return")),
        {"lookahead": broken, "net_return": reference.causal_equity_return(**inputs)},
        (Calculation("run_backtest", inputs, {"net_return": "net_return"}),),
    )


def _hedge_inputs(rng: Generator, variant: int) -> dict:
    positions = []
    for index in range(2 + (variant == 2)):
        quantity = int(rng.integers(2, 101))
        positions.append(
            {
                "quantity": -quantity if variant and index == 1 else quantity,
                "price": float(rng.integers(12, 210)),
                "multiplier": (10, 50, 1)[index] if variant == 2 else 1,
                "beta": round(float(rng.uniform(0.55, 1.55)), 2),
            }
        )
    return {
        "positions": positions,
        "hedge_price": float(rng.integers(35, 121)),
        "hedge_multiplier": (1, 5, 25)[variant],
        "hedge_beta": 1.0 if variant != 2 else 0.85,
    }


def _hedge_prompt(inputs: dict) -> str:
    table = pd.DataFrame(inputs["positions"]).to_csv(index=False, lineterminator="\n").strip()
    return (
        "Each position's signed dollar notional is quantity times price times multiplier. "
        "A negative quantity means short. Beta notional is signed notional times beta. "
        f"The hedge price is {inputs['hedge_price']} dollars, with multiplier "
        f"{inputs['hedge_multiplier']} and beta {inputs['hedge_beta']}. Use signed whole hedge "
        "contracts to offset beta notional, rounding to the nearest contract with ties away from "
        "zero. The residual includes the rounded hedge. Express notionals in dollars."
        f"\n\n{table}"
    )


def _integer(name: str) -> AnswerField:
    return AnswerField(name=name, kind="integer")


def _exposure(rng: Generator, variant: int, index: int) -> Problem:
    inputs = _hedge_inputs(rng, variant)
    answers = reference.portfolio_hedge(**inputs)
    fields = (
        _number("gross_notional"),
        _number("beta_notional"),
        _integer("hedge_contracts"),
        _number("residual_beta_notional"),
    )
    return Problem(
        _hedge_prompt(inputs),
        inputs,
        fields,
        answers,
        (Calculation("analyze_exposure", inputs, {key: key for key in answers}),),
    )


def _hypothesis(rng: Generator, variant: int, index: int) -> Problem:
    n_a, n_b, sd_a, sd_b = ((7, 7, 0.9, 1.0), (4, 5, 1.5, 1.1), (6, 13, 3.0, 0.55))[variant]
    effect = float(rng.uniform(-0.5, 0.5)) + (2.0 if (index // 2) % 2 else 0.0)
    a = _rounded(rng.normal(effect, sd_a, n_a), 3)
    b = _rounded(rng.normal(0, sd_b, n_b), 3)
    alpha = (0.05, 0.10, 0.05)[variant]
    inputs = {"sample_a": a, "sample_b": b, "alpha": alpha}
    question = (
        "The arrays contain independent strategy outcomes in basis points. Use a two-sided Welch "
        f"t-test of equal means. Report the unitless p-value and reject_null, which is true "
        f"only when p < {alpha}.\nA: {_series(a)}\nB: {_series(b)}"
    )
    return Problem(
        question,
        inputs,
        (_number("p_value"), _flag("reject_null")),
        reference.welch_test(**inputs),
        (
            Calculation(
                "test_hypothesis", inputs, {"p_value": "p_value", "reject_null": "reject_null"}
            ),
        ),
    )


def _audit(rng: Generator, variant: int, index: int) -> Problem:
    broken = (index // 2) % 2 == 0
    if variant == 0:
        window, periods = int(rng.integers(12, 151)), int(rng.integers(200, 281))
        target = "The estimate must use sample standard deviation of log returns."
        code = (
            f"periods = {periods}\nlog_ret = np.log(close).diff().dropna().tail({window})\n"
            f"annual_vol = log_ret.std(ddof={0 if broken else 1}) * np.sqrt(periods)"
        )
        label = "population_sd"
    elif variant == 1:
        periods, window = int(rng.integers(30, 105)), int(rng.integers(15, 120))
        target = "Weekly Sharpe uses sqrt(periods) to scale the per-period Sharpe ratio."
        scaling = "periods" if broken else "np.sqrt(periods)"
        code = (
            f"periods = {periods}\nexcess = weekly_excess.tail({window})\n"
            f"annual_sharpe = excess.mean() / excess.std(ddof=1) * {scaling}"
        )
        label = "annualization"
    else:
        p_values = _rounded(rng.uniform(0.0001, 0.2, int(rng.integers(4, 9))), 4)
        alpha = (0.01, 0.05, 0.1)[index % 3]
        target = (
            "A preregistered Bonferroni rule must control family-wise error across all signals."
        )
        threshold = "alpha" if broken else "alpha / len(p_values)"
        code = f"p_values = {p_values}\nalpha = {alpha}\nsignificant = [p < ({threshold}) for p in p_values]"
        label = "multiple_testing"
    question = (
        f"Review this research snippet as written. {target} Label its statistical error, "
        f"or return none when the implementation follows the rule.\n\n    "
        + code.replace("\n", "\n    ")
    )
    choices = ("none", "population_sd", "annualization", "multiple_testing")
    return Problem(
        question,
        {"code": code},
        (_category("issue", *choices),),
        {"issue": label if broken else "none"},
    )


def _revision(rng: Generator, variant: int, index: int) -> Problem:
    if variant == 0:
        base = _volatility(rng, variant, index)
        failed_field = "prices"
        bad_value = [base.facts["prices"][0], 0, *base.facts["prices"][2:]]
        fields, answers = base.fields, base.answers
    elif variant == 1:
        values = _rounded(rng.normal(0.003, 0.012, 7))
        args = {"returns": values, "cash_return": 0.0004, "periods_per_year": 252}
        base = Problem(
            f"The daily decimal returns are {_series(values)}. Daily cash return is 0.0004. "
            "For the annual Sharpe ratio, use the sample standard deviation of excess returns "
            "and 252 periods per year.",
            args,
            (_number("sharpe"),),
            {"sharpe": reference.annual_sharpe(**args)},
            (Calculation("calculate_sharpe", args, {"sharpe": "sharpe"}),),
        )
        failed_field, bad_value = "periods_per_year", 0
        fields, answers = base.fields, base.answers
    else:
        base = _exposure(rng, variant, index)
        failed_field, bad_value = "hedge_multiplier", 0
        fields = tuple(
            field
            for field in base.fields
            if field.name in {"hedge_contracts", "residual_beta_notional"}
        )
        answers = {field.name: base.answers[field.name] for field in fields}
    step = base.steps[0]
    bad_args = {**step.arguments, failed_field: bad_value}
    feedback = calculate(step.name, bad_args)
    if feedback.ok:
        raise ValueError("The revision fixture must produce a real tool error.")
    question = (
        f"{base.question}\n\nA previous attempt called {step.name} with "
        f"{failed_field}={_series(bad_value)}. The tool returned: {feedback.message} "
        "Correct the input using the facts above and submit the requested fields."
    )
    return Problem(
        question,
        {"revised": base.facts, "failed_field": failed_field},
        fields,
        answers,
        (
            Calculation(
                step.name,
                step.arguments,
                {key: value for key, value in step.fields.items() if value in answers},
            ),
        ),
    )


GENERATORS = {
    "volatility": _volatility,
    "options": _option,
    "sharpe": _sharpe,
    "lookahead": _lookahead,
    "exposure": _exposure,
    "hypothesis": _hypothesis,
    "audit": _audit,
    "revision": _revision,
}


def json_line(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _stable_values(values: dict[str, Scalar]) -> dict[str, Scalar]:
    return {
        key: round(value, 10) if type(value) is float else value for key, value in values.items()
    }


def _prompt(problem: Problem) -> str:
    fields = []
    for field in problem.fields:
        types = " or ".join(field.choices) if field.choices else field.kind
        fields.append(f"{field.name} ({types})")
    precision = (
        " Keep at least four decimal places for rounded numeric answers."
        if any(field.kind == "number" for field in problem.fields)
        else ""
    )
    return f"{problem.question}\n\nAnswer fields: {', '.join(fields)}.{precision}"


def _demonstrate(task: TaskRow, gold: Reference, steps: tuple[Calculation, ...]) -> dict:
    episode = Episode(task.public(), MAX_CALLS)
    answer = dict(gold.answers)
    for index, step in enumerate(steps):
        result = episode.invoke(make_call(step.name, step.arguments, f"demo-{index}"))
        if not result.ok or result.value is None:
            raise ValueError(f"Invalid demonstration for {task.id}: {result.message}")
        for source, destination in step.fields.items():
            answer[destination] = result.value[source]
    episode.invoke(make_call(SUBMIT, {"answers": _stable_values(answer)}, "demo-submit"))
    if episode.submission is None or not grade_answer(task, gold, episode.submission).success:
        raise ValueError(f"Demonstration disagrees with independent reference for {task.id}")
    records = []
    for call in episode.invocations:
        record = call.model_dump(mode="json")
        record["observation"]["value"] = _stable_values(call.observation.value or {})
        records.append(record)
    return {"id": task.id, "invocations": records}


def generate_dataset(root: Path, seed: int = SEED) -> dict:
    files: dict[str, str] = {}
    manifest = {"version": 1, "seed": seed, "splits": {}, "files": files}
    for variant, (split, count) in enumerate(PER_FAMILY.items()):
        tasks, references, demonstrations = [], [], []
        for family_index, (family, generate) in enumerate(GENERATORS.items()):
            rng = np.random.default_rng(np.random.SeedSequence([seed, variant, family_index]))
            for index in range(count):
                problem = generate(rng, variant, index)
                task = TaskRow(
                    id=f"{split}-{family}-{index:03d}",
                    family=family,
                    group=GROUPS[family][variant],
                    input_sha256=hashlib.sha256(
                        json_line({"family": family, "inputs": problem.facts}).encode()
                    ).hexdigest(),
                    prompt=_prompt(problem),
                    fields=problem.fields,
                )
                gold = Reference(id=task.id, answers=_stable_values(problem.answers))
                if not grade_answer(task, gold, Answer(answers=problem.answers)).success:
                    raise ValueError(f"Invalid reference: {task.id}")
                tasks.append(task.model_dump(mode="json"))
                references.append(gold.model_dump(mode="json"))
                if split != "test" and index % 2 == 0:
                    demonstrations.append(_demonstrate(task, gold, problem.steps))
        outputs = {
            f"{split}.jsonl": tasks,
            f"references/{split}.jsonl": references,
        }
        if demonstrations:
            outputs[f"demonstrations/{split}.jsonl"] = demonstrations
        for relative, records in outputs.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = "".join(f"{json_line(record)}\n" for record in records).encode()
            path.write_bytes(payload)
            files[relative] = hashlib.sha256(payload).hexdigest()
        manifest["splits"][split] = {
            "tasks": len(tasks),
            "groups": {family: groups[variant] for family, groups in GROUPS.items()},
        }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
