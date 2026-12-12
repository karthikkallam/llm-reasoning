"""Synthetic cases with independently calculated answers and executable workflows."""

import math
import statistics
from dataclasses import dataclass, field

from numpy.random import Generator

from .. import reference
from ..schema import AnswerField, Scalar
from ..tools import Invocation, make_call
from .calculators import QuoteFeed, ReadArgs, dispatch


@dataclass
class Workflow:
    feed: QuoteFeed | None = None
    events: list[Invocation] = field(default_factory=list)

    def call(self, name: str, *, expected_error: str | None = None, **arguments) -> dict:
        observation = dispatch(name, arguments, self.feed)
        self.events.append(
            Invocation(
                call=make_call(name, arguments, f"step-{len(self.events)}"),
                observation=observation,
            )
        )
        if observation.error != expected_error or observation.ok != (expected_error is None):
            raise ValueError(f"{name}: {observation.render()}")
        if observation.value is None:
            raise ValueError(f"{name} did not return a value.")
        return observation.value


@dataclass(frozen=True)
class Problem:
    prompt: str
    fields: tuple[AnswerField, ...]
    facts: dict
    expected: dict[str, Scalar]
    solved: dict[str, Scalar]
    workflow: Workflow


def number(name: str, tolerance: float = 0.002) -> AnswerField:
    return AnswerField(name=name, kind="number", abs_tol=tolerance)


def category(name: str, *choices: str) -> AnswerField:
    return AnswerField(name=name, kind="category", choices=choices)


def flag(name: str) -> AnswerField:
    return AnswerField(name=name, kind="boolean")


def series(label: str, values: list, layout: int) -> str:
    cells = [format(value, "g") for value in values]
    if layout == 0:
        return f"{label}, oldest first: [{', '.join(cells)}]"
    if layout == 1:
        return f"{label} in time order:\n" + "\n".join(
            f"{index}. {cell}" for index, cell in enumerate(cells, 1)
        )
    return f"{label} (first to last): {' → '.join(cells)}"


def path(rng: Generator, scale: float, length: int = 6) -> list[float]:
    initial = int(rng.integers(70, 130))
    increments = rng.lognormal(0, scale, length - 1).cumprod()
    return [float(initial), *[round(initial * float(value), 2) for value in increments]]


def volatility(rng: Generator, ood: bool, layout: int) -> Problem:
    prices = path(rng, 0.035 if ood else 0.013)
    periods = 52 if ood else 252
    budget = int(rng.integers(12, 46)) * 100
    annual = budget * math.sqrt(12) if ood else float(budget)
    gold_vol = reference.realized_volatility(prices, periods)
    risk_size = annual / gold_vol
    cap = int(round(risk_size * float(rng.uniform(0.64, 1.44)), -2))
    context = (
        "The risk budget is a monthly standard deviation in dollars. Assume independent months "
        "and annualize by multiplying by sqrt(12). Use 52 weeks per year."
        if ood
        else "The dollar risk budget already represents annual standard deviation. Use 252 trading days per year."
    )
    label = "Weekly closes in USD" if ood else "Daily closes in USD"
    opening = (
        "Size a position for the risk committee.",
        "Check the proposed risk allocation before the position is opened.",
        "The desk needs the largest position that meets both limits.",
    )[layout]
    prompt = (
        f"{opening}\n{series(label, prices, layout)}\n"
        f"Risk budget {budget} USD. Maximum notional {cap} USD. {context} "
        "Estimate annual volatility from consecutive log returns with the sample divisor. "
        "Annual dollar risk equals notional times annual volatility. "
        "Report volatility_pct in percent, notional_kusd in thousands of USD, and "
        "binding (risk or cap). Choose risk if the limits are equal."
    )
    workflow = Workflow()
    sigma = workflow.call("calculate_volatility", prices=prices, periods_per_year=periods)[
        "volatility"
    ]
    size = workflow.call("size_position", volatility=sigma, annual_budget_usd=annual, cap_usd=cap)
    return Problem(
        prompt,
        (number("volatility_pct"), number("notional_kusd"), category("binding", "risk", "cap")),
        {"closes": prices, "periods": periods, "budget": annual, "cap": cap},
        {
            "volatility_pct": gold_vol * 100,
            "notional_kusd": min(cap, risk_size) / 1000,
            "binding": "risk" if risk_size <= cap else "cap",
        },
        {
            "volatility_pct": sigma * 100,
            "notional_kusd": size["notional_usd"] / 1000,
            "binding": size["binding"],
        },
        workflow,
    )


def options(rng: Generator, ood: bool, layout: int) -> Problem:
    prices = path(rng, 0.025)
    spot = prices[-1]
    strike = int(round(spot + int(rng.integers(-5, 6))))
    days = int(rng.integers(28, 95))
    rate_pct = int(rng.integers(2, 7))
    dividends_bps = int(rng.integers(90, 330)) if ood else 0
    kind = "put" if ood else "call"
    model = {
        "spot": spot,
        "strike": strike,
        "years": days / 365,
        "rate": rate_pct / 100,
        "dividend_yield": dividends_bps / 10000,
        "kind": kind,
    }
    gold_sigma = reference.realized_volatility(prices, 252)
    fair = reference.european_option(volatility=gold_sigma, **model)
    fee = int(rng.integers(3, 15))
    quote = max(1, round(fair * 100 + int(rng.choice([-45, -22, 0, 24, 54]))))
    ask_text = f"{quote} cents per unit" if ood else f"{quote / 100:.2f} USD per unit"
    desk_policy = "Buying and selling are both allowed." if ood else "The desk may buy or pass."
    prompt = (
        f"Check a European {kind} quote against Black–Scholes.\n"
        f"{series('Daily underlying closes in USD', prices, layout)}\n"
        f"The last close is spot. Strike {strike} USD. Maturity {days} calendar days, "
        f"on a 365-day basis. Continuous rate {rate_pct}%. Continuous dividend yield "
        f"{dividends_bps} bps. An unused analyst volatility estimate is 30%. "
        "Use sample log-return volatility from the closes with 252 trading days per year. "
        f"The executable quote is {ask_text}. The fee is {fee} cents per unit for either direction. "
        f"{desk_policy} Buy if fair value minus quote exceeds the fee. "
        + ("Sell if the reverse difference exceeds the fee. " if ood else "")
        + "Otherwise pass. Use unrounded values for the decision. Report fair_cents and "
        "edge_cents (fair minus quote) in cents, and action (buy, sell or pass)."
    )
    workflow = Workflow()
    sigma = workflow.call("calculate_volatility", prices=prices, periods_per_year=252)["volatility"]
    estimate = workflow.call("price_option", **model, volatility=sigma)["model_price"] * 100
    edge = estimate - quote
    gold = fair * 100
    gold_edge = gold - quote
    decision = "buy" if gold > quote + fee else "sell" if ood and gold < quote - fee else "pass"
    return Problem(
        prompt,
        (
            number("fair_cents", 0.011),
            number("edge_cents", 0.011),
            category("action", "buy", "sell", "pass"),
        ),
        {
            "closes": prices,
            "model": model,
            "quote_cents": quote,
            "fee_cents": fee,
            "sell_allowed": ood,
        },
        {"fair_cents": gold, "edge_cents": gold_edge, "action": decision},
        {
            "fair_cents": estimate,
            "edge_cents": edge,
            "action": "buy" if edge > fee else "sell" if ood and edge < -fee else "pass",
        },
        workflow,
    )


def _returns(rng: Generator) -> tuple[list[int], list[int]]:
    raw = rng.integers(-240, 260, 6).tolist()
    signals = rng.choice([-1, 0, 1], size=6).tolist()
    signals[1] = 1
    # Keep the sample path nonconstant even after the strategy starts flat.
    raw[2] = 80 if raw[2] < 30 else raw[2]
    return raw, signals


def _independent_replay(
    returns: list[float], signals: list[float], fee: float, lag: int
) -> list[float]:
    result = []
    previous = 0
    for i, market_return in enumerate(returns):
        position = signals[i - lag] if i >= lag else 0
        result.append(position * market_return - abs(position - previous) * fee / 10000)
        previous = position
    return result


def sharpe(rng: Generator, ood: bool, layout: int) -> Problem:
    raw, signals = _returns(rng)
    returns = [value / 10000 for value in raw]
    periods = 52 if ood else 252
    fee = int(rng.integers(3, 13))
    annual_cash_bps = int(rng.integers(180, 450))
    cash = annual_cash_bps / 10000 / periods if ood else 0.0002
    hurdle = float(rng.choice([-1.0, 0.0, 0.8, 1.5]))
    fee_text = (
        f"A round trip costs {2 * fee} bps. Charge half that rate for each unit of absolute turnover."
        if ood
        else f"Each unit of absolute turnover costs {fee} bps."
    )
    cash_text = (
        f"Annual simple cash is {annual_cash_bps} bps. Divide by {periods} for per-period cash."
        if ood
        else "Cash earns 2 bps per day."
    )
    prompt = (
        "Check whether the trend strategy clears its Sharpe hurdle.\n"
        f"{series('Underlying simple returns in bps', raw, layout)}\n"
        f"{series('Signals published at each period close', signals, layout)}\n"
        "Start flat and use the previous period's signal as the current position. "
        f"{fee_text} Annualize with {periods} periods. {cash_text} Use sample standard deviation "
        f"of net excess returns and hurdle {hurdle:g}. Report net_pct (compounded net return "
        "in percent), sharpe, and beats_hurdle (strictly above)."
    )
    workflow = Workflow()
    replay = workflow.call("replay_returns", returns=returns, signals=signals, cost_bps=fee, lag=1)
    metric = workflow.call(
        "calculate_sharpe",
        returns=replay["period_returns"],
        cash_return=cash,
        periods_per_year=periods,
    )["sharpe"]
    realized = _independent_replay(returns, signals, fee, 1)
    excess = [value - cash for value in realized]
    gold = statistics.mean(excess) * math.sqrt(periods) / statistics.stdev(excess)
    return Problem(
        prompt,
        (number("net_pct"), number("sharpe"), flag("beats_hurdle")),
        {
            "returns": returns,
            "signals": signals,
            "fee": fee,
            "cash": cash,
            "periods": periods,
            "hurdle": hurdle,
        },
        {
            "net_pct": (math.prod(1 + r for r in realized) - 1) * 100,
            "sharpe": gold,
            "beats_hurdle": gold > hurdle,
        },
        {"net_pct": replay["net_return"] * 100, "sharpe": metric, "beats_hurdle": metric > hurdle},
        workflow,
    )


def lookahead(rng: Generator, ood: bool, layout: int) -> Problem:
    raw, signals = _returns(rng)
    returns = [value / 10000 for value in raw]
    fee = int(rng.integers(2, 17))
    required_lag = 2 if ood else 1
    candidate_lag = int(rng.choice([0, required_lag - 1, required_lag]))
    code = [
        (
            "position = signal.copy()",
            "position = np.r_[0, signal[:-1]]",
            "position = np.r_[0, 0, signal[:-2]]",
        ),
        (
            "position = signal.shift(0, fill_value=0)",
            "position = signal.shift(1, fill_value=0)",
            "position = signal.shift(2, fill_value=0)",
        ),
        (
            "position = [signal[i] for i in range(len(signal))]",
            "position = [0, *signal[:-1]]",
            "position = [0, 0, *signal[:-2]]",
        ),
    ][layout][candidate_lag]
    timing = (
        "Signal[t] is published after period t+1 closes, so it may first affect the return in t+2."
        if ood
        else "Signal[t] is published after period t closes and may first affect t+1."
    )
    prompt = (
        "Review the candidate position logic as code. Derive its realized return and replay "
        "the earliest causal policy.\n"
        f"{series('Market returns in bps by period', raw, layout)}\n"
        f"{series('Signal values with their original period indices', signals, layout)}\n"
        f"{timing}\n```python\n{code}\n```\n"
        f"Charge {fee} bps times absolute position turnover, including entry from flat. "
        "The early unavailable causal positions are zero. Use compounded decimal returns then "
        "convert. Report lookahead (true if it used any unavailable signal), clean_pct "
        "in percent, and optimism_bps (candidate minus causal) in bps, which may be negative."
    )
    workflow = Workflow()
    inputs = {"returns": returns, "signals": signals, "cost_bps": fee}
    replay = workflow.call("replay_returns", **inputs, lag=candidate_lag)["net_return"]
    causal = (
        replay
        if candidate_lag == required_lag
        else workflow.call("replay_returns", **inputs, lag=required_lag)["net_return"]
    )
    gold_candidate = math.prod(
        1 + r for r in _independent_replay(returns, signals, fee, candidate_lag)
    )
    gold_causal = math.prod(1 + r for r in _independent_replay(returns, signals, fee, required_lag))
    leaked = candidate_lag < required_lag
    return Problem(
        prompt,
        (flag("lookahead"), number("clean_pct"), number("optimism_bps", 0.011)),
        {**inputs, "candidate": candidate_lag, "required": required_lag},
        {
            "lookahead": leaked,
            "clean_pct": (gold_causal - 1) * 100,
            "optimism_bps": (gold_candidate - gold_causal) * 10000,
        },
        {"lookahead": leaked, "clean_pct": causal * 100, "optimism_bps": (replay - causal) * 10000},
        workflow,
    )


def exposure(rng: Generator, ood: bool, layout: int) -> Problem:
    positions = [
        {
            "quantity": int(rng.integers(350, 1000)),
            "price": int(rng.integers(55, 96)),
            "multiplier": 1,
            "beta": 1.2,
        },
        {
            "quantity": -int(rng.integers(12, 65)),
            "price": int(rng.integers(38, 82)),
            "multiplier": 20 if ood else 5,
            "beta": 0.8,
        },
    ]
    price = int(rng.integers(21, 45))
    multiplier = int(rng.choice([50, 75, 100]))
    beta = float(rng.choice([0.8, 1.0, 1.1]))
    limit = int(rng.integers(3, 21))
    gross_cap = (limit + 0.36) * price * multiplier
    move = int(rng.choice([-200, -110, 90, 160]))
    rows = [
        f"{leg['quantity']} | {leg['price']} | {leg['multiplier']} | {leg['beta']:g}"
        for leg in positions
    ]
    header = (
        "Portfolio columns are signed quantity | USD price | multiplier | beta.",
        "Each row shows units or contracts, price per unit, units per contract, and beta.",
        "Open positions are listed as quantity | price | contract multiplier | beta.",
    )[layout]
    cap_text = (
        f"Gross hedge notional cannot exceed {gross_cap:.2f} USD. Use price × multiplier per contract."
        if ood
        else f"Trade at most {limit} hedge contracts in absolute terms."
    )
    prompt = (
        f"Review a proposed index hedge. {header}\n" + "\n".join(rows) + "\n"
        f"The hedge trades at {price} USD per unit with multiplier {multiplier} and beta {beta:g}. "
        f"{cap_text} Hedge the signed dollar beta as closely as possible using whole contracts "
        "(round a tie away from zero, then enforce the cap). No other holdings change. "
        f"Stress the residual under a {move} bps index move with signed P&L. "
        "Report contracts (signed integer, positive is buy), residual_kusd (signed beta in "
        "thousands of USD), and shock_pnl_usd in USD."
    )
    workflow = Workflow()
    hedge = workflow.call(
        "analyze_exposure",
        positions=positions,
        hedge_price=price,
        hedge_multiplier=multiplier,
        hedge_beta=beta,
    )
    stressed = workflow.call(
        "stress_hedge",
        beta_notional=hedge["beta_notional"],
        hedge_contracts=hedge["hedge_contracts"],
        beta_per_contract=price * multiplier * beta,
        max_contracts=math.floor(gross_cap / (price * multiplier)) if ood else limit,
        market_move=move / 10000,
    )
    beta_dollars = math.fsum(
        leg["quantity"] * leg["price"] * leg["multiplier"] * leg["beta"] for leg in positions
    )
    search = range(-limit, limit + 1)
    gold = min(search, key=lambda x: (abs(beta_dollars + x * price * multiplier * beta), -abs(x)))
    residual = beta_dollars + gold * price * multiplier * beta
    return Problem(
        prompt,
        (
            AnswerField(name="contracts", kind="integer"),
            number("residual_kusd"),
            number("shock_pnl_usd", 0.011),
        ),
        {
            "positions": positions,
            "price": price,
            "multiplier": multiplier,
            "beta": beta,
            "limit": limit,
            "move": move,
        },
        {
            "contracts": gold,
            "residual_kusd": residual / 1000,
            "shock_pnl_usd": residual * move / 10000,
        },
        {
            "contracts": stressed["contracts"],
            "residual_kusd": stressed["residual"] / 1000,
            "shock_pnl_usd": stressed["pnl"],
        },
        workflow,
    )


def _samples(rng: Generator) -> tuple[list[int], list[int]]:
    diff = int(rng.choice([-28, -16, 0, 15, 26]))
    return (
        rng.normal(8, 12, 5).round().astype(int).tolist(),
        rng.normal(8 + diff, 15, 6).round().astype(int).tolist(),
    )


def hypothesis(rng: Generator, ood: bool, layout: int) -> Problem:
    alpha = float(rng.choice([0.05, 0.1]))
    a, b = _samples(rng)
    c, d = _samples(rng)
    method = "holm" if ood else "bonferroni"
    data = [a, b, c, d]
    evidence = []
    for label, sample in zip(
        ("A control", "A treatment", "B control", "B treatment"), data, strict=True
    ):
        values = [value / 100 for value in sample] if ood and "treatment" in label else sample
        unit = "percent" if ood and "treatment" in label else "bps"
        evidence.append(series(f"{label} in {unit}", values, layout))
    rule = (
        "For Holm, compare the smaller p-value to alpha/2. Only if it is strictly smaller, "
        "also compare the larger p-value to alpha."
        if ood
        else "For Bonferroni, compare each raw p-value to alpha/2."
    )
    prompt = (
        "Two independent experiments report daily return increments. Test the difference "
        "in means in each experiment with a two-sided Welch test. Convert all observations to decimal returns. "
        "\n" + "\n".join(evidence) + "\n"
        f"The familywise alpha is {alpha:g}. {rule} Use strict inequalities. "
        "Report p_a and p_b (raw p-values, as probabilities), and discovery (a, b, both or none)."
    )
    workflow = Workflow()
    samples = [[value / 10000 for value in arr] for arr in data]
    pa = workflow.call("test_hypothesis", sample_a=samples[0], sample_b=samples[1], alpha=alpha)[
        "p_value"
    ]
    pb = workflow.call("test_hypothesis", sample_a=samples[2], sample_b=samples[3], alpha=alpha)[
        "p_value"
    ]
    corrections = workflow.call(
        "adjust_p_values", p_first=pa, p_second=pb, alpha=alpha, method=method
    )
    true_a = reference.welch_test(samples[0], samples[1], alpha)["p_value"]
    true_b = reference.welch_test(samples[2], samples[3], alpha)["p_value"]
    reject_a = true_a < alpha / 2 or ood and true_b < alpha / 2 and true_a < alpha
    reject_b = true_b < alpha / 2 or ood and true_a < alpha / 2 and true_b < alpha
    labels = ("none", "a", "b", "both")
    return Problem(
        prompt,
        (number("p_a", 0.00021), number("p_b", 0.00021), category("discovery", *labels)),
        {"samples": samples, "alpha": alpha, "method": method},
        {"p_a": true_a, "p_b": true_b, "discovery": labels[int(reject_a) + 2 * int(reject_b)]},
        {
            "p_a": pa,
            "p_b": pb,
            "discovery": labels[int(corrections["first"]) + 2 * int(corrections["second"])],
        },
        workflow,
    )


def audit(rng: Generator, ood: bool, layout: int) -> Problem:
    raw = rng.integers(-145, 151, 7).tolist()
    clip = int(rng.integers(55, 101))
    raw[1] = -clip - int(rng.integers(10, 42))
    limit = int(rng.integers(38, 85))
    fault = str(
        rng.choice(["none", "units", "clipping"] if ood else ["none", "divisor", "clipping"])
    )
    divisor = 0 if fault == "divisor" else 1
    lower = "0" if fault == "clipping" else "-L"
    scale = "1000" if fault == "units" else "10000"
    # All variants implement the same review contract with different literal code.
    if layout == 0:
        code = f"x = np.asarray(returns_bps) / 10000\nL = {clip} / 10000\ny = np.clip(x, {lower}, L)\nsigma_bps = np.std(y, ddof={divisor}) * {scale}"
    elif layout == 1:
        code = f"L = {clip} / 10000\ny = [max({lower}, min(L, b / 10000)) for b in returns_bps]\nsigma_bps = np.std(y, ddof={divisor}) * {scale}"
    else:
        code = f"L = {clip} / 10000\nx = np.array(returns_bps) * 0.0001\nsigma_bps = np.std(x.clip({lower}, L), ddof={divisor}) * {scale}"
    prompt = (
        "Review this risk-monitor calculation. Its specification clips both tails symmetrically "
        "and reports sample standard deviation in bps. Classify the first evident defect "
        "as divisor, clipping, units, or none. Then calculate the corrected output.\n"
        f"{series('returns_bps', raw, layout)}\n"
        f"```python\n{code}\n```\n"
        f"The symmetric threshold is {clip} bps. The corrected statistic passes if it is "
        f"at most {limit} bps. Report defect, sigma_bps, and passes."
    )
    workflow = Workflow()
    values = [value / 10000 for value in raw]
    result = workflow.call("clipped_dispersion", values=values, clip_bps=clip)["sigma_bps"]
    expected = statistics.stdev(max(-clip, min(clip, value)) for value in raw)
    return Problem(
        prompt,
        (
            category("defect", "none", "divisor", "clipping", "units"),
            number("sigma_bps", 0.011),
            flag("passes"),
        ),
        {"returns_bps": raw, "clip": clip, "limit": limit, "defect": fault},
        {"defect": fault, "sigma_bps": expected, "passes": expected <= limit},
        {"defect": fault, "sigma_bps": result, "passes": result <= limit},
        workflow,
    )


def revision(rng: Generator, ood: bool, layout: int) -> Problem:
    identifier = str(rng.integers(100000, 999999))
    old_id = f"book-{identifier}"
    quoted_id = old_id if ood else f"daily-{rng.integers(100000, 999999)}"
    prices = path(rng, 0.040 if ood else 0.015, length=5)
    feed = QuoteFeed(
        original=ReadArgs(series=old_id, unit="usd"),
        replacement=ReadArgs(series=quoted_id, unit="cents" if ood else "usd"),
        closes_usd=prices,
    )
    return quote_feed_problem(feed, weekly=ood, layout=layout)


def quote_feed_problem(feed: QuoteFeed, *, weekly: bool, layout: int) -> Problem:
    frequency, periods = ("weekly", 52) if weekly else ("daily", 252)
    prices = list(feed.closes_usd)
    context = (
        "The report needs the correct quote feed for an archived security.",
        "Complete a risk ticket whose recorded quote request is stale.",
        "An overnight run is waiting for the correct closing-price series.",
    )[layout]
    prompt = (
        f"{context} First request series {feed.original.series} in {feed.original.unit} "
        "with read_closes. "
        "If the feed reports an error, record its code and retry using the series and unit "
        "from the returned metadata. Price data are available through the feed. "
        f"The closes are {frequency} and use {periods} intervals per year. "
        "Estimate annual sample volatility using the returned price series. Report feed_error "
        "(series_moved or unit_required), last_close_usd (USD even if the feed is in cents), "
        "and volatility_pct in percent."
    )
    workflow = Workflow(feed)
    error = "unit_required" if feed.original.series == feed.replacement.series else "series_moved"
    retry = workflow.call("read_closes", expected_error=error, **feed.original.model_dump())
    data = workflow.call("read_closes", **retry)
    closes = data["closes"]
    last_close = closes[-1] / 100 if data["unit"] == "cents" else closes[-1]
    vol = workflow.call("calculate_volatility", prices=closes, periods_per_year=periods)[
        "volatility"
    ]
    return Problem(
        prompt,
        (
            category("feed_error", "series_moved", "unit_required"),
            number("last_close_usd"),
            number("volatility_pct"),
        ),
        {"feed": feed.model_dump(mode="json"), "periods": periods},
        {
            "feed_error": error,
            "last_close_usd": prices[-1],
            "volatility_pct": reference.realized_volatility(prices, periods) * 100,
        },
        {"feed_error": error, "last_close_usd": last_close, "volatility_pct": vol * 100},
        workflow,
    )
