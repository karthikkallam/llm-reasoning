import math

import pytest

from llm_reasoning.tools import calculate


def result(name, **inputs):
    observation = calculate(name, inputs)
    assert observation.ok, observation.message
    assert observation.value is not None
    return observation.value


def test_volatility_is_sample_standard_deviation_of_log_returns():
    value = result("calculate_volatility", prices=[100, 100, 110], periods_per_year=2)
    assert value["volatility"] == pytest.approx(math.log(1.1))


def test_black_scholes_at_the_money_and_dividend_put_call_parity():
    inputs = {"spot": 100, "strike": 100, "years": 1, "rate": 0.05, "volatility": 0.2}
    no_dividend = result("price_option", **inputs, dividend_yield=0, kind="call")
    assert no_dividend["model_price"] == pytest.approx(10.4505835722)
    call = result("price_option", **inputs, dividend_yield=0.02, kind="call")
    put = result("price_option", **inputs, dividend_yield=0.02, kind="put")
    assert call["model_price"] - put["model_price"] == pytest.approx(
        100 * math.exp(-0.02) - 100 * math.exp(-0.05)
    )


def test_sharpe_uses_per_period_cash_and_rejects_constant_excess_returns():
    value = result("calculate_sharpe", returns=[0.01, 0.03], cash_return=0.01, periods_per_year=2)
    assert value["sharpe"] == pytest.approx(1.0)
    constant = calculate(
        "calculate_sharpe", {"returns": [0.01, 0.01], "cash_return": 0, "periods_per_year": 252}
    )
    assert constant.error == "undefined_result"


def test_backtest_lags_signals_and_charges_absolute_turnover():
    inputs = {"returns": [0.90, 0.04, -0.03], "signals": [1, -1, 0], "cost_bps": 10}
    expected = 1.039 * 1.028 - 1
    assert result("run_backtest", **inputs)["net_return"] == pytest.approx(expected)
    inputs["signals"][-1] = 1
    assert result("run_backtest", **inputs)["net_return"] == pytest.approx(expected)


def test_hedge_with_signed_contracts_rounds_ties_away_from_zero():
    positions = [
        {"quantity": 3, "price": 10, "multiplier": 2, "beta": 1},
        {"quantity": -1, "price": 10, "multiplier": 1, "beta": 1},
    ]
    value = result(
        "analyze_exposure",
        positions=positions,
        hedge_price=10,
        hedge_multiplier=2,
        hedge_beta=1,
    )
    assert value == {
        "gross_notional": 70,
        "beta_notional": 50,
        "hedge_contracts": -3,
        "residual_beta_notional": -10,
    }


def test_welch_test_equal_means_and_unequal_variances():
    value = result("test_hypothesis", sample_a=[0, 2, 4], sample_b=[1, 3], alpha=0.05)
    assert value["p_value"] == pytest.approx(1.0)
    assert value["reject_null"] is False


def test_welch_test_keeps_the_same_p_value_when_samples_are_scaled_down():
    sample_a = [0, 1, 3]
    sample_b = [4, 5, 7, 10]
    expected = result("test_hypothesis", sample_a=sample_a, sample_b=sample_b, alpha=0.05)
    tiny = result(
        "test_hypothesis",
        sample_a=[x * 1e-100 for x in sample_a],
        sample_b=[x * 1e-100 for x in sample_b],
        alpha=0.05,
    )
    assert tiny["p_value"] == pytest.approx(expected["p_value"], rel=1e-12, abs=0)
    assert tiny["reject_null"] is expected["reject_null"]


@pytest.mark.parametrize("prices", [[1, 0, 3], [1, float("inf"), 3], [1, "2", 3], [1, 2]])
def test_price_inputs_are_bounded_and_numeric(prices):
    observation = calculate("calculate_volatility", {"prices": prices, "periods_per_year": 252})
    assert observation.error == "invalid_arguments"
