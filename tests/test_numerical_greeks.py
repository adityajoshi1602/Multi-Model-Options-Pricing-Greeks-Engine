import pytest

from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.greeks.numerical_greeks import (
    calculate_binomial_greeks,
    calculate_monte_carlo_greeks,
)

params = {
    "S": 105.0,
    "K": 100.0,
    "T": 1.0,
    "r": 0.05,
    "sigma": 0.20,
    "q": 0.015,
}


@pytest.mark.parametrize("method", ["crr", "jarrow_rudd", "trigeorgis"])
def test_binomial_greeks(method):

    analytical = calculate_analytical_greeks("Call", **params)

    numerical = calculate_binomial_greeks(
        "Call",
        **params,
        steps=2000,
        method=method,
    )

    assert numerical["delta"] == pytest.approx(
    analytical["delta"], abs=0.01
)

    assert numerical["gamma"] == pytest.approx(
       analytical["gamma"], abs=0.015
    )

    assert numerical["vega"] == pytest.approx(
        analytical["vega"], abs=0.7
    )

    assert numerical["rho"] == pytest.approx(
        analytical["rho"], abs=0.25
    )


def test_monte_carlo_greeks():

    analytical = calculate_analytical_greeks("Call", **params)

    numerical = calculate_monte_carlo_greeks(
        "Call",
        **params,
        num_simulations=40000,
        num_steps=100,
        seed=42,
        antithetic=True,
    )

    assert numerical["delta"] == pytest.approx(analytical["delta"], abs=0.02)
    assert numerical["gamma"] == pytest.approx(analytical["gamma"], abs=0.005)
    assert numerical["vega"] == pytest.approx(analytical["vega"], abs=0.5)


def test_zero_expiry():

    numerical = calculate_binomial_greeks(
        "Call", 105, 100, 0, 0.05, 0.20, 0.015
    )

    assert all(value == 0.0 for value in numerical.values())

def test_zero_volatility():

    numerical = calculate_monte_carlo_greeks(
        "Put", 105, 100, 1, 0.05, 0, 0.015
    )

    assert all(value == 0.0 for value in numerical.values())
