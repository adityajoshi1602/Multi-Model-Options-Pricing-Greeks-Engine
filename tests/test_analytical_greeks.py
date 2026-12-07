import pytest

from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.models.black_scholes import black_scholes_price

def calculate_expected_greeks(opt, S, K, T, r, sigma, q):

    h_s = 0.001 * S
    h_t = 0.00001
    h_sigma = 0.00001
    h_r = 0.00001

    price = black_scholes_price(opt, S, K, T, r, sigma, q)

    # Delta
    delta = (
        black_scholes_price(opt, S+h_s, K, T, r, sigma, q)
        - black_scholes_price(opt, S-h_s, K, T, r, sigma, q)
    ) / (2*h_s)

    # Gamma
    gamma = (
        black_scholes_price(opt, S+h_s, K, T, r, sigma, q)
        - 2*price
        + black_scholes_price(opt, S-h_s, K, T, r, sigma, q)
    ) / (h_s**2)

    # Theta
    theta = -(
        black_scholes_price(opt, S, K, T+h_t, r, sigma, q)
        - black_scholes_price(opt, S, K, T-h_t, r, sigma, q)
    ) / (2*h_t)

    # Vega
    vega = (
        black_scholes_price(opt, S, K, T, r, sigma+h_sigma, q)
        - black_scholes_price(opt, S, K, T, r, sigma-h_sigma, q)
    ) / (2*h_sigma)

    # Rho
    rho = (
        black_scholes_price(opt, S, K, T, r+h_r, sigma, q)
        - black_scholes_price(opt, S, K, T, r-h_r, sigma, q)
    ) / (2*h_r)

    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": rho
    }


@pytest.mark.parametrize("option_type", ["Call", "Put"])
def test_analytical_greeks(option_type):

    S, K, T = 105, 100, 1
    r, sigma, q = 0.05, 0.20, 0.015

    actual = calculate_analytical_greeks(
        option_type, S, K, T, r, sigma, q
    )

    expected = calculate_expected_greeks(
        option_type, S, K, T, r, sigma, q
    )

    for greek in ["delta", "gamma", "theta", "vega", "rho"]:
        assert actual[greek] == pytest.approx(
            expected[greek], rel=1e-5, abs=1e-6
        ), f"Mismatch in {greek}"


def test_zero_volatility():

    greeks = calculate_analytical_greeks(
        "Call", 105, 100, 1, 0.05, 0, 0.015
    )

    assert all(value == 0 for value in greeks.values())


def test_zero_expiry():

    greeks = calculate_analytical_greeks(
        "Put", 105, 100, 0, 0.05, 0.20, 0.015
    )

    assert all(value == 0 for value in greeks.values())