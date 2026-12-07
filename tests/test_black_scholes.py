import math
import pytest

from src.models.black_scholes import black_scholes_price

def test_option_prices():
    call = black_scholes_price("Call", 105, 100, 1, 0.05, 0.20, 0.015)
    put = black_scholes_price("Put", 105, 100, 1, 0.05, 0.20, 0.015)

    assert call == pytest.approx(12.74638, abs=0.001)
    assert put == pytest.approx(4.43257, abs=0.001)

def test_put_call_parity():
    S, K, T, r, sigma, q = 105, 100, 1, 0.05, 0.20, 0.015

    call = black_scholes_price("Call", S, K, T, r, sigma, q)
    put = black_scholes_price("Put", S, K, T, r, sigma, q)

    lhs = call - put
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)

    assert lhs == pytest.approx(rhs)

def test_zero_volatility():
    S, K, T, r, q = 105, 100, 1, 0.05, 0.015

    call = black_scholes_price("Call", S, K, T, r, 0, q)
    put = black_scholes_price("Put", S, K, T, r, 0, q)

    expected_call = max(S * math.exp(-q*T) - K * math.exp(-r*T), 0)
    expected_put = max(K * math.exp(-r*T) - S * math.exp(-q*T), 0)

    assert call == pytest.approx(expected_call)
    assert put == pytest.approx(expected_put)


def test_expiry():
    assert black_scholes_price("Call", 112, 100, 0, 0.05, 0.20) == 12
    assert black_scholes_price("Call", 92, 100, 0, 0.05, 0.20) == 0

    assert black_scholes_price("Put", 92, 100, 0, 0.05, 0.20) == 8
    assert black_scholes_price("Put", 112, 100, 0, 0.05, 0.20) == 0


@pytest.mark.parametrize(
    "option_type,S,K,T,r,sigma",
    [
        ("Call", 0, 100, 1, 0.05, 0.20),
        ("Call", 100, -5, 1, 0.05, 0.20),
        ("Call", 100, 100, -0.5, 0.05, 0.20),
        ("Call", 100, 100, 1, 0.05, -0.10),
        ("Invalid", 100, 100, 1, 0.05, 0.20),
    ]
)
def test_invalid_inputs(option_type, S, K, T, r, sigma):
    with pytest.raises(ValueError):
        black_scholes_price(option_type, S, K, T, r, sigma)