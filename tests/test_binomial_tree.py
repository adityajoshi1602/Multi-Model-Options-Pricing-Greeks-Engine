import pytest

from src.models.binomial_tree import binomial_tree_price
from src.models.black_scholes import black_scholes_price

def test_european_binomial():
    params = {
        "S": 105.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.015
    }

    for option in ["Call", "Put"]:
        bs_price = black_scholes_price(option, **params)

        binomial_price = binomial_tree_price(
            option, **params, steps=300, american=False
        )

        assert binomial_price == pytest.approx(bs_price, abs=0.05)


def test_american_put():
    params = {
        "S": 75.0,
        "K": 100.0,
        "T": 1.0,
        "r": 0.08,
        "sigma": 0.25,
        "q": 0.0
    }

    european = binomial_tree_price(
        "Put", **params, steps=200, american=False
    )

    american = binomial_tree_price(
        "Put", **params, steps=200, american=True
    )

    intrinsic_value = max(params["K"] - params["S"], 0)

    assert american >= european
    assert american >= intrinsic_value


def test_american_call():
    params = {
        "S": 120.0,
        "K": 90.0,
        "T": 1.0,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.05
    }

    european = binomial_tree_price(
        "Call", **params, steps=200, american=False
    )

    american = binomial_tree_price(
        "Call", **params, steps=200, american=True
    )

    assert american >= european


def test_zero_expiry():
    call_price = binomial_tree_price(
        "Call", S=110, K=100, T=0,
        r=0.05, sigma=0.20, steps=50
    )

    put_price = binomial_tree_price(
        "Put", S=90, K=100, T=0,
        r=0.05, sigma=0.20, steps=50
    )

    assert call_price == pytest.approx(10.0)
    assert put_price == pytest.approx(10.0)


def test_zero_volatility():
    price = binomial_tree_price(
        "Call", S=105, K=100, T=1,
        r=0.05, sigma=0, q=0.015,
        steps=50, american=False
    )

    assert price >= 0


@pytest.mark.parametrize("kwargs", [
    {
        "option_type": "Call",
        "S": 100, "K": 100, "T": 1,
        "r": 0.05, "sigma": 0.2,
        "steps": 0
    },
    {
        "option_type": "Call",
        "S": 100, "K": 100, "T": 1,
        "r": 0.05, "sigma": 0.2,
        "steps": -10
    },
    {
        "option_type": "Call",
        "S": 100, "K": 100, "T": 1,
        "r": 0.05, "sigma": 0.2,
        "american": "yes"
    }
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        binomial_tree_price(**kwargs)