
import pytest

from src.models.binomial_tree import binomial_tree_price
from src.models.black_scholes import black_scholes_price


METHODS = ["crr", "jarrow_rudd", "trigeorgis"]

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("option_type", ["Call", "Put"])
def test_european_convergence(method, option_type):

    params = {
        "S": 105,
        "K": 100,
        "T": 1,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.015
    }

    bs_price = black_scholes_price(option_type, **params)

    tree_price = binomial_tree_price(
        option_type,
        **params,
        steps=300,
        method=method
    )

    assert tree_price == pytest.approx(bs_price, abs=0.05)


@pytest.mark.parametrize("method", METHODS)
def test_american_put(method):

    params = {
        "S": 75,
        "K": 100,
        "T": 1,
        "r": 0.08,
        "sigma": 0.25,
        "q": 0
    }

    european = binomial_tree_price(
        "Put", **params, steps=200, method=method
    )

    american = binomial_tree_price(
        "Put", **params, steps=200,
        american=True, method=method
    )

    assert american >= european
    assert american >= params["K"] - params["S"]


@pytest.mark.parametrize("method", METHODS)
def test_american_call(method):

    params = {
        "S": 120,
        "K": 90,
        "T": 1,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.05
    }

    european = binomial_tree_price(
        "Call", **params, steps=200, method=method
    )

    american = binomial_tree_price(
        "Call", **params, steps=200,
        american=True, method=method
    )

    assert american >= european


@pytest.mark.parametrize("method", METHODS)
def test_zero_expiry(method):

    call = binomial_tree_price(
        "Call", 110, 100, 0, 0.05, 0.20,
        q=0.01, steps=50, method=method
    )

    put = binomial_tree_price(
        "Put", 90, 100, 0, 0.05, 0.20,
        q=0.01, steps=50, method=method
    )

    assert call == pytest.approx(10)
    assert put == pytest.approx(10)


@pytest.mark.parametrize("method", METHODS)
def test_zero_volatility(method):

    params = {
        "S": 105,
        "K": 100,
        "T": 1,
        "r": 0.05,
        "sigma": 0,
        "q": 0.015
    }

    tree_price = binomial_tree_price(
        "Call", **params, steps=50, method=method
    )

    bs_price = black_scholes_price("Call", **params)

    assert tree_price == pytest.approx(bs_price, abs=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"option_type": "Call", "S": 100, "K": 100, "T": 1,
         "r": 0.05, "sigma": 0.2, "steps": 0},

        {"option_type": "Call", "S": 100, "K": 100, "T": 1,
         "r": 0.05, "sigma": 0.2, "steps": -10},

        {"option_type": "Call", "S": 100, "K": 100, "T": 1,
         "r": 0.05, "sigma": 0.2, "american": "yes"},

        {"option_type": "Call", "S": 100, "K": 100, "T": 1,
         "r": 0.05, "sigma": 0.2, "method": "leisen_reimer"},
    ]
)
def test_invalid_inputs(kwargs):

    with pytest.raises(ValueError):
        binomial_tree_price(**kwargs)
