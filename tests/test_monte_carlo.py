import pytest

from src.models.black_scholes import black_scholes_price
from src.models.monte_carlo import generate_gbm_shocks, monte_carlo_gbm


def test_reproducible_results():

    result1 = monte_carlo_gbm(
        "Call", 105, 100, 1, 0.05, 0.20, q=0.015,
        num_simulations=5000, num_steps=50, seed=123
    )

    result2 = monte_carlo_gbm(
        "Call", 105, 100, 1, 0.05, 0.20, q=0.015,
        num_simulations=5000, num_steps=50, seed=123
    )

    assert result1.price == result2.price
    assert result1.std_error == result2.std_error


def test_price_with_black_scholes():

    params = {
        "S": 105,
        "K": 100,
        "T": 1,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.015
    }

    for option in ["Call", "Put"]:

        bs_price = black_scholes_price(option, **params)

        mc_result = monte_carlo_gbm(
            option,
            **params,
            num_simulations=40000,
            num_steps=100,
            seed=42,
            antithetic=True
        )

        assert mc_result.ci_lower <= bs_price <= mc_result.ci_upper
        assert mc_result.price == pytest.approx(bs_price, abs=0.25)


def test_antithetic_sampling():

    params = {
        "S": 105,
        "K": 100,
        "T": 1,
        "r": 0.05,
        "sigma": 0.20,
        "q": 0.015
    }

    anti_result = monte_carlo_gbm(
        "Call", **params,
        num_simulations=10000,
        num_steps=50,
        seed=77,
        antithetic=True
    )

    shocks = generate_gbm_shocks(
        num_simulations=10000,
        num_steps=50,
        seed=77,
        antithetic=False
    )

    normal_result = monte_carlo_gbm(
        "Call", **params,
        num_simulations=10000,
        num_steps=50,
        random_numbers=shocks
    )

    assert anti_result.std_error < normal_result.std_error


def test_sample_paths_and_expiry():

    result = monte_carlo_gbm(
        "Call",
        S=105, K=100, T=1,
        r=0.05, sigma=0.20, q=0.015,
        num_simulations=200,
        num_steps=30,
        seed=99,
        return_paths=15
    )

    assert result.sample_paths is not None
    assert result.sample_paths.shape == (15, 31)
    assert pytest.approx(105) == result.sample_paths[:, 0]

    expiry = monte_carlo_gbm(
        "Put",
        S=92, K=100, T=0,
        r=0.05, sigma=0.20, q=0.015
    )

    assert expiry.price == pytest.approx(8)
    assert expiry.std_error == 0


@pytest.mark.parametrize(
    "params",
    [
        {
            "option_type": "Call",
            "S": 100, "K": 100, "T": 1,
            "r": 0.05, "sigma": 0.2,
            "num_simulations": 0
        },
        {
            "option_type": "Call",
            "S": 100, "K": 100, "T": 1,
            "r": 0.05, "sigma": 0.2,
            "num_steps": -5
        },
        {
            "option_type": "Call",
            "S": 100, "K": 100, "T": 1,
            "r": 0.05, "sigma": 0.2,
            "return_paths": -1
        }
    ]
)

def test_invalid_inputs(params):

    with pytest.raises(ValueError):
        monte_carlo_gbm(**params)