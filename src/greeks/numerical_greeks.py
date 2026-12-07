from typing import Optional
from typing import Literal

from src.models.binomial_tree import binomial_tree_price
from src.models.monte_carlo import generate_gbm_shocks, monte_carlo_gbm
from src.utils.validation import validate_bs_inputs

BinomialMethod = Literal["crr", "jarrow_rudd", "trigeorgis"]

def calculate_greeks(price_function, S, T, sigma, r, hr=1e-4):
    """Calculate Delta, Gamma, Theta, Vega and Rho."""

    if T == 0 or sigma == 0:
        return {
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0,
        }

    hs = max(0.01 * S, 1e-3)
    hv = max(0.01 * sigma, 1e-4)
    ht = min(1 / 365, 0.1 * T)

    def price(s=S, t=T, sig=sigma, rate=r):
        return price_function(s, t, sig, rate)

    # Base option price
    v0 = price()

    # Delta: sensitivity to stock price
    delta = (
        price(S + hs) - price(S - hs)
    ) / (2 * hs)

    # Gamma: sensitivity of Delta
    gamma = (
        price(S + hs) - 2 * v0 + price(S - hs)
    ) / hs**2

    # Vega: sensitivity to volatility
    vega = (
        price(sig=sigma + hv)
        - price(sig=max(sigma - hv, 1e-6))
    ) / (2 * hv)

    # Rho: sensitivity to interest rate
    rho = (
        price(rate=r + hr) - price(rate=r - hr)
    ) / (2 * hr)

    # Theta: sensitivity to passage of time
    theta = -(
        price(t=T + ht)
        - price(t=max(T - ht, 1e-6))
    ) / (2 * ht)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
        "rho": float(rho),
    }


def calculate_binomial_greeks(
    option_type,
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    steps=200,
    american=False,
    method: BinomialMethod = "crr",
):
    """Calculate the 5 Greeks using a Binomial Tree."""

    validate_bs_inputs(
        option_type, S, K, T, r, sigma, q
    )

    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")

    def price(s, t, sig, rate):
        return binomial_tree_price(
            option_type=option_type,
            S=s,
            K=K,
            T=t,
            r=rate,
            sigma=sig,
            q=q,
            steps=steps,
            american=american,
            method=method,
        )

    return calculate_greeks(price, S, T, sigma, r,hr=0.005)


def calculate_monte_carlo_greeks(
    option_type,
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    num_simulations=20000,
    num_steps=100,
    seed: Optional[int] = 42,
    antithetic=True,
):
    """Calculate the 5 Greeks using Monte Carlo simulation."""

    validate_bs_inputs(
        option_type, S, K, T, r, sigma, q
    )

    if not isinstance(num_simulations, int) or isinstance(num_simulations, bool) or num_simulations < 1:
        raise ValueError("num_simulations must be a positive integer")

    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")

    # Use the same random numbers for every calculation
    shocks = generate_gbm_shocks(
        num_simulations=num_simulations,
        num_steps=num_steps,
        seed=seed,
        antithetic=antithetic,
    )

    def price(s, t, sig, rate):
        return monte_carlo_gbm(
            option_type=option_type,
            S=s,
            K=K,
            T=t,
            r=rate,
            sigma=sig,
            q=q,
            random_numbers=shocks,
        ).price

    return calculate_greeks(price, S, T, sigma, r)
