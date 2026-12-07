import math
import numpy as np
from typing import Literal
from src.utils.validation import validate_bs_inputs

def _intrinsic_value(option_type, S, K):
    if option_type == "Call":
        return max(S - K, 0.0)
    else:
        return max(K - S, 0.0)


BinomialMethod = Literal["crr", "jarrow_rudd", "trigeorgis"]

def binomial_tree_price(
    option_type,
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    steps=200,
    american=False,
    method="crr"
):
    """
    Price European or American options using a binomial tree.

    Methods:
        crr          : Cox-Ross-Rubinstein
        jarrow_rudd  : Jarrow-Rudd
        trigeorgis   : Trigeorgis
    """

    opt = validate_bs_inputs(
        option_type=option_type,
        spot=S,
        strike=K,
        time_to_expiry=T,
        rate=r,
        volatility=sigma,
        dividend_yield=q
    )

    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer.")

    if not isinstance(american, bool):
        raise ValueError("american must be True or False.")

    method = method.lower()

    if method not in ("crr", "jarrow_rudd", "trigeorgis"):
        raise ValueError("Invalid binomial method.")

    if T == 0:
        return float(_intrinsic_value(opt, S, K))

    dt = T / steps
    discount = math.exp(-r * dt)

    mu = r - q
    drift = (mu - 0.5 * sigma**2) * dt

    if sigma == 0:
        u = math.exp(mu * dt)
        d = u
        p = 0.5

    elif method == "crr":
        u = math.exp(sigma * math.sqrt(dt))
        d = 1 / u
        p = (math.exp(mu * dt) - d) / (u - d)

    elif method == "jarrow_rudd":
        u = math.exp(drift + sigma * math.sqrt(dt))
        d = math.exp(drift - sigma * math.sqrt(dt))
        p = 0.5

    else:  # Trigeorgis
        lam = math.sqrt(sigma**2 * dt + drift**2)
        u = math.exp(lam)
        d = math.exp(-lam)
        p = 0.5 + drift / (2 * lam)

    if not 0 <= p <= 1:
        raise ValueError(
            "Invalid risk-neutral probability. Increase steps."
        )

    j = np.arange(steps + 1)

    stock_prices = S * (d**j) * (u**(steps - j))

    if opt == "Call":
        option_values = np.maximum(stock_prices - K, 0)
    else:
        option_values = np.maximum(K - stock_prices, 0)

    for i in range(steps - 1, -1, -1):

        continuation = discount * (
            p * option_values[:-1]
            + (1 - p) * option_values[1:]
        )

        if american:
            j = np.arange(i + 1)

            stock_prices = S * (d**j) * (u**(i - j))

            if opt == "Call":
                exercise_value = np.maximum(stock_prices - K, 0)
            else:
                exercise_value = np.maximum(K - stock_prices, 0)

            option_values = np.maximum(
                continuation,
                exercise_value
            )

        else:
            option_values = continuation

    return float(max(option_values[0], 0))
