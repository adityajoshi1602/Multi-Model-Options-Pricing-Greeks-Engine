
from dataclasses import dataclass
from typing import Optional
import numpy as np
import math

from src.utils.validation import validate_bs_inputs

def _intrinsic_value(option_type, S, K):
    if option_type == "Call":
        return max(S - K, 0.0)
    else:
        return max(K - S, 0.0)


@dataclass(frozen=True)
class MonteCarloResult:
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    discounted_payoffs: np.ndarray
    sample_paths: Optional[np.ndarray] = None


def generate_gbm_shocks(num_simulations, num_steps, seed=42, antithetic=True):

    if num_simulations < 1 or num_steps < 1:
        raise ValueError("Simulation count and steps must be positive.")

    rng = np.random.default_rng(seed)

    if antithetic and num_simulations > 1:

        half = (num_simulations + 1) // 2

        z = rng.standard_normal((half, num_steps))

        shocks = np.vstack((z, -z))

        return shocks[:num_simulations]

    return rng.standard_normal((num_simulations, num_steps))


def monte_carlo_gbm(
    option_type,
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    num_simulations=10000,
    num_steps=252,
    seed=42,
    antithetic=True,
    random_numbers=None,
    return_paths=0
):

    opt = validate_bs_inputs(
        option_type=option_type,
        spot=S,
        strike=K,
        time_to_expiry=T,
        rate=r,
        volatility=sigma,
        dividend_yield=q
    )

    if num_simulations < 1 or num_steps < 1:
        raise ValueError("Simulation count and steps must be positive.")

    if return_paths < 0:
        raise ValueError("return_paths cannot be negative.")

    if T == 0:

        payoff = float(_intrinsic_value(opt, S, K))

        payoffs = np.full(num_simulations, payoff)

        paths = None

        if return_paths > 0:
            paths = np.full((min(return_paths, num_simulations), 1), S)

        return MonteCarloResult(
            price=payoff,
            std_error=0.0,
            ci_lower=payoff,
            ci_upper=payoff,
            discounted_payoffs=payoffs,
            sample_paths=paths
        )

    if random_numbers is None:

        shocks = generate_gbm_shocks(
            num_simulations,
            num_steps,
            seed,
            antithetic
        )

    else:

        shocks = np.asarray(random_numbers, dtype=float)

        if shocks.ndim != 2 or min(shocks.shape) < 1:
            raise ValueError("random_numbers must be a non-empty 2D array.")

    n_sims, n_steps = shocks.shape

    dt = T / n_steps

    drift = (r - q - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)

    log_returns = drift + diffusion * shocks

    paths = None

    if return_paths > 0:

        n = min(return_paths, n_sims)

        stock_paths = S * np.exp(
            np.cumsum(log_returns[:n], axis=1)
        )

        paths = np.column_stack((
            np.full(n, S),
            stock_paths
        ))

    final_prices = S * np.exp(
        np.sum(log_returns, axis=1)
    )

    if opt == "Call":
        payoffs = np.maximum(final_prices - K, 0)
    else:
        payoffs = np.maximum(K - final_prices, 0)

    discounted_payoffs = np.exp(-r * T) * payoffs
    price = float(np.mean(discounted_payoffs))

    if n_sims > 1:
        std_error = float(
            np.std(discounted_payoffs, ddof=1) / np.sqrt(n_sims)
        )
    else:
        std_error = 0.0

    margin = 1.96 * std_error

    return MonteCarloResult(
        price=price,
        std_error=std_error,
        ci_lower=max(price - margin, 0.0),
        ci_upper=price + margin,
        discounted_payoffs=discounted_payoffs,
        sample_paths=paths
    )
