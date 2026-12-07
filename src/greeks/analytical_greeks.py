import math
from scipy.stats import norm

from src.utils.validation import validate_bs_inputs


def calculate_analytical_greeks(
    option_type, S, K, T, r, sigma, q=0.0
):

    opt = validate_bs_inputs(option_type, S, K, T, r, sigma, q)

    if T == 0 or sigma == 0:
        return {
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0
        }

    d1 = (
        math.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * math.sqrt(T))

    d2 = d1 - sigma * math.sqrt(T)

    discount_stock = math.exp(-q * T)
    discount_strike = math.exp(-r * T)

    Nd1 = norm.cdf(d1)
    Nd2 = norm.cdf(d2)
    Nminus_d1 = norm.cdf(-d1)
    Nminus_d2 = norm.cdf(-d2)
    pdf_d1 = norm.pdf(d1)

    gamma = discount_stock * pdf_d1 / (S * sigma * math.sqrt(T))
    vega = S * discount_stock * pdf_d1 * math.sqrt(T)

    if opt == "Call":
        delta = discount_stock * Nd1

        theta = (
            -(S * discount_stock * pdf_d1 * sigma) / (2 * math.sqrt(T))
            - r * K * discount_strike * Nd2
            + q * S * discount_stock * Nd1
        )

        rho = K * T * discount_strike * Nd2

    else:
        delta = discount_stock * (Nd1 - 1)

        theta = (
            -(S * discount_stock * pdf_d1 * sigma) / (2 * math.sqrt(T))
            + r * K * discount_strike * Nminus_d2
            - q * S * discount_stock * Nminus_d1
        )

        rho = -K * T * discount_strike * Nminus_d2

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
        "rho": float(rho)
    }