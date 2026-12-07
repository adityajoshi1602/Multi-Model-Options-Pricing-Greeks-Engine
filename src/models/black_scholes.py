import numpy as np
from scipy.stats import norm

from src.utils.validation import validate_bs_inputs


def black_scholes_price(option_type, S, K, T, r, sigma, q=0.0):

    option_type = validate_bs_inputs(
        option_type, S, K, T, r, sigma, q
    )

    if T == 0:
        if option_type == "Call":
            return max(S - K, 0)
        else:
            return max(K - S, 0)

    stock = S * np.exp(-q * T)
    strike = K * np.exp(-r * T)

    if sigma == 0:
        if option_type == "Call":
            return max(stock - strike, 0)
        else:
            return max(strike - stock, 0)

    d1 = (
        np.log(S / K) + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "Call":
        price = stock * norm.cdf(d1) - strike * norm.cdf(d2)

    else:
        price = strike * norm.cdf(-d2) - stock * norm.cdf(-d1)

    return float(max(price, 0))