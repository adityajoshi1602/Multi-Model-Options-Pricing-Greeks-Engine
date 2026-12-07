import math

from src.utils.validation import validate_bs_inputs

def _intrinsic_value(option_type, S, K):
    if option_type == "Call":
        return max(S - K, 0.0)
    else:
        return max(K - S, 0.0)

def validate_binomial_inputs(
    option_type, S, K, T, r, sigma,
    q=0.0, steps=200, american=False
):
    opt = validate_bs_inputs(
        option_type=option_type,
        spot=S,
        strike=K,
        time_to_expiry=T,
        rate=r,
        volatility=sigma,
        dividend_yield=q,
    )

    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer.")

    if not isinstance(american, bool):
        raise ValueError("american must be True or False.")

    return opt


def binomial_tree_price(
    option_type, S, K, T, r, sigma,
    q=0.0, steps=200, american=False
):
    """
    Calculate the price of a European or American Call/Put option
    using the CRR Binomial Tree model.
    """

    opt = validate_binomial_inputs(
        option_type, S, K, T, r, sigma, q, steps, american
    )

    if T == 0:
        return float(_intrinsic_value(opt, S, K))

    dt = T / steps
    discount = math.exp(-r * dt)

    if sigma == 0:
        final_price = S * math.exp((r - q) * T)
        option_value = _intrinsic_value(opt, final_price, K)

        values = [option_value] * (steps + 1)

        for step in range(steps - 1, -1, -1):
            value = discount * values[0]

            if american:
                spot = S * math.exp((r - q) * step * dt)
                intrinsic = _intrinsic_value(opt, spot, K)
                value = max(value, intrinsic)

            values = [value] * (step + 1)

        return float(max(values[0], 0.0))

    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u

    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)

    if not 0 <= p <= 1:
        raise ValueError(
            "Invalid probability. Increase steps or adjust the inputs."
        )

    values = []
    for j in range(steps + 1):
        spot = S * (u ** (steps - j)) * (d ** j)
        payoff = _intrinsic_value(opt, spot, K)
        values.append(payoff)

    for step in range(steps - 1, -1, -1):
        new_values = []

        for j in range(step + 1):

            value = discount * (
                p * values[j] + (1 - p) * values[j + 1]
            )

            if american:
                spot = S * (u ** (step - j)) * (d ** j)
                intrinsic = _intrinsic_value(opt, spot, K)
                value = max(value, intrinsic)

            new_values.append(value)

        values = new_values

    return float(max(values[0], 0.0))