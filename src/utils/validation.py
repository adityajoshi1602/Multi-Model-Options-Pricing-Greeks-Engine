from typing import Literal
from math import isfinite

OptionType = Literal["Call", "Put"]

def normalize_option_type(option_type: str) -> OptionType:
    option_type = option_type.strip().lower()

    if option_type == "call":
        return "Call"
    elif option_type == "put":
        return "Put"
    else:
        raise ValueError("Option type must be Call or Put")


def validate_bs_inputs(
    option_type: str,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0
) -> OptionType:

    option_type = normalize_option_type(option_type)

    values = [spot, strike, time_to_expiry, rate, volatility, dividend_yield]

    for value in values:
        if not isfinite(value):
            raise ValueError("All inputs must be valid finite numbers")

    if spot <= 0:
        raise ValueError("Stock price must be greater than zero")

    if strike <= 0:
        raise ValueError("Strike price must be greater than zero")

    if time_to_expiry < 0:
        raise ValueError("Time cannot be negative")

    if volatility < 0:
        raise ValueError("Volatility cannot be negative")

    return option_type