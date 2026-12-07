import argparse

from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.models.black_scholes import black_scholes_price


def run_black_scholes_report(
    option_type="Call",
    S=105.0,
    K=100.0,
    T=1.0,
    r=0.05,
    sigma=0.20,
    q=0.015
):
    price = black_scholes_price(option_type, S, K, T, r, sigma, q)

    greeks = calculate_analytical_greeks(
        option_type, S, K, T, r, sigma, q
    )

    print("\n=== Black-Scholes-Merton Engine ===")
    print(f"Option Type : European {option_type}")
    print(f"Stock Price : {S}")
    print(f"Strike Price: {K}")
    print(f"Expiry      : {T} years")
    print(f"Rate        : {r}")
    print(f"Volatility  : {sigma}")
    print(f"Dividend    : {q}")
    print(f"Option Price: {price:.6f}")

    print("\n=== Option Greeks ===")

    for name in ["delta", "gamma", "theta", "vega", "rho"]:
        print(f"{name.capitalize():<10}: {greeks[name]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--type", default="Call", choices=["Call", "Put"])
    parser.add_argument("--spot", type=float, default=105.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--expiry", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--vol", type=float, default=0.20)
    parser.add_argument("--div", type=float, default=0.015)

    args = parser.parse_args()

    run_black_scholes_report(
        args.type,
        args.spot,
        args.strike,
        args.expiry,
        args.rate,
        args.vol,
        args.div
    )