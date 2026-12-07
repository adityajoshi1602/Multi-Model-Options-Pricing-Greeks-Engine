
import argparse

from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.greeks.numerical_greeks import (
    calculate_binomial_greeks,
    calculate_monte_carlo_greeks,
)
from src.models.binomial_tree import binomial_tree_price
from src.models.black_scholes import black_scholes_price
from src.models.monte_carlo import monte_carlo_gbm


def run_engine_report(
    model="all",
    option_type="Call",
    S=105.0,
    K=100.0,
    T=1.0,
    r=0.05,
    sigma=0.20,
    q=0.015,
    steps=200,
    american=False,
    binomial_method="crr",
    num_simulations=20000,
    num_steps=100,
    seed=42,
    antithetic=True,
):
    model = model.lower()
    option_type = option_type.capitalize()

    print("\n=== Options Pricing Engine ===")
    print(f"Option: {option_type}")
    print(f"S={S}, K={K}, T={T}, r={r}, sigma={sigma}, q={q}\n")

    if model in ("all", "bs", "black_scholes"):
        price = black_scholes_price(
            option_type, S, K, T, r, sigma, q
        )
        greeks = calculate_analytical_greeks(
            option_type, S, K, T, r, sigma, q
        )

        print("[Black-Scholes]")
        print(f"Price: {price:.6f}")
        print("Greeks:", {k: round(v, 6) for k, v in greeks.items()})
        print()

    if model in ("all", "binomial", "tree"):
        price = binomial_tree_price(
            option_type, S, K, T, r, sigma,
            q=q,
            steps=steps,
            american=american,
            method=binomial_method,
        )
        greeks = calculate_binomial_greeks(
            option_type, S, K, T, r, sigma,
            q=q,
            steps=steps,
            american=american,
            method=binomial_method,
        )

        print(f"[Binomial Tree - {binomial_method.upper()}]")
        print(f"Price: {price:.6f}")
        print("Greeks:", {k: round(v, 6) for k, v in greeks.items()})
        print()

    if model in ("all", "mc", "monte_carlo"):
        result = monte_carlo_gbm(
            option_type, S, K, T, r, sigma,
            q=q,
            num_simulations=num_simulations,
            num_steps=num_steps,
            seed=seed,
            antithetic=antithetic,
        )
        greeks = calculate_monte_carlo_greeks(
            option_type, S, K, T, r, sigma,
            q=q,
            num_simulations=num_simulations,
            num_steps=num_steps,
            seed=seed,
            antithetic=antithetic,
        )

        print("[Monte Carlo]")
        print(f"Price: {result.price:.6f}")
        print(f"Standard Error: {result.std_error:.6f}")
        print(f"95% CI: [{result.ci_lower:.6f}, {result.ci_upper:.6f}]")
        print("Greeks:", {k: round(v, 6) for k, v in greeks.items()})
        print()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Options Pricing and Greeks Engine"
    )

    parser.add_argument("--model", default="all",
                        choices=["all", "bs", "binomial", "mc"])
    parser.add_argument("--type", dest="option_type", default="Call",
                        choices=["Call", "Put", "call", "put"])
    parser.add_argument("--spot", type=float, default=105.0)
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--expiry", type=float, default=1.0)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--vol", type=float, default=0.20)
    parser.add_argument("--div", type=float, default=0.015)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--american", action="store_true")
    parser.add_argument("--binomial-method", default="crr",
                        choices=["crr", "jarrow_rudd", "trigeorgis"])
    parser.add_argument("--sims", type=int, default=20000)
    parser.add_argument("--mc-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-antithetic", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_engine_report(
        model=args.model,
        option_type=args.option_type,
        S=args.spot,
        K=args.strike,
        T=args.expiry,
        r=args.rate,
        sigma=args.vol,
        q=args.div,
        steps=args.steps,
        american=args.american,
        binomial_method=args.binomial_method,
        num_simulations=args.sims,
        num_steps=args.mc_steps,
        seed=args.seed,
        antithetic=not args.no_antithetic,
    )
