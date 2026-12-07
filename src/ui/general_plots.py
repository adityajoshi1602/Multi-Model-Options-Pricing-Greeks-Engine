import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.models.binomial_tree import binomial_tree_price
from src.models.black_scholes import black_scholes_price
from src.models.monte_carlo import monte_carlo_gbm


def _safe_pct_diff(value, benchmark):
    if abs(benchmark) < 1e-12:
        return None
    return abs(value - benchmark) / abs(benchmark) * 100


def render_price_comparison_chart(inputs, bs_price, bt_price, mc_res):
    fig, ax = plt.subplots(figsize=(8, 4))

    labels = [
        "Black-Scholes",
        "Binomial",
        "Monte Carlo"
    ]

    prices = [
        bs_price,
        bt_price,
        mc_res.price
    ]

    bars = ax.bar(labels, prices)

    for bar, price in zip(bars, prices):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            price,
            f"{price:.4f}",
            ha="center",
            va="bottom"
        )

    ax.set_title("Option Price Comparison")
    ax.set_ylabel("Option Price")
    ax.grid(axis="y", alpha=0.3)

    bt_diff = _safe_pct_diff(bt_price, bs_price)
    mc_diff = _safe_pct_diff(mc_res.price, bs_price)

    if bt_diff is not None and mc_diff is not None:
        ax.set_xlabel(
            f"Binomial Difference: {bt_diff:.2f}% | "
            f"Monte Carlo Difference: {mc_diff:.2f}%"
        )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_strike_sensitivity_chart(inputs):
    strikes = np.linspace(
        max(1.0, inputs.S * 0.6),
        inputs.S * 1.4,
        25
    )

    bs_prices = []
    bt_prices = []

    for strike in strikes:
        price1 = black_scholes_price(
            inputs.option_type,
            S=inputs.S,
            K=float(strike),
            T=inputs.T,
            r=inputs.r,
            sigma=inputs.sigma,
            q=inputs.q
        )
        bs_prices.append(price1)

        price2 = binomial_tree_price(
            inputs.option_type,
            S=inputs.S,
            K=float(strike),
            T=inputs.T,
            r=inputs.r,
            sigma=inputs.sigma,
            q=inputs.q,
            steps=inputs.steps,
            american=inputs.american,
            method=inputs.binomial_method
        )
        bt_prices.append(price2)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(strikes, bs_prices, label="Black-Scholes (European)")
    ax.plot(
        strikes,
        bt_prices,
        label=f"Binomial ({'American' if inputs.american else 'European'})"
    )

    title = "Strike Price Sensitivity"
    if inputs.american:
        title += " (American vs. European BS)"
    ax.set_title(title)
    ax.set_xlabel("Strike Price")
    ax.set_ylabel("Option Price")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_volatility_sensitivity_chart(inputs):
    volatilities = np.linspace(
        0.01,
        max(0.80, inputs.sigma * 2),
        25
    )

    bs_prices = []
    bt_prices = []

    for volatility in volatilities:
        price1 = black_scholes_price(
            inputs.option_type,
            S=inputs.S,
            K=inputs.K,
            T=inputs.T,
            r=inputs.r,
            sigma=float(volatility),
            q=inputs.q
        )
        bs_prices.append(price1)

        price2 = binomial_tree_price(
            inputs.option_type,
            S=inputs.S,
            K=inputs.K,
            T=inputs.T,
            r=inputs.r,
            sigma=float(volatility),
            q=inputs.q,
            steps=inputs.steps,
            american=inputs.american,
            method=inputs.binomial_method
        )
        bt_prices.append(price2)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(volatilities, bs_prices, label="Black-Scholes (European)")
    ax.plot(
        volatilities,
        bt_prices,
        label=f"Binomial ({'American' if inputs.american else 'European'})"
    )

    title = "Volatility Sensitivity"
    if inputs.american:
        title += " (American vs. European BS)"
    ax.set_title(title)
    ax.set_xlabel("Volatility")
    ax.set_ylabel("Option Price")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_expiry_sensitivity_chart(inputs):
    expiries = np.linspace(
        0.01,
        max(1.5, inputs.T * 2),
        25
    )

    bs_prices = []
    bt_prices = []

    for expiry in expiries:
        price1 = black_scholes_price(
            inputs.option_type,
            S=inputs.S,
            K=inputs.K,
            T=float(expiry),
            r=inputs.r,
            sigma=inputs.sigma,
            q=inputs.q
        )
        bs_prices.append(price1)

        price2 = binomial_tree_price(
            inputs.option_type,
            S=inputs.S,
            K=inputs.K,
            T=float(expiry),
            r=inputs.r,
            sigma=inputs.sigma,
            q=inputs.q,
            steps=inputs.steps,
            american=inputs.american,
            method=inputs.binomial_method
        )
        bt_prices.append(price2)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(expiries, bs_prices, label="Black-Scholes (European)")
    ax.plot(
        expiries,
        bt_prices,
        label=f"Binomial ({'American' if inputs.american else 'European'})"
    )

    title = "Expiry Time Sensitivity"
    if inputs.american:
        title += " (American vs. European BS)"
    ax.set_title(title)
    ax.set_xlabel("Time to Expiry (Years)")
    ax.set_ylabel("Option Price")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def _simulate_sample_paths(
    option_type: str,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    num_steps: int,
    seed: int,
    antithetic: bool,
    num_paths: int,
):
    path_res = monte_carlo_gbm(
        option_type,
        S=S,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        q=q,
        num_simulations=max(200, num_paths),
        num_steps=num_steps,
        seed=seed,
        antithetic=antithetic,
        return_paths=num_paths,
    )
    return path_res.sample_paths


def render_monte_carlo_paths_and_histogram(inputs, mc_res, bs_price):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monte Carlo Price Paths")

        num_paths = st.slider(
            "Paths to Display",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        )

        sample_paths = _simulate_sample_paths(
            inputs.option_type,
            S=inputs.S,
            K=inputs.K,
            T=inputs.T,
            r=inputs.r,
            sigma=inputs.sigma,
            q=inputs.q,
            num_steps=inputs.num_steps,
            seed=inputs.seed,
            antithetic=inputs.antithetic,
            num_paths=num_paths,
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        if sample_paths is not None:
            for path in sample_paths[:num_paths]:
                ax.plot(path)

        ax.set_title("Simulated Stock Price Paths")
        ax.set_xlabel("Time Steps")
        ax.set_ylabel("Stock Price")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Discounted Payoff Distribution")

        payoffs = np.asarray(mc_res.discounted_payoffs)

        if payoffs.size == 0:
            st.info("No discounted payoffs available to display.")
            return

        mean_value = float(np.mean(payoffs))
        std_value = float(np.std(payoffs, ddof=1)) if payoffs.size > 1 else 0.0

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.hist(
            payoffs,
            bins=30,
            edgecolor="black"
        )

        ax.axvline(
            mean_value,
            linestyle="--",
            label=f"Mean: {mean_value:.4f}"
        )

        ax.axvline(
            bs_price,
            linestyle=":",
            label=f"Black-Scholes: {bs_price:.4f}"
        )

        ax.set_title("Payoff Distribution")
        ax.set_xlabel("Discounted Payoff")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Mean", f"{mean_value:.4f}")
        c2.metric("Standard Deviation", f"{std_value:.4f}")
        c3.metric("Minimum", f"{float(np.min(payoffs)):.4f}")
        c4.metric("Maximum", f"{float(np.max(payoffs)):.4f}")