from dataclasses import dataclass
import streamlit as st

from src.models.binomial_tree import BinomialMethod


@dataclass(frozen=True)
class EngineInputs:
    option_type: str
    S: float
    K: float
    T: float
    r: float
    q: float
    sigma: float
    binomial_method: BinomialMethod
    steps: int
    american: bool
    num_simulations: int
    num_steps: int
    seed: int
    antithetic: bool


def configure_page(title="Options Pricing & Greeks Lab"):
    st.set_page_config(page_title=title, layout="wide")


def render_app_header():
    st.title("Options Pricing & Greeks Analysis Lab")
    st.write("Calculate option prices and Greeks using different pricing models.")


def render_sidebar_inputs():

    with st.sidebar:
        st.title("Model & Market Controls")

        if st.button("Reset Inputs"):
            st.session_state.clear()
            st.rerun()

        st.subheader("Contract & Market")

        option_type = st.selectbox("Option Type", ["Call", "Put"])

        S = st.number_input("Spot Price", min_value=0.01, value=105.0)
        K = st.number_input("Strike Price", min_value=0.01, value=100.0)
        T = st.number_input("Time to Expiry", min_value=0.0, value=1.0)

        r = st.number_input("Risk-Free Rate", value=0.05)
        q = st.number_input("Dividend Yield", value=0.015)
        sigma = st.number_input("Volatility", min_value=0.0, value=0.20)

        st.markdown("---")

        st.subheader("Binomial Lattice")

        binomial_method = st.selectbox(
            "Lattice Method",
            ["crr", "jarrow_rudd", "trigeorgis"]
        )

        steps = st.slider(
            "Lattice Steps",
            min_value=10,
            max_value=800,
            value=200
        )

        american = st.checkbox("American Early Exercise")

        st.markdown("---")

        st.subheader("GBM Monte Carlo")

        num_simulations = st.number_input(
            "Number of Simulations",
            min_value=200,
            max_value=150000,
            value=20000
        )

        num_steps = st.number_input(
            "Number of Time Steps",
            min_value=1,
            max_value=500,
            value=100
        )

        seed = st.number_input("Random Seed", min_value=0, value=42)

        antithetic = st.checkbox(
            "Use Antithetic Variates",
            value=True
        )

        st.markdown("---")

        st.caption(
            "The five Greeks are Delta, Gamma, Theta, Vega and Rho."
        )

    return EngineInputs(
        option_type=option_type,
        S=float(S),
        K=float(K),
        T=float(T),
        r=float(r),
        q=float(q),
        sigma=float(sigma),
        binomial_method=binomial_method,
        steps=int(steps),
        american=american,
        num_simulations=int(num_simulations),
        num_steps=int(num_steps),
        seed=int(seed),
        antithetic=antithetic
    )


def render_help_section():

    st.subheader("Model Information")

    st.markdown("""
    ### Pricing Models

    - **Black-Scholes:** Calculates European option prices using a mathematical formula.
    - **Binomial Tree:** Calculates option prices using a tree structure.
    - **Monte Carlo:** Calculates option prices using random simulations.

    ### Greeks

    The application calculates five important Greeks:

    - **Delta:** Measures how much the option price changes when the stock price changes.
    - **Gamma:** Measures how much Delta changes.
    - **Theta:** Measures the effect of time on the option price.
    - **Vega:** Measures the effect of volatility on the option price.
    - **Rho:** Measures the effect of interest rates on the option price.

    ### Session Information

    - All calculations are performed in memory.
    - No database or login is required.
    - Charts are not permanently saved.
    - Refreshing the page resets the application.
    """)