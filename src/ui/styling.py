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


DEFAULT_INPUTS = EngineInputs(
    option_type="Call",
    S=105.0,
    K=100.0,
    T=1.0,
    r=0.05,
    q=0.015,
    sigma=0.20,
    binomial_method="crr",
    steps=200,
    american=False,
    num_simulations=20_000,
    num_steps=100,
    seed=42,
    antithetic=True,
)


def render_sidebar_inputs() -> EngineInputs:
    if "active_inputs" not in st.session_state:
        st.session_state["active_inputs"] = DEFAULT_INPUTS

    with st.sidebar:
        st.title("Model & Market Controls")

        if st.button("Reset Inputs", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.markdown("---")
        with st.form("pricing_form"):
            st.subheader("Contract & Market")
            option_type = st.selectbox("Option Type", ["Call", "Put"], key="opt_type")
            S = float(st.number_input("Spot Price (S)", min_value=0.01, value=105.0, step=1.0, key="spot"))
            K = float(st.number_input("Strike Price (K)", min_value=0.01, value=100.0, step=1.0, key="strike"))
            T = float(st.number_input("Time to Expiry (T, years)", min_value=0.0, value=1.0, step=0.05, key="expiry"))
            r = float(st.number_input("Risk-Free Rate (r)", value=0.05, step=0.005, format="%.4f", key="rate"))
            q = float(st.number_input("Dividend Yield (q)", value=0.015, step=0.005, format="%.4f", key="div_yield"))
            sigma = float(
                st.number_input("Volatility (sigma)", min_value=0.0, value=0.20, step=0.01, format="%.4f", key="vol")
            )

            st.markdown("---")
            st.subheader("Binomial Lattice")
            binomial_method: BinomialMethod = st.selectbox(  # type: ignore[assignment]
                "Lattice Method",
                ["crr", "jarrow_rudd", "trigeorgis"],
                key="binom_method",
            )
            steps = int(st.slider("Lattice Steps", min_value=10, max_value=800, value=200, step=10, key="binom_steps"))
            american = bool(st.checkbox("American Early Exercise", value=False, key="binom_american"))

            st.markdown("---")
            st.subheader("GBM Monte Carlo")
            num_simulations = int(
                st.number_input("Simulations", min_value=200, max_value=150_000, value=20_000, step=2_000, key="mc_sims")
            )
            num_steps = int(st.number_input("Time Steps", min_value=1, max_value=500, value=100, step=10, key="mc_steps"))
            seed = int(st.number_input("Random Seed", min_value=0, value=42, step=1, key="mc_seed"))
            antithetic = bool(st.checkbox("Antithetic Variates", value=True, key="mc_anti"))

            submitted = st.form_submit_button("Submit", use_container_width=True)

        if submitted:
            st.session_state["active_inputs"] = EngineInputs(
                option_type=option_type,
                S=S,
                K=K,
                T=T,
                r=r,
                q=q,
                sigma=sigma,
                binomial_method=binomial_method,
                steps=steps,
                american=american,
                num_simulations=num_simulations,
                num_steps=num_steps,
                seed=seed,
                antithetic=antithetic,
            )

        st.markdown("---")
        st.caption(
            "Top-5 Greeks tracked: Delta, Gamma, Theta, Vega, Rho. "
            "Theta uses calendar-time decay (-d/dT)."
        )

    return st.session_state["active_inputs"]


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
    """)