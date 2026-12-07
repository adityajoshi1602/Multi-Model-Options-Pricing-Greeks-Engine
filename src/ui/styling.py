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


def _initialize_form_defaults():
    defaults_map = {
        "opt_type": DEFAULT_INPUTS.option_type,
        "spot": DEFAULT_INPUTS.S,
        "strike": DEFAULT_INPUTS.K,
        "expiry": DEFAULT_INPUTS.T,
        "rate": DEFAULT_INPUTS.r,
        "div_yield": DEFAULT_INPUTS.q,
        "vol": DEFAULT_INPUTS.sigma,
        "binom_method": DEFAULT_INPUTS.binomial_method,
        "binom_steps": DEFAULT_INPUTS.steps,
        "binom_american": DEFAULT_INPUTS.american,
        "mc_sims": DEFAULT_INPUTS.num_simulations,
        "mc_steps": DEFAULT_INPUTS.num_steps,
        "mc_seed": DEFAULT_INPUTS.seed,
        "mc_anti": DEFAULT_INPUTS.antithetic,
    }
    for key, val in defaults_map.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar_inputs() -> EngineInputs:
    if "active_inputs" not in st.session_state:
        st.session_state["active_inputs"] = DEFAULT_INPUTS

    _initialize_form_defaults()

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
            S = float(st.number_input("Spot Price (S)", min_value=0.01, step=1.0, key="spot"))
            K = float(st.number_input("Strike Price (K)", min_value=0.01, step=1.0, key="strike"))
            T = float(st.number_input("Time to Expiry (T, years)", min_value=0.0, step=0.05, key="expiry"))
            r = float(st.number_input("Risk-Free Rate (r)", step=0.005, format="%.4f", key="rate"))
            q = float(st.number_input("Dividend Yield (q)", step=0.005, format="%.4f", key="div_yield"))
            sigma = float(
                st.number_input("Volatility (sigma)", min_value=0.0, step=0.01, format="%.4f", key="vol")
            )

            st.markdown("---")
            st.subheader("Binomial Lattice")
            binomial_method: BinomialMethod = st.selectbox(  # type: ignore[assignment]
                "Lattice Method",
                ["crr", "jarrow_rudd", "trigeorgis"],
                key="binom_method",
            )
            steps = int(st.slider("Lattice Steps", min_value=10, max_value=800, step=10, key="binom_steps"))
            american = bool(st.checkbox("American Early Exercise", key="binom_american"))

            st.markdown("---")
            st.subheader("GBM Monte Carlo")
            num_simulations = int(
                st.number_input("Simulations", min_value=200, max_value=150_000, step=2_000, key="mc_sims")
            )
            num_steps = int(st.number_input("Time Steps", min_value=1, max_value=500, step=10, key="mc_steps"))
            seed = int(st.number_input("Random Seed", min_value=0, step=1, key="mc_seed"))
            antithetic = bool(st.checkbox("Antithetic Variates", key="mc_anti"))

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

    st.subheader("Model Information & Mathematical Methodology")

    st.markdown(r"""
    ### 1. Pricing Models

    All models price European (and American, for Binomial Trees) Call and Put contracts with continuous dividend yield $q$, spot price $S$, strike $K$, risk-free rate $r$, volatility $\sigma$, and time to expiration $T$ (in years).

    #### **Black-Scholes-Merton (Analytical Closed-Form)**
    Computes exact European option values under geometric Brownian motion with constant volatility and interest rates:
    $$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$
    $$P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$
    where $N(\cdot)$ is the standard normal cumulative distribution function and:
    $$d_1 = \frac{\ln(S / K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$
    * **What we do:** Handles edge cases cleanly ($T = 0$ returns intrinsic payoff; $\sigma = 0$ returns discounted forward intrinsic value) and serves as the analytical benchmark for comparing numerical convergence.

    ---

    #### **Binomial Lattice Tree (`CRR`, `Jarrow-Rudd`, `Trigeorgis`)**
    Discretizes time to expiration $T$ into $N$ equal steps of length $\Delta t = T / N$, building a recombining price tree where at each node the underlying moves up by factor $u$ or down by factor $d$ with risk-neutral probability $p$:
    $$V_{i,j} = e^{-r \Delta t} \left[ p \, V_{i+1, j+1} + (1 - p) \, V_{i+1, j} \right]$$
    * **Cox-Ross-Rubinstein (`crr`):** $u = e^{\sigma\sqrt{\Delta t}}, \; d = 1/u, \; p = \frac{e^{(r - q)\Delta t} - d}{u - d}$
    * **Jarrow-Rudd (`jarrow_rudd`):** Equal-probability drift-adjusted steps ($p = 0.5$) with $u = e^{(r - q - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}}$ and $d = e^{(r - q - \frac{1}{2}\sigma^2)\Delta t - \sigma\sqrt{\Delta t}}$
    * **Trigeorgis (`trigeorgis`):** Additive log-space symmetry with $u = e^{\sqrt{\sigma^2 \Delta t + ((r - q - \frac{1}{2}\sigma^2)\Delta t)^2}}$, $d = 1/u$, and $p = \frac{1}{2} + \frac{(r - q - \frac{1}{2}\sigma^2)\Delta t}{2\ln u}$
    * **What we do:** Uses backward induction from terminal payoff to $t = 0$. When **American Early Exercise** is enabled, each node compares continuation value against immediate exercise payoff ($\max(S_{i,j} - K, 0)$ for Calls; $\max(K - S_{i,j}, 0)$ for Puts).

    ---

    #### **Vectorized GBM Monte Carlo Simulation**
    Simulates $M$ risk-neutral asset price trajectories across $N_{\text{steps}}$ intervals ($\Delta t = T / N_{\text{steps}}$) using exact log-normal increments:
    $$S_{t + \Delta t} = S_t \exp\left( \left(r - q - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\, Z_t \right), \qquad Z_t \sim \mathcal{N}(0, 1)$$
    The option price is estimated as the discounted sample mean of terminal payoffs $Y_i = e^{-rT}\,\text{Payoff}(S_T^{(i)})$, along with standard error and 95% confidence interval:
    $$\hat{V} = \frac{1}{M}\sum_{i=1}^{M} Y_i, \qquad \text{SE} = \frac{s_Y}{\sqrt{M}}, \qquad \text{95\% CI} = \hat{V} \pm 1.96\,\text{SE}$$
    * **What we do:** Applies **antithetic variates** (pairing $Z$ with $-Z$) to reduce estimator variance and supports deterministic seeding for reproducible comparisons.

    ---

    ### 2. Top-5 First-Order Greeks

    The engine computes the five primary risk sensitivities analytically (via Black-Scholes closed-form derivatives) and numerically (via lattice node differences for Binomial Trees and **Common Random Numbers (CRN)** central finite differences for Monte Carlo):

    * **Delta ($\Delta = \frac{\partial V}{\partial S}$):** Sensitivity of option value to a \$1 change in spot price $S$.
      $$\Delta_{\text{Call}} = e^{-qT} N(d_1), \qquad \Delta_{\text{Put}} = e^{-qT}\big(N(d_1) - 1\big)$$

    * **Gamma ($\Gamma = \frac{\partial^2 V}{\partial S^2}$):** Rate of change of Delta with respect to spot price $S$ (identical for European Calls and Puts).
      $$\Gamma = \frac{e^{-qT} N'(d_1)}{S \sigma \sqrt{T}}, \qquad N'(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$$

    * **Theta ($\Theta = -\frac{\partial V}{\partial T}$):** Calendar-time decay per year as expiration approaches (negative values indicate value lost as time passes).
      $$\Theta_{\text{Call}} = -\frac{S \sigma e^{-qT} N'(d_1)}{2\sqrt{T}} - r K e^{-rT} N(d_2) + q S e^{-qT} N(d_1)$$
      $$\Theta_{\text{Put}} = -\frac{S \sigma e^{-qT} N'(d_1)}{2\sqrt{T}} + r K e^{-rT} N(-d_2) - q S e^{-qT} N(-d_1)$$

    * **Vega ($\mathcal{V} = \frac{\partial V}{\partial \sigma}$):** Sensitivity of option price to changes in implied volatility $\sigma$ (identical for European Calls and Puts).
      $$\mathcal{V} = S e^{-qT} N'(d_1) \sqrt{T}$$

    * **Rho ($\rho = \frac{\partial V}{\partial r}$):** Sensitivity of option price to changes in the continuously compounded risk-free interest rate $r$.
      $$\rho_{\text{Call}} = K T e^{-rT} N(d_2), \qquad \rho_{\text{Put}} = -K T e^{-rT} N(-d_2)$$
    """)