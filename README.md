# Multi-Model Options Pricing & Greeks Engine

A Python quantitative options pricing and risk sensitivity engine paired with a stateless **Streamlit Analysis Lab** (`app.py`, live at [Multi-Model Options Pricing & Greeks Engine](https://multi-model-options-pricing-greeks-engine.streamlit.app/)) and a **CLI runner** (`main.py`).

The core objective of this repository is the **Python pricing and Greeks engine** in `src/`, which values European and American Call/Put options across analytical, lattice, and stochastic simulation models, computes the **top 5 Greeks** (`Delta`, `Gamma`, `Theta`, `Vega`, `Rho`), and feeds an in-memory Streamlit interface with **no login, no database, and no saved chart images on disk**—refreshing the browser resets everything cleanly.

---

## Core Focus: Pricing & Greeks Engine (`src/`)

- **Black-Scholes-Merton Model (`src/models/black_scholes.py`):** Closed-form European Call and Put valuation supporting continuous dividend yield $q$, spot price $S$, strike $K$, risk-free rate $r$, volatility $\sigma$, and time to expiration $T$, with edge-case handling at $T = 0$ and $\sigma = 0$.
- **Binomial Lattice Trees (`src/models/binomial_tree.py`):** Recombining discrete-time trees supporting **Cox-Ross-Rubinstein (`crr`)**, **Jarrow-Rudd (`jarrow_rudd`)**, and **Trigeorgis (`trigeorgis`)** parameterizations for both **European** and **American** early-exercise contracts.
- **Vectorized GBM Monte Carlo (`src/models/monte_carlo.py`):** NumPy-vectorized Geometric Brownian Motion simulation with **antithetic variates**, deterministic seeding, standard error estimation, and 95% confidence intervals.
- **Top-5 Greeks (`src/greeks/analytical_greeks.py` & `src/greeks/numerical_greeks.py`):** Computes **Delta** ($\Delta$), **Gamma** ($\Gamma$), **Theta** ($\Theta$), **Vega** ($\mathcal{V}$), and **Rho** ($\rho$) analytically via closed-form Black-Scholes derivatives and numerically via binomial trees and Common Random Numbers (CRN) Monte Carlo.

---

## Project Structure

```text
Multi-Model Options Pricing & Greeks Engine/
├── app.py                        # Stateless in-memory Streamlit UI entry point
├── main.py                       # Unified CLI runner for BS, Binomial, and GBM MC
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── src/
│   ├── models/
│   │   ├── black_scholes.py      # Analytical Black-Scholes-Merton pricing
│   │   ├── binomial_tree.py      # CRR, Jarrow-Rudd, and Trigeorgis trees (EU & US)
│   │   └── monte_carlo.py        # Vectorized GBM Monte Carlo simulation
│   ├── greeks/
│   │   ├── analytical_greeks.py  # Closed-form top-5 Greeks
│   │   └── numerical_greeks.py   # Binomial & CRN Monte Carlo numerical Greeks
│   └── ui/
│       ├── styling.py            # Page config, sidebar form, Submit/Reset state, Model Info
│       ├── general_plots.py      # Price comparisons, K/sigma/T sweeps, MC paths & histogram
│       └── greeks_plots.py       # Top-5 Greeks table, bar comparisons, and 3D Plotly surface
└── tests/                        # Pytest unit and convergence tests
```

---

## Mathematical Formulation

### 1. Black-Scholes-Merton Model

The European Call and Put prices are:

$$
C = Se^{-qT}N(d_1) - Ke^{-rT}N(d_2)
$$

$$
P = Ke^{-rT}N(-d_2) - Se^{-qT}N(-d_1)
$$

where:

$$
d_1 = \frac{\ln(S/K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}
$$

### 2. Binomial Lattice Models

Over $N$ steps of length $\Delta t = T/N$, backward induction discounts expected node values:

$$
V_{i,j} = e^{-r\Delta t}\left[pV_{i+1,j+1} + (1 - p)V_{i+1,j}\right]
$$

The binomial parameterizations are:

| Method                      | Up Factor ($u$)                                                                      | Down Factor ($d$)                                                   | Risk-Neutral Probability ($p$)                                         |
| :-------------------------- | :----------------------------------------------------------------------------------- | :------------------------------------------------------------------ | :--------------------------------------------------------------------- |
| CRR (`crr`)                 | $e^{\sigma\sqrt{\Delta t}}$                                                          | $1/u$                                                               | $\dfrac{e^{(r-q)\Delta t} - d}{u - d}$                                 |
| Jarrow-Rudd (`jarrow_rudd`) | $e^{(r - q - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}}$                  | $e^{(r - q - \frac{1}{2}\sigma^2)\Delta t - \sigma\sqrt{\Delta t}}$ | $0.5$                                                                  |
| Trigeorgis (`trigeorgis`)   | $e^{\sqrt{\sigma^2\Delta t + \left((r - q - \frac{1}{2}\sigma^2)\Delta t\right)^2}}$ | $1/u$                                                               | $\dfrac{1}{2} + \dfrac{(r - q - \frac{1}{2}\sigma^2)\Delta t}{2\ln u}$ |

For American options, each node takes the maximum of the hold value and intrinsic value:

$$
V_{i,j} = \max\left(V_{i,j}^{\text{hold}},\ \text{Intrinsic}(S_{i,j})\right)
$$

### 3. Geometric Brownian Motion (GBM) Monte Carlo

The model simulates $M$ asset trajectories across $N_{\text{steps}}$ intervals, where $\Delta t = T/N_{\text{steps}}$:

$$
S_{t+\Delta t} = S_t\exp\left(\left(r - q - \frac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\ Z_t \right), \qquad Z_t \sim \mathcal{N}(0, 1)
$$

With discounted terminal payoffs:

$$
Y_i = e^{-rT}\,\text{Payoff}\left(S_T^{(i)}\right)
$$

The Monte Carlo estimate, standard error, and 95% confidence interval are:

$$
\widehat{V} = \frac{1}{M}\sum_{i=1}^{M}Y_i, \qquad SE = \frac{s_Y}{\sqrt{M}}, \qquad 95\%\text{ CI} = \widehat{V} \pm 1.96\,SE
$$

### 4. Top-5 Greeks

| Greek                | Definition                                              | Analytical Formula (European)                                                                                                                                                     |
| :------------------- | :------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Delta ($\Delta$)     | $\dfrac{\partial V}{\partial S}$                        | Call: $e^{-qT}N(d_1)$<br>Put: $e^{-qT}(N(d_1) - 1)$                                                                                                                               |
| Gamma ($\Gamma$)     | $\dfrac{\partial^2 V}{\partial S^2}$                    | $\dfrac{e^{-qT}N'(d_1)}{S\sigma\sqrt{T}}$                                                                                                                                         |
| Theta ($\Theta$)     | $-\dfrac{\partial V}{\partial T}$ (calendar-time decay) | Call: $-\dfrac{S\sigma e^{-qT}N'(d_1)}{2\sqrt{T}} - rKe^{-rT}N(d_2) + qSe^{-qT}N(d_1)$<br>Put: $-\dfrac{S\sigma e^{-qT}N'(d_1)}{2\sqrt{T}} + rKe^{-rT}N(-d_2) - qSe^{-qT}N(-d_1)$ |
| Vega ($\mathcal{V}$) | $\dfrac{\partial V}{\partial\sigma}$                    | $Se^{-qT}N'(d_1)\sqrt{T}$                                                                                                                                                         |
| Rho ($\rho$)         | $\dfrac{\partial V}{\partial r}$                        | Call: $KTe^{-rT}N(d_2)$<br>Put: $-KTe^{-rT}N(-d_2)$                                                                                                                               |

---

## Setup & Running Locally

- **Hosted App:** [https://multi-model-options-pricing-greeks-engine.streamlit.app/](https://multi-model-options-pricing-greeks-engine.streamlit.app/)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit Analysis Lab (`app.py`)

```bash
streamlit run app.py
```

Opens with default parameters (Call, $S = 105$, $K = 100$, $T = 1.0$, $r = 0.05$, $q = 0.015$, $\sigma = 0.20$).

Edits in the sidebar apply when you click **Submit**; clicking **Reset Inputs** or refreshing the browser resets everything cleanly in memory with no saved files or user accounts.

### Run the CLI (`main.py`) and Tests (`pytest`)

```bash
python main.py
python main.py --model binomial --binomial-method trigeorgis --american --type Put --spot 85 --strike 100
python main.py --model mc --sims 30000 --seed 42
pytest -v
```
