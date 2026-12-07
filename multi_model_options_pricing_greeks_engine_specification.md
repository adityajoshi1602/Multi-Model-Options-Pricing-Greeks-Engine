# Multi-Model Options Pricing & Greeks Engine

A full-stack quantitative finance workstation built with **Python (FastAPI + NumPy + SciPy)** and **React (TypeScript + Vite + Plotly.js)** for valuing European and American options across four pricing models, computing all 11 first- and second-order Greeks, and visualizing multidimensional sensitivity surfaces.

---

## 1. Project Overview

Rather than relying on a single pricing formula, this platform enables side-by-side valuation, convergence diagnostics, and risk analysis across four mathematical frameworks:

1. **Black-Scholes-Merton (BSM):** Closed-form analytical benchmark for European Calls and Puts with continuous dividend yield $q$.
2. **Cox-Ross-Rubinstein (CRR) Binomial Tree:** Discrete recombining lattice supporting both **European** and **American** (early-exercise) options.
3. **Geometric Brownian Motion (GBM) Monte Carlo:** Fully vectorized, seedable path simulation with antithetic variates, confidence intervals, and Common Random Numbers (CRN).
4. **Variance Gamma (VG) Jump Process:** Pure-jump Lévy model capturing return skewness ($\theta$) and excess kurtosis/fat tails ($\nu$) via Gamma-subordinated Brownian motion.

### Key Capabilities
* **Cross-Model Valuation & Error Diagnostics:** Compare prices, standard errors, 95% confidence intervals, early-exercise premiums ($\text{American} - \text{European}$), and percentage deviations against the analytical BSM benchmark.
* **Complete 11-Greek Sensitivity Engine:** Exact closed-form analytical 1st- and 2nd-order Greeks alongside CRN finite-difference Greeks for simulation and lattice engines.
* **Interactive Analytics Dashboard (React):**
  * 1D sensitivity curves across Spot ($S$), Strike ($K$), Volatility ($\sigma$), Time to Expiry ($T$), and VG parameters ($\theta, \nu$).
  * Sampled GBM vs. VG trajectory fan charts ($1\text{--}50$ paths) and discounted terminal payoff distributions.
  * Interactive 3D Plotly sensitivity surfaces for Delta, Gamma, Vega, Theta, and Rho.

---

## 2. System Architecture & Repository Layout

Numerical computation is decoupled from UI state management using a **FastAPI** backend and a **React + TypeScript** frontend:

```text
options-pricing-lab/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entry point, CORS & router registration
│   │   ├── schemas.py                   # Pydantic v2 request/response models & validation
│   │   ├── models/
│   │   │   ├── black_scholes.py         # Closed-form BSM price + zero-vol & zero-T limits
│   │   │   ├── binomial_tree.py         # Vectorized CRR lattice (European & American)
│   │   │   ├── monte_carlo.py           # Vectorized GBM MC, antithetic variates & path sampler
│   │   │   └── variance_gamma.py        # VG martingale drift, Gamma-subordinated MC & pricing
│   │   ├── greeks/
│   │   │   ├── analytical_greeks.py     # Exact closed-form 1st & 2nd order BSM Greeks
│   │   │   ├── numerical_greeks.py      # Central/mixed finite differences + CRN
│   │   │   └── comparator.py            # Unified Greek comparison builder & error diagnostics
│   │   └── analytics/
│   │       ├── sensitivities.py         # 1D parameter sweep generators
│   │       └── surfaces.py              # 50x50 3D Greek surface grid generator
│   ├── tests/
│   │   ├── test_black_scholes.py        # Put-call parity & deterministic boundary tests
│   │   ├── test_binomial_tree.py        # Convergence to BSM & American >= European bound
│   │   ├── test_monte_carlo.py          # Seed reproducibility, SE ~ 1/sqrt(N) & CRN checks
│   │   ├── test_variance_gamma.py       # Martingale drift & convergence to BSM as nu -> 0
│   │   └── test_greeks.py               # Analytical vs. numerical agreement across all 11 Greeks
│   └── requirements.txt
├── frontend/
│   ├── package.json
│   └── src/
│       ├── api/
│       │   └── pricingClient.ts         # Typed API client for /price, /greeks, /sweeps, /surface
│       ├── components/
│       │   ├── ParameterSidebar.tsx     # Interactive inputs with % -> decimal conversion
│       │   ├── ModelComparisonCards.tsx # BSM, Binomial, GBM MC & VG summary cards
│       │   ├── GreeksTable.tsx          # 1st & 2nd order Greek tables with convention tooltips
│       │   └── ModelNotesDrawer.tsx     # Model assumptions, math & limitations reference
│       └── charts/
│           ├── SensitivityCharts.tsx    # Multi-model 2D curves (S, K, sigma, T)
│           ├── PathFanChart.tsx         # Sampled GBM vs. VG trajectories
│           ├── PayoffHistogram.tsx      # Discounted payoff distribution + BSM marker
│           └── GreekSurface3D.tsx       # Interactive Plotly 3D surface explorer
└── PROJECT_SPEC.md
```

---

## 3. Input Parameters & Validation Rules

Percentage inputs entered in the React sidebar ($r, \sigma, q$) are normalized to decimals ($\text{value} / 100$) before transmission to the API:

| Parameter | Symbol | Default | Constraint | Description |
| :--- | :---: | :---: | :--- | :--- |
| Option Type | — | `Call` | `Call` \| `Put` | Vanilla contract payoff type |
| Exercise Style | — | `European` | `European` \| `American` | American early exercise supported on CRR Binomial Tree |
| Spot Price | $S$ | `105.0` | $S > 0$ | Current price of the underlying asset |
| Strike Price | $K$ | `100.0` | $K > 0$ | Predetermined exercise strike |
| Time to Expiry | $T$ | `1.0` | $T > 0$ | Remaining maturity in years |
| Risk-Free Rate | $r$ | `5.0%` (`0.05`) | $r \in \mathbb{R}$ | Annualized continuously compounded rate |
| Volatility | $\sigma$ | `20.0%` (`0.20`) | $\sigma \ge 0$ | Annualized return volatility ($\sigma = 0$ uses deterministic limit) |
| Dividend Yield | $q$ | `1.5%` (`0.015`) | $q \ge 0$ | Continuous dividend yield passed uniformly to all engines |
| Tree Steps | $N_{\text{steps}}$ | `200` | $10 \le N_{\text{steps}} \le 2000$ | Time discretization steps for the CRR lattice |
| MC Paths | $N_{\text{paths}}$ | `10,000` | $100 \le N_{\text{paths}} \le 500,000$ | Number of simulated trajectories |
| MC Time Steps | $M_{\text{steps}}$ | `252` | $1 \le M_{\text{steps}} \le 1000$ | Discretization grid per path |
| Random Seed | `seed` | `42` | $\text{seed} \ge 0$ | Deterministic seed for `np.random.default_rng(seed)` |
| VG Skewness | $\theta$ | `-0.14` | $1 - \theta\nu - \frac{1}{2}\sigma^2\nu > 0$ | Drift of the Gamma-subordinated Brownian motion |
| VG Variance Rate | $\nu$ | `0.20` | $\nu > 0$ | Variance rate of the Gamma subordinator (controls kurtosis) |

---

## 4. Mathematical Formulations

### 4.1 Black-Scholes-Merton (Analytical Benchmark)
Under risk-neutral Geometric Brownian Motion:
$$dS_t = (r - q)S_t\,dt + \sigma S_t\,dW_t^{\mathbb{Q}}$$

The closed-form European prices are:
$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$
$$P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$
where:
$$d_1 = \frac{\ln(S/K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

* **Zero-Volatility Limit ($\sigma = 0$):** Evaluates the exact discounted deterministic payoff without dividing by zero:
  $$C_{\sigma=0} = \max\left(S e^{-qT} - K e^{-rT},\, 0\right), \qquad P_{\sigma=0} = \max\left(K e^{-rT} - S e^{-qT},\, 0\right)$$

---

### 4.2 Cox-Ross-Rubinstein (CRR) Binomial Tree
Partitions $[0, T]$ into $N_{\text{steps}}$ intervals of width $\Delta t = T / N_{\text{steps}}$:
$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad p = \frac{e^{(r - q)\Delta t} - d}{u - d}$$

* **No-Arbitrage Guard:** Verifies $0 < p < 1$ prior to backward induction.
* **Terminal Payoff ($i = N_{\text{steps}}$):** For node $j \in \{0, \dots, N_{\text{steps}}\}$, $S_{N, j} = S_0 u^j d^{N - j}$ and:
  $$V_{N, j} = \begin{cases} \max(S_{N, j} - K, 0) & \text{Call} \\ \max(K - S_{N, j}, 0) & \text{Put} \end{cases}$$
* **Backward Induction ($i = N_{\text{steps}} - 1$ down to $0$):**
  $$V_{i, j}^{\text{cont}} = e^{-r\Delta t}\left[p V_{i+1, j+1} + (1 - p)V_{i+1, j}\right]$$
  * **European:** $V_{i, j} = V_{i, j}^{\text{cont}}$
  * **American:** $V_{i, j} = \max\left(V_{i, j}^{\text{cont}},\, \text{Intrinsic}(S_{i, j})\right)$

---

### 4.3 GBM Monte Carlo Simulation
Simulates $N_{\text{paths}}$ trajectories in a vectorized 2D NumPy matrix using exact log-normal increments over $\Delta t = T / M_{\text{steps}}$:
$$S_{t+\Delta t} = S_t \exp\left[\left(r - q - \frac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right], \qquad Z \sim \mathcal{N}(0, 1)$$

* **Antithetic Variates:** Pairs each standard normal draw $Z$ with $-Z$ to reduce estimator variance and eliminate sample-mean drift.
* **Estimator & Uncertainty:** Given discounted payoffs $Y_i = e^{-rT}\text{Payoff}(S_T^{(i)})$:
  $$\hat{V}_0 = \frac{1}{N}\sum_{i=1}^{N} Y_i, \qquad \text{SE} = \frac{s_Y}{\sqrt{N}}, \qquad \text{CI}_{95\%} = \hat{V}_0 \pm 1.96\,\text{SE}$$

---

### 4.4 Variance Gamma (VG) Jump Process
Replaces calendar time $t$ with a Gamma subordinator $G(t; 1, \nu)$ having unit mean rate ($\mathbb{E}[G(t)] = t$) and variance rate $\nu$ ($\text{Var}(G(t)) = \nu t$). Over each step $\Delta t$:
1. Sample Gamma time increment $\Delta G \sim \text{Gamma}\left(\text{shape} = \frac{\Delta t}{\nu},\, \text{scale} = \nu\right)$.
2. Sample standard normal $Z \sim \mathcal{N}(0, 1)$.
3. Compute subordinated jump increment:
   $$\Delta X = \theta\,\Delta G + \sigma\sqrt{\Delta G}\,Z$$
4. Apply the risk-neutral martingale convexity correction $\omega$:
   $$\omega = \frac{1}{\nu}\ln\left(1 - \theta\nu - \frac{1}{2}\sigma^2\nu\right)$$
5. Evolve the underlying asset price:
   $$S_{t+\Delta t} = S_t \exp\left[(r - q + \omega)\Delta t + \Delta X\right]$$

As $\nu \to 0$, $\Delta G \to \Delta t$ deterministically and the Variance Gamma process converges to Geometric Brownian Motion.

---

## 5. Option Greeks: Exact Formulas & Numerical Methods

Let $\phi(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ denote the standard normal PDF and $N(x)$ denote the standard normal CDF. All time derivatives follow the **calendar-time convention** ($\frac{\partial}{\partial t} = -\frac{\partial}{\partial T}$).

### 5.1 First-Order Analytical BSM Greeks (5)
1. **Delta ($\Delta = \frac{\partial V}{\partial S}$):**
   $$\Delta_{\text{Call}} = e^{-qT} N(d_1), \qquad \Delta_{\text{Put}} = e^{-qT}\left(N(d_1) - 1\right)$$
2. **Gamma ($\Gamma = \frac{\partial^2 V}{\partial S^2}$):**
   $$\Gamma = \frac{e^{-qT}\phi(d_1)}{S\sigma\sqrt{T}}$$
3. **Vega ($\mathcal{V} = \frac{\partial V}{\partial \sigma}$):**
   $$\mathcal{V} = S e^{-qT}\phi(d_1)\sqrt{T}$$
4. **Theta ($\Theta = -\frac{\partial V}{\partial T}$):**
   $$\Theta_{\text{Call}} = -\frac{S e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}} - r K e^{-rT} N(d_2) + q S e^{-qT} N(d_1)$$
   $$\Theta_{\text{Put}} = -\frac{S e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}} + r K e^{-rT} N(-d_2) - q S e^{-qT} N(-d_1)$$
5. **Rho ($\rho = \frac{\partial V}{\partial r}$):**
   $$\rho_{\text{Call}} = K T e^{-rT} N(d_2), \qquad \rho_{\text{Put}} = -K T e^{-rT} N(-d_2)$$

### 5.2 Second-Order Analytical BSM Greeks (6)
6. **Charm ($\frac{\partial \Delta}{\partial t} = -\frac{\partial \Delta}{\partial T}$):**
   $$\text{Charm}_{\text{Call}} = q e^{-qT} N(d_1) - e^{-qT}\phi(d_1)\frac{2(r - q)T - d_2\sigma\sqrt{T}}{2T\sigma\sqrt{T}}, \qquad \text{Charm}_{\text{Put}} = \text{Charm}_{\text{Call}} - q e^{-qT}$$
7. **Speed ($\frac{\partial \Gamma}{\partial S}$):**
   $$\text{Speed} = -\frac{\Gamma}{S}\left(\frac{d_1}{\sigma\sqrt{T}} + 1\right)$$
8. **Color ($\frac{\partial \Gamma}{\partial t} = -\frac{\partial \Gamma}{\partial T}$):**
   $$\text{Color} = -e^{-qT}\frac{\phi(d_1)}{2 S T \sigma\sqrt{T}}\left[2qT + 1 + \frac{2(r - q)T - d_2\sigma\sqrt{T}}{\sigma\sqrt{T}}\,d_1\right]$$
9. **Zomma ($\frac{\partial \Gamma}{\partial \sigma}$):**
   $$\text{Zomma} = \Gamma \cdot \frac{d_1 d_2 - 1}{\sigma}$$
10. **Veta ($\frac{\partial \mathcal{V}}{\partial t} = -\frac{\partial \mathcal{V}}{\partial T}$):**
    $$\text{Veta} = -S e^{-qT}\phi(d_1)\sqrt{T}\left[q + \frac{(r - q)d_1}{\sigma\sqrt{T}} - \frac{1 + d_1 d_2}{2T}\right]$$
11. **Volga / Vomma ($\frac{\partial^2 V}{\partial \sigma^2}$):**
    $$\text{Volga} = \mathcal{V} \cdot \frac{d_1 d_2}{\sigma}$$

### 5.3 Numerical Greeks via Common Random Numbers (CRN)
For Binomial Tree, GBM Monte Carlo, and Variance Gamma:
* **Common Random Numbers:** Pre-generates `(Z, Gamma_increments)` once per request and reuses the exact same draws across all bumped evaluations ($S \pm h_s$, $\sigma \pm h_\sigma$, $T \pm h_t$, $r \pm h_r$) to suppress finite-difference variance.
* **Adaptive Step Sizes:**
  $$h_s = 0.005 S, \qquad h_\sigma = \max(0.002, 0.01 \sigma), \qquad h_r = 0.0005, \qquad h_t = \min\left(\frac{1}{365},\, 0.01 T\right)$$

---

## 6. FastAPI Endpoints & React Dashboard Views

### 6.1 Backend API Specification
| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/price` | `POST` | Computes BSM, CRR Binomial (European & American), GBM MC (mean, SE, 95% CI), and VG (mean, SE, 95% CI) prices with guarded `% diff`. |
| `/api/greeks` | `POST` | Computes all 11 Greeks once per parameter set and returns structured 1st- and 2nd-order comparison tables. |
| `/api/sweeps` | `POST` | Generates 1D sensitivity curves across Spot ($0.5S\text{--}1.5S$), Strike ($0.5S\text{--}1.5S$), Volatility ($5\%\text{--}100\%$), Maturity ($0.02\text{--}2.0\text{y}$), and VG parameters ($\theta, \nu$). |
| `/api/paths` | `POST` | Returns $1\text{--}50$ sampled GBM & VG trajectories plus discounted payoff histogram bins and summary statistics (mean, std, min, max, skewness, kurtosis). |
| `/api/surface` | `POST` | Computes a $50 \times 50$ grid for interactive 3D Plotly rendering of Delta, Gamma, Vega, Theta, or Rho across selectable $(X, Y)$ axes. |

### 6.2 React Frontend Views
* **KPI Summary Strip:** Displays BSM analytical price, Binomial European & American prices (highlighting early-exercise premium), GBM MC estimate $\pm 95\%$ CI, and VG estimate $\pm 95\%$ CI.
* **Tab 1 — Multi-Model Sensitivities:** Four synchronized 2D charts comparing all pricing engines across Spot, Strike, Volatility, and Time to Expiry.
* **Tab 2 — Simulation & Payoff Distributions:** Side-by-side GBM vs. VG trajectory fan chart and overlapping discounted payoff histograms illustrating fat-tail and skewness behavior.
* **Tab 3 — 11-Greek Diagnostics:** Formatted 1st- and 2nd-order tables with unit/convention tooltips plus grouped comparison bar charts.
* **Tab 4 — 3D Risk Surface Explorer:** Interactive `react-plotly.js` surface visualization with dropdown selectors for Greek and parameter axes.

---

## 7. Verification Suite & Edge-Case Handling

The `pytest` suite enforces mathematical invariants before deployment:
1. **Put-Call Parity:** Verifies $C - P = S e^{-qT} - K e^{-rT}$ within $10^{-10}$ tolerance across random parameter sets.
2. **Binomial Tree Convergence & Bounds:** Verifies European CRR price converges to BSM as $N_{\text{steps}}$ increases, and $V_{\text{American}} \ge V_{\text{European}}$ holds everywhere.
3. **Monte Carlo Reproducibility & Error Scaling:** Confirms identical seeds produce bit-exact outputs and standard error decays at $O(N^{-1/2})$.
4. **Variance Gamma Martingale & GBM Limit:** Confirms discounted expected terminal spot $\mathbb{E}^{\mathbb{Q}}[e^{-(r-q)T}S_T] \approx S_0$ and VG converges to BSM as $\nu \to 0, \theta \to 0$.
5. **Analytical vs. Numerical Greek Agreement:** Verifies all 11 closed-form BSM Greeks against high-precision central/mixed finite differences.
6. **Zero-Division Guards:** Explicitly handles $\sigma = 0$ and near-zero benchmark prices ($|V_{\text{BSM}}| < 10^{-8}$) without `NaN` or `Inf` propagation.

---

## 8. Model Assumptions & Limitations

* **Black-Scholes & GBM:** Assumes constant volatility, constant interest rates/dividends, continuous frictionless trading, and log-normal returns without jumps.
* **CRR Binomial Tree:** Requires $0 < p < 1$; large drift $(r - q)$ relative to $\sigma$ requires sufficiently small $\Delta t$ (larger $N_{\text{steps}}$).
* **Variance Gamma:** Captures symmetric tail heaviness ($\nu$) and skewness ($\theta$) under independent stationary increments, but does not model stochastic volatility clustering over long horizons.
* **Transaction Costs & Liquidity:** All four engines operate in a frictionless risk-neutral framework without bid-ask spreads, taxes, or discrete hedging slippage.