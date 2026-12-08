# Multi-Model Options Pricing & Greeks Engine

A quantitative derivatives valuation and risk-sensitivity engine written in Python (`src/`), accompanied by a command-line benchmarking interface (`main.py`) and an automated verification suite (`tests/`).

The primary objective of this repository is to provide a clean, self-contained, mathematically rigorous **options pricing and Greeks engine** capable of valuing European and American Call/Put options across three foundational paradigms—**analytical partial differential equations (Black-Scholes-Merton)**, **discrete-time recombining lattices (Binomial Trees)**, and **vectorized stochastic simulation (Geometric Brownian Motion Monte Carlo)**—while computing the **top five first- and second-order Greeks** ($\Delta$, $\Gamma$, $\Theta$, $\mathcal{V}$, $\rho$) across both closed-form and numerical finite-difference schemes.

---

## Table of Contents

1. [Executive Summary & Core Architecture (`src/`)](#1-executive-summary--core-architecture-src)
2. [Theoretical Foundations & Deep Dive into the Models](#2-theoretical-foundations--deep-dive-into-the-models)
   - [2.1 Black-Scholes-Merton (Analytical PDE Framework)](#21-black-scholes-merton-analytical-pde-framework)
   - [2.2 Binomial Lattice Trees (Discrete-Time Risk-Neutral Induction)](#22-binomial-lattice-trees-discrete-time-risk-neutral-induction)
   - [2.3 Vectorized GBM Monte Carlo (Stochastic Simulation & Variance Reduction)](#23-vectorized-gbm-monte-carlo-stochastic-simulation--variance-reduction)
3. [Deep Dive: Top-5 Greeks & Numerical Differentiation Schemes](#3-deep-dive-top-5-greeks--numerical-differentiation-schemes)
4. [Comprehensive Model Trade-offs, Numerical Artifacts & Selection Thesis](#4-comprehensive-model-trade-offs-numerical-artifacts--selection-thesis)
5. [Institutional & Quantitative Trading Desk Applications](#5-institutional--quantitative-trading-desk-applications)
6. [Complete Mathematical Reference](#6-complete-mathematical-reference)
7. [Repository Structure](#7-repository-structure)
8. [Installation, Verification & Usage Guide](#8-installation-verification--usage-guide)

---

## 1. Executive Summary & Core Architecture (`src/`)

Modern derivatives pricing requires reconciling three competing mathematical frameworks: closed-form analytical solutions that offer instantaneous precision under idealized assumptions, discrete lattice methods that capture optimal early-exercise boundaries, and Monte Carlo simulations that generalize effortlessly to high-dimensional or path-dependent payoffs.

This engine implements all three paradigms from first principles using vectorized `NumPy` and `SciPy` primitives:

* **Black-Scholes-Merton Engine (`src/models/black_scholes.py`):** Evaluates European Call and Put contracts with continuous dividend yield $q$, spot price $S$, strike $K$, risk-free interest rate $r$, volatility $\sigma$, and time to expiration $T$, incorporating exact limit handling at expiration ($T \le 0$) and deterministic zero-volatility boundaries ($\sigma \le 0$).
* **Recombining Binomial Lattice Engine (`src/models/binomial_tree.py`):** Constructs $\mathcal{O}(N^2)$ backward-induction trees under three canonical parameterizations—**Cox-Ross-Rubinstein (`crr`)**, **Jarrow-Rudd (`jarrow_rudd`)**, and **Trigeorgis (`trigeorgis`)**—supporting both **European** and **American** early-exercise styles.
* **Vectorized GBM Monte Carlo Engine (`src/models/monte_carlo.py`):** Simulates exact log-normal Geometric Brownian Motion trajectories in vectorized `NumPy` arrays, utilizing **antithetic variates** for variance reduction alongside deterministic RNG seeding, standard error ($\text{SE}$), and $95\%$ confidence interval reporting.
* **Top-5 Greeks Engine (`src/greeks/analytical_greeks.py` & `src/greeks/numerical_greeks.py`):** Computes **Delta** ($\Delta$), **Gamma** ($\Gamma$), **Theta** ($\Theta$), **Vega** ($\mathcal{V}$), and **Rho** ($\rho$) analytically via exact BSM partial derivatives and numerically via binomial lattice node extraction and **Common Random Numbers (CRN)** central finite differences.

---

## 2. Theoretical Foundations & Deep Dive into the Models

### 2.1 Black-Scholes-Merton (Analytical PDE Framework)

#### Economic & Mathematical Derivation
Under the Black-Scholes-Merton (BSM) framework, the underlying asset price $S_t$ evolves under the physical measure $\mathbb{P}$ as a continuous-time Geometric Brownian Motion:

$$
dS_t = (\mu - q) S_t \, dt + \sigma S_t \, dW_t^{\mathbb{P}}
$$

where $\mu$ is the physical drift, $q$ is the continuous dividend yield, $\sigma$ is constant annualized volatility, and $W_t^{\mathbb{P}}$ is a standard Wiener process. By applying **Itô's Lemma** to an option value $V(S_t, t)$ and constructing a dynamically rebalanced, self-financing portfolio $\Pi = V - \frac{\partial V}{\partial S} S$ that eliminates stochastic Brownian exposure ($dW_t$), no-arbitrage pricing yields the **Black-Scholes-Merton Partial Differential Equation**:

$$
\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r - q) S \frac{\partial V}{\partial S} - r V = 0
$$

Notice that the physical drift $\mu$ vanishes completely from the PDE—meaning option prices depend only on the **risk-free rate $r$** and **volatility $\sigma$**, not on investors' directional expectations of stock returns. Equivalently, via the **Feynman-Kac theorem**, the solution equals the discounted expected terminal payoff under the risk-neutral measure $\mathbb{Q}$:

$$
V(S_0, 0) = e^{-rT} \mathbb{E}^{\mathbb{Q}}\!\left[\text{Payoff}(S_T) \mid \mathcal{F}_0\right]
$$

#### Probabilistic Interpretation of $N(d_1)$ and $N(d_2)$
For a European Call option $C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$:
* **$N(d_2)$** is the risk-neutral probability that the option finishes in-the-money at expiration ($\mathbb{Q}(S_T > K)$). Consequently, $K e^{-rT} N(d_2)$ is the present value of the strike price paid upon exercise.
* **$S e^{-qT} N(d_1)$** is the present value of the expected asset delivery conditional on finishing in-the-money ($\mathbb{E}^{\mathbb{Q}}[S_T \mathbf{1}_{\{S_T > K\}}] e^{-rT}$), where $N(d_1)$ corresponds to the exercise probability under the stock-numéraire measure.

#### Boundary & Singularity Handling
In production implementations, naive evaluation of $d_1 = \frac{\ln(S/K) + (r - q + \frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}$ fails via division by zero when $T = 0$ or $\sigma = 0$. This engine resolves these limits analytically:
* **At Expiration ($T \le 0$):** Time value has fully decayed; the contract collapses to immediate intrinsic value $\max(S - K, 0)$ (Call) or $\max(K - S, 0)$ (Put).
* **Zero Volatility ($\sigma \le 0$):** Asset evolution becomes deterministic ($S_T = S_0 e^{(r - q)T}$); the engine returns the exact discounted forward intrinsic payoff $\max(S e^{-qT} - K e^{-rT}, 0)$ (Call) or $\max(K e^{-rT} - S e^{-qT}, 0)$ (Put).

---

### 2.2 Binomial Lattice Trees (Discrete-Time Risk-Neutral Induction)

#### Why Discretize Time?
While Black-Scholes solves European contracts analytically, **American options** permit exercise at *any* instant $t \in [0, T]$. Mathematically, this transforms the pricing problem from a standard PDE into a **free-boundary optimal stopping problem**:

$$
V(S_0, 0) = \sup_{\tau \in \mathcal{T}_{[0, T]}} \mathbb{E}^{\mathbb{Q}}\!\left[e^{-r\tau}\,\text{Payoff}(S_\tau)\right]
$$

Because no general closed-form solution exists for finite-maturity American Puts or dividend-paying American Calls, **recombining binomial lattices** approximate continuous GBM by discretizing $[0, T]$ into $N$ equal steps of length $\Delta t = T / N$.

#### Recombining Topology ($\mathcal{O}(N^2)$ vs. $\mathcal{O}(2^N)$)
At each node $(i, j)$ (step $i$, up-move count $j$), the underlying price either moves up to $S_{i+1, j+1} = S_{i,j} \cdot u$ with risk-neutral probability $p$ or down to $S_{i+1, j} = S_{i,j} \cdot d$ with probability $1 - p$. Because multiplication commutes ($S \cdot u \cdot d = S \cdot d \cdot u$), an up-then-down path lands on the exact same node as a down-then-up path. Instead of tracking $2^N$ exponential paths, the lattice requires only $N + 1$ terminal nodes and $\frac{(N+1)(N+2)}{2}$ total states.

#### Comparative Analysis of the Three Lattice Parameterizations
Choosing $(u, d, p)$ requires matching the first two moments (mean and variance) of discrete log-returns to continuous GBM over $\Delta t$. Because there are three unknowns ($u, d, p$) and two moment equations, one degree of freedom remains—giving rise to three distinct institutional conventions implemented in `src/models/binomial_tree.py`:

1. **Cox-Ross-Rubinstein (`crr`):**
   * *Constraint:* Geometric symmetry around the initial spot price ($u \cdot d = 1 \implies d = 1/u$).
   * *Behavior:* The central nodes of the tree remain anchored at $S_0$ across even time steps, making it natural for extracting spot Greeks ($\Delta, \Gamma$) directly from early tree nodes. However, if $\sigma$ is very small relative to $|r - q|\sqrt{\Delta t}$, $p$ can theoretically drift outside $(0, 1)$.
2. **Jarrow-Rudd (`jarrow_rudd`):**
   * *Constraint:* Equal risk-neutral transition probabilities ($p = 0.5$).
   * *Behavior:* Shifts the up and down multipliers asymmetrically to absorb the risk-neutral drift $(r - q - \frac{1}{2}\sigma^2)\Delta t$. Because $p$ is fixed at exactly $0.5$, it avoids probability-boundary instabilities, though the tree drifts upward or downward relative to $S_0$.
3. **Trigeorgis (`trigeorgis`):**
   * *Constraint:* Symmetric log-space step size ($\ln u = -\ln d = \sqrt{\sigma^2 \Delta t + \left((r - q - \frac{1}{2}\sigma^2)\Delta t\right)^2}$).
   * *Behavior:* Incorporates the squared drift directly inside the radical, ensuring $0 < p < 1$ holds unconditionally for *any* combination of volatility, interest rate, and step count while preserving geometric symmetry ($d = 1/u$).

---

### 2.3 Vectorized GBM Monte Carlo (Stochastic Simulation & Variance Reduction)

#### Exact Log-Normal Discretization
Under the risk-neutral measure $\mathbb{Q}$, Geometric Brownian Motion satisfies the stochastic differential equation:

$$
dS_t = (r - q) S_t \, dt + \sigma S_t \, dW_t^{\mathbb{Q}}
$$

Applying Itô's Lemma to $\ln S_t$ yields an exact analytical transition over any interval $\Delta t = T / N_{\text{steps}}$:

$$
S_{t + \Delta t} = S_t \exp\!\left(\left(r - q - \frac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\, Z_t\right), \qquad Z_t \sim \mathcal{N}(0, 1)
$$

Unlike first-order Euler-Maruyama schemes ($S_{t+\Delta t} = S_t + (r-q)S_t\Delta t + \sigma S_t \sqrt{\Delta t} Z_t$), this log-normal formulation introduces **zero time-discretization bias** for European payoffs—even a single step ($N_{\text{steps}} = 1$) samples from the exact terminal log-normal distribution of $S_T$, while multi-step simulation ($N_{\text{steps}} > 1$) models full intermediate price trajectories.

#### Variance Reduction via Antithetic Variates
By the Central Limit Theorem, naive Monte Carlo estimators converge at rate $\mathcal{O}(1/\sqrt{M})$:

$$
\text{SE}(\widehat{V}) = \frac{s_Y}{\sqrt{M}}
$$

To accelerate convergence without quadrupling sample size, `src/models/monte_carlo.py` employs **Antithetic Variates**:
* For every simulated path driven by standard normal innovations $\mathbf{Z} = (Z_1, \dots, Z_{N_{\text{steps}}})$, the engine simultaneously evaluates its mirror path driven by $-\mathbf{Z} = (-Z_1, \dots, -Z_{N_{\text{steps}}})$.
* Because Call and Put payoffs are monotonic functions of $S_T$, high payoffs on $\mathbf{Z}$ pair with low payoffs on $-\mathbf{Z}$, creating negative covariance ($\text{Cov}(Y_i, \tilde{Y}_i) < 0$).
* Consequently, the paired estimator variance drops substantially:

$$
\text{Var}\!\left(\frac{Y_i + \tilde{Y}_i}{2}\right) = \frac{1}{2}\text{Var}(Y_i)\big(1 + \rho(Y_i, \tilde{Y}_i)\big) \ll \frac{1}{2}\text{Var}(Y_i)
$$

---

## 3. Deep Dive: Top-5 Greeks & Numerical Differentiation Schemes

Risk management on a derivatives desk centers on hedging local sensitivities rather than merely knowing static fair value. This engine computes the **top five Greeks** across all three pricing methodologies:

1. **Delta ($\Delta = \frac{\partial V}{\partial S}$):** First-order sensitivity to spot price changes; defines the hedge ratio of underlying shares required to neutralize directional exposure.
2. **Gamma ($\Gamma = \frac{\partial^2 V}{\partial S^2}$):** Second-order convexity with respect to spot price; measures how rapidly $\Delta$ changes as the underlying moves (re-hedging frequency and gap risk).
3. **Theta ($\Theta = -\frac{\partial V}{\partial T}$):** Calendar-time decay (negative sign indicates loss of option value as time to maturity shrinks by one year, assuming all else remains constant).
4. **Vega ($\mathcal{V} = \frac{\partial V}{\partial \sigma}$):** Sensitivity to annualized implied volatility $\sigma$; governs exposure to volatility regime shifts.
5. **Rho ($\rho = \frac{\partial V}{\partial r}$):** Sensitivity to continuously compounded risk-free interest rates $r$; measures cost-of-carry and discounting sensitivity.

### How Numerical Greeks Avoid Instability
* **Binomial Lattice Node Extraction (`calculate_binomial_greeks`):** Rather than bumping $S_0$ and rebuilding the entire tree three times (which can suffer from discrete strike-crossing jumps), $\Delta$, $\Gamma$, and $\Theta$ are extracted directly from the interior nodes at steps $i = 1$ and $i = 2$:
  * $\Delta \approx \frac{V_{1,1} - V_{1,0}}{S_{1,1} - S_{1,0}}$
  * $\Gamma \approx \frac{\frac{V_{2,2} - V_{2,1}}{S_{2,2} - S_{2,1}} - \frac{V_{2,1} - V_{2,0}}{S_{2,1} - S_{2,0}}}{\frac{1}{2}(S_{2,2} - S_{2,0})}$
  * $\Theta \approx \frac{V_{2,1} - V_{0,0}}{2\Delta t}$
  * $\mathcal{V}$ and $\rho$ are computed via central finite differences ($\pm \Delta\sigma$, $\pm \Delta r$) across full tree re-valuations.
* **Common Random Numbers (CRN) in Monte Carlo (`calculate_monte_carlo_greeks`):** If independent random draws were used for $V(S + h)$ and $V(S - h)$, Monte Carlo sampling noise ($\mathcal{O}(1/\sqrt{M})$) would be divided by $2h$ (where $h \ll 1$), blowing up numerical variance to $\mathcal{O}(1 / (h\sqrt{M}))$. By locking the exact same RNG seed (**Common Random Numbers**) for both $+h$ and $-h$ evaluations, identical Gaussian shocks drive both bumped simulations, causing random noise to cancel out and yielding smooth central-difference derivatives:

$$
\frac{\partial \widehat{V}}{\partial \theta} \approx \frac{\widehat{V}(\theta + h;\, \mathbf{Z}) - \widehat{V}(\theta - h;\, \mathbf{Z})}{2h}
$$

---

## 4. Comprehensive Model Trade-offs, Numerical Artifacts & Selection Thesis

No single pricing model dominates across all derivatives contracts. Selecting an engine requires balancing **computational complexity**, **exercise optionality**, **payoff path dependency**, and **numerical error behavior**.

| Architectural Dimension | Black-Scholes-Merton | Binomial Lattice Trees | Vectorized GBM Monte Carlo |
| :--- | :--- | :--- | :--- |
| **Asymptotic Complexity** | $\mathcal{O}(1)$ (constant time) | $\mathcal{O}(N^2)$ (quadratic in steps) | $\mathcal{O}(M \cdot N_{\text{steps}})$ (linear in paths $\times$ steps) |
| **Typical Execution Speed** | Sub-millisecond ($< 0.1\text{ ms}$) | Fast ($1\text{–}15\text{ ms}$ for $N = 200\text{–}500$) | Moderate ($5\text{–}80\text{ ms}$ for $M = 20\text{k–}100\text{k}$) |
| **Exercise Style Support** | **European only** | **European & American** (exact optimal stopping) | **European** (American requires Least-Squares MC) |
| **Path-Dependent Payoffs** | Unsupported | Exponentially slow ($\mathcal{O}(2^N)$ non-recombining) | **Native** (Asian, Lookback, Barrier, Cliquet) |
| **Multi-Asset / Basket Scaling** | Limited to 2-asset Margrabe | Curse of dimensionality ($\mathcal{O}(N^{d+1})$) | **Scales linearly** ($\mathcal{O}(d \cdot M \cdot N_{\text{steps}})$) |
| **Greeks Accuracy & Smoothness** | **Machine-precision exact** | High (smooth for $N \ge 200$) | Converges at $\mathcal{O}(1/\sqrt{M})$ using CRN |
| **Primary Numerical Artifact** | Model misspecification (constant $\sigma, r$) | Even/odd step parity ("sawtooth") oscillation | Statistical sampling variance ($95\%\text{ CI}$) |

### Critical Numerical Phenomena Explained

1. **The "Sawtooth" Parity Oscillation in Binomial Trees:**
   Because a discrete lattice only samples asset prices at $N + 1$ terminal nodes, changing $N$ from an even integer to an odd integer shifts the location of terminal nodes relative to the kink in the payoff function at strike $K$. Plotting price against $N = 10, 11, 12, \dots, 200$ produces a characteristic damped oscillation ("sawtooth" wave) converging toward the true Black-Scholes price.
   * *Practical Takeaway:* Use $N \ge 200$ steps for routine pricing and $N \ge 500$ steps when benchmarking sub-penny early-exercise premiums or second-order Gamma.

2. **The $\mathcal{O}(1/\sqrt{M})$ Convergence Barrier in Monte Carlo:**
   Reducing Monte Carlo standard error by a factor of $10\times$ requires **$100\times$ as many simulated paths** ($M$). While antithetic variates significantly improve efficiency for monotonic vanilla payoffs, Monte Carlo remains computationally heavier than analytical or lattice engines for single-asset European contracts—its true comparative advantage emerges when simulating full terminal distributions, tail-risk quantiles, or path-dependent structures.

3. **Early Exercise Premium & Put-Call Parity Breakdown:**
   For European options on non-dividend-paying stocks ($q = 0$), **Put-Call Parity** holds strictly:
   $$C_{\text{EU}} - P_{\text{EU}} = S_0 - K e^{-rT}$$
   For **American options**, early exercise breaks strict equality into a no-arbitrage inequality band:
   $$S_0 - K \le C_{\text{AM}} - P_{\text{AM}} \le S_0 - K e^{-rT}$$
   Specifically:
   * An **American Call** on a non-dividend-paying stock ($q = 0$) is *never* optimal to exercise early because holding it preserves both time value and interest earned on the strike $K$; hence $C_{\text{AM}} = C_{\text{EU}}$. When $q > 0$, early exercise can become optimal right before an ex-dividend capture if the dividend exceeds remaining time value.
   * An **American Put** can be optimal to exercise early even when $q = 0$ whenever $r > 0$ and the stock falls deep in-the-money ($S \ll K$), because receiving $K$ immediately and investing it at rate $r$ outweighs the bounded upside of waiting. Comparing `binomial_tree_price(..., american=True)` against `black_scholes_price(...)` isolates this exact **Early Exercise Premium**.

---

## 5. Institutional & Quantitative Trading Desk Applications

In live financial markets, these three pricing engines serve distinct roles across asset classes, clearinghouses, and trading workflows:

### 1. Index Options & Volatility Quoting $\rightarrow$ **Black-Scholes-Merton**
* **Representative Instruments:** **S&P 500 (`SPX`)**, **Nasdaq-100 (`NDX`)**, **Russell 2000 (`RUT`)** on Cboe; **EURO STOXX 50 (`SX5E`)** on Eurex; **NIFTY 50** index options on NSE.
* **Desk Workflow:** Index options are cash-settled and strictly European-style. Rather than quoting raw dollar premiums, institutional market makers quote in **Implied Volatility (IV)**—inverting the BSM formula so quotes remain invariant to rapid spot fluctuations. Desk risk systems aggregate BSM $\Delta$, $\Gamma$, and $\mathcal{V}$ across thousands of strikes to run automated **Delta-Neutral market-making algorithms**.

### 2. Single-Stock Equities & ETF Options $\rightarrow$ **Binomial Lattice Trees**
* **Representative Instruments:** Listed US equity and ETF options (**`AAPL`**, **`NVDA`**, **`MSFT`**, **`SPY`**, **`QQQ`**) cleared through the Options Clearing Corporation (OCC).
* **Desk Workflow:** Virtually all single-name equity and ETF options are **American-style**. Proprietary trading desks and prime brokers rely on CRR, Jarrow-Rudd, and Trigeorgis binomial trees to compute exact American Delta/Gamma and detect **early-exercise assignment risk** around ex-dividend dates (dividend-capture arbitrage).

### 3. Exotic Derivatives, Structured Products & Risk Simulation $\rightarrow$ **GBM Monte Carlo**
* **Representative Instruments:** Over-the-Counter (OTC) corporate hedging swaps, Asian average-price commodity options, barrier knock-out notes, and multi-asset autocallables.
* **Desk Workflow:** Whenever a derivative's payoff depends on the historical trajectory of prices rather than solely the terminal value $S_T$, PDE and lattice methods become intractable. Monte Carlo engines generate full forward price distributions to price exotic structures, compute **Value-at-Risk (VaR)** / **Expected Shortfall (ES)**, and stress-test portfolio PnL under extreme volatility shocks.

### Practical Risk Attribution Using the Top-5 Greeks
* **Delta ($\Delta$) — Directional Exposure:** A portfolio with $\Delta = +450$ behaves locally like holding $450$ shares of the underlying stock. Market makers continuously buy or sell shares to keep net book $\Delta \approx 0$.
* **Gamma ($\Gamma$) — Convexity & Re-hedging Risk:** Long-Gamma positions gain Delta as the market rallies and lose Delta as the market sells off—allowing traders to systematically "buy low and sell high" via delta-hedging whenever realized volatility exceeds implied volatility. Short-Gamma positions suffer accelerating losses during sudden market gaps.
* **Theta ($\Theta$) — Time Decay Carry:** Represents the daily PnL earned (for option sellers) or paid (for option buyers) due to the passage of time. Under the BSM PDE, Gamma and Theta trade off directly ($\Theta + \frac{1}{2}\sigma^2 S^2 \Gamma + (r-q)S\Delta = rV$).
* **Vega ($\mathcal{V}$) — Implied Volatility Sensitivity:** Quantifies how much a book gains or loses for a $+1\%$ ($0.01$) parallel shift in implied volatility—critical ahead of earnings releases, CPI prints, and FOMC rate announcements.
* **Rho ($\rho$) — Interest Rate & Carry Sensitivity:** Often small for short-dated weekly options, but a major PnL driver for long-dated equity **LEAPS** ($T \ge 1\text{ year}$) and macro index derivatives.

---

## 6. Complete Mathematical Reference

Given spot price $S$, strike price $K$, time to expiration $T$ (in years), continuously compounded risk-free rate $r$, continuous dividend yield $q$, and annualized volatility $\sigma$:

### 6.1 Black-Scholes-Merton Closed-Form Pricing

$$
C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)
$$

$$
P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)
$$

where $N(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{x} e^{-t^2/2}\,dt$ is the standard normal CDF, $N'(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}$ is the standard normal PDF, and:

$$
d_1 = \frac{\ln(S / K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}
$$

### 6.2 Binomial Lattice Equations ($\Delta t = T / N$)

Terminal payoffs at step $i = N$ ($j = 0, 1, \dots, N$):

$$
S_{N, j} = S_0 \, u^{j} \, d^{N - j}, \qquad V_{N, j} = \begin{cases} \max(S_{N, j} - K, \, 0) & \text{(Call)} \\ \max(K - S_{N, j}, \, 0) & \text{(Put)} \end{cases}
$$

Backward induction for $i = N - 1, \dots, 0$:

$$
V_{i,j}^{\text{hold}} = e^{-r\Delta t} \left[ p \, V_{i+1, j+1} + (1 - p) \, V_{i+1, j} \right]
$$

$$
V_{i,j} = \begin{cases} V_{i,j}^{\text{hold}} & \text{(European)} \\ \max\!\left(V_{i,j}^{\text{hold}}, \, \text{Intrinsic}(S_{i,j})\right) & \text{(American)} \end{cases}
$$

| Lattice Method | Up Multiplier ($u$) | Down Multiplier ($d$) | Risk-Neutral Probability ($p$) |
| :--- | :--- | :--- | :--- |
| **CRR (`crr`)** | $e^{\sigma\sqrt{\Delta t}}$ | $1 / u$ | $\dfrac{e^{(r - q)\Delta t} - d}{u - d}$ |
| **Jarrow-Rudd (`jarrow_rudd`)** | $e^{(r - q - \frac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}}$ | $e^{(r - q - \frac{1}{2}\sigma^2)\Delta t - \sigma\sqrt{\Delta t}}$ | $0.5$ |
| **Trigeorgis (`trigeorgis`)** | $e^{\sqrt{\sigma^2 \Delta t + \left((r - q - \frac{1}{2}\sigma^2)\Delta t\right)^2}}$ | $1 / u$ | $\dfrac{1}{2} + \dfrac{(r - q - \frac{1}{2}\sigma^2)\Delta t}{2\ln u}$ |

### 6.3 Geometric Brownian Motion Monte Carlo Equations

Simulated price recursion across $N_{\text{steps}}$ intervals ($\Delta t = T / N_{\text{steps}}$):

$$
S_{t + \Delta t} = S_t \exp\!\left(\left(r - q - \frac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\, Z_t\right), \qquad Z_t \sim \mathcal{N}(0, 1)
$$

Discounted terminal payoff for trajectory $i \in \{1, \dots, M\}$:

$$
Y_i = e^{-rT}\,\text{Payoff}\!\left(S_T^{(i)}\right)
$$

Point estimator, sample standard error, and $95\%$ confidence interval:

$$
\widehat{V} = \frac{1}{M}\sum_{i=1}^{M} Y_i, \qquad \text{SE} = \frac{1}{\sqrt{M}}\sqrt{\frac{1}{M - 1}\sum_{i=1}^{M}(Y_i - \widehat{V})^2}, \qquad 95\%\text{ CI} = \widehat{V} \pm 1.96\,\text{SE}
$$

### 6.4 Analytical Formulas for the Top-5 Greeks

| Greek | Mathematical Definition | Closed-Form European Expression |
| :--- | :--- | :--- |
| **Delta ($\Delta$)** | $\dfrac{\partial V}{\partial S}$ | **Call:** $e^{-qT} N(d_1)$<br>**Put:** $e^{-qT}\big(N(d_1) - 1\big)$ |
| **Gamma ($\Gamma$)** | $\dfrac{\partial^2 V}{\partial S^2}$ | **Call & Put:** $\dfrac{e^{-qT} N'(d_1)}{S \sigma \sqrt{T}}$ |
| **Theta ($\Theta$)** | $-\dfrac{\partial V}{\partial T}$ | **Call:** $-\dfrac{S \sigma e^{-qT} N'(d_1)}{2\sqrt{T}} - r K e^{-rT} N(d_2) + q S e^{-qT} N(d_1)$<br>**Put:** $-\dfrac{S \sigma e^{-qT} N'(d_1)}{2\sqrt{T}} + r K e^{-rT} N(-d_2) - q S e^{-qT} N(-d_1)$ |
| **Vega ($\mathcal{V}$)** | $\dfrac{\partial V}{\partial \sigma}$ | **Call & Put:** $S e^{-qT} N'(d_1) \sqrt{T}$ |
| **Rho ($\rho$)** | $\dfrac{\partial V}{\partial r}$ | **Call:** $K T e^{-rT} N(d_2)$<br>**Put:** $-K T e^{-rT} N(-d_2)$ |

---

## 7. Repository Structure

```text
Multi-Model Options Pricing & Greeks Engine/
├── main.py                       # Unified CLI runner for BS, Binomial, and GBM MC
├── requirements.txt              # Minimal core dependencies (numpy, scipy, pytest)
├── README.md                     # Technical & theoretical documentation
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── black_scholes.py      # Analytical Black-Scholes-Merton pricing
│   │   ├── binomial_tree.py      # CRR, Jarrow-Rudd, and Trigeorgis trees (EU & US)
│   │   └── monte_carlo.py        # Vectorized GBM Monte Carlo with antithetic variates
│   └── greeks/
│       ├── __init__.py
│       ├── analytical_greeks.py  # Exact closed-form top-5 Greeks
│       └── numerical_greeks.py   # Binomial & CRN Monte Carlo numerical Greeks
└── tests/                        # Pytest unit, parity, and convergence test suite
```

---

## 8. Installation, Verification & Usage Guide

### 8.1 Installation

```bash
git clone <your-repository-url>
cd "Multi-Model Options Pricing & Greeks Engine"
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 8.2 Running the Automated Test Suite (`pytest`)

Run the test suite to verify analytical put-call parity, boundary conditions ($T = 0, \sigma = 0$), binomial convergence toward Black-Scholes, American early-exercise inequalities, and CRN Monte Carlo Greek accuracy:

```bash
pytest -v
```

### 8.3 Command-Line Interface (`main.py`)

Benchmark models and inspect valuations directly from your terminal:

```bash
# 1. Run all three models side-by-side with default parameters
python main.py

# 2. Price an in-the-money American Put using the Trigeorgis Binomial Tree (500 steps)
python main.py --model binomial --binomial-method trigeorgis --american --type Put --spot 85 --strike 100 --steps 500

# 3. Run a 50,000-path GBM Monte Carlo simulation with deterministic seed
python main.py --model mc --sims 50000 --steps 252 --seed 42 --spot 100 --strike 105 --vol 0.25

# 4. Evaluate a zero-dividend European Call via Black-Scholes-Merton
python main.py --model bs --type Call --spot 150 --strike 145 --rate 0.045 --div 0.0 --time 0.5 --vol 0.30
```

### 8.4 Direct Python Library Integration (`src/`)

Import the pricing engines and Greeks calculators directly into quantitative research scripts, backtesters, or Jupyter notebooks:

```python
from src.models.black_scholes import black_scholes_price
from src.models.binomial_tree import binomial_tree_price
from src.models.monte_carlo import monte_carlo_gbm
from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.greeks.numerical_greeks import (
    calculate_binomial_greeks,
    calculate_monte_carlo_greeks,
)

# Define contract and market environment
contract = {
    "option_type": "Put",
    "S": 100.0,     # Spot price
    "K": 105.0,     # Strike price
    "T": 0.50,      # Time to expiration (6 months)
    "r": 0.05,      # Risk-free rate (5.0%)
    "q": 0.02,      # Continuous dividend yield (2.0%)
    "sigma": 0.22,  # Annualized volatility (22.0%)
}

# 1. Analytical European Valuation
bs_put = black_scholes_price(**contract)

# 2. American Put Valuation via Jarrow-Rudd Binomial Lattice (400 steps)
am_put = binomial_tree_price(**contract, steps=400, method="jarrow_rudd", american=True)

# 3. European Put Valuation via Vectorized Antithetic GBM Monte Carlo
mc_out = monte_carlo_gbm(**contract, num_simulations=40_000, num_steps=126, seed=42, antithetic=True)

# 4. Top-5 Greeks: Analytical European vs. American Binomial vs. CRN Monte Carlo
eu_greeks = calculate_analytical_greeks(**contract)
us_greeks = calculate_binomial_greeks(**contract, steps=400, method="jarrow_rudd", american=True)
mc_greeks = calculate_monte_carlo_greeks(**contract, num_simulations=40_000, num_steps=126, seed=42, antithetic=True)

print(f"European BSM Put:        ${bs_put:.4f}")
print(f"American JR Put:         ${am_put:.4f} (Early Exercise Premium: ${am_put - bs_put:.4f})")
print(f"GBM Monte Carlo Put:     ${mc_out.price:.4f} | 95% CI [{mc_out.ci_lower:.4f}, {mc_out.ci_upper:.4f}]")
print("\nTop-5 Greeks Comparison:")
print("Analytical (EU):", eu_greeks)
print("Binomial   (US):", us_greeks)
print("Monte Carlo(EU):", mc_greeks)
```