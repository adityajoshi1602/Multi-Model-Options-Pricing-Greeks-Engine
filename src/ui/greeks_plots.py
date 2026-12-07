import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.greeks.analytical_greeks import calculate_analytical_greeks
from src.greeks.numerical_greeks import (
    calculate_binomial_greeks,
    calculate_monte_carlo_greeks
)


TOP_FIVE_GREEKS = ("delta", "gamma", "theta", "vega", "rho")


def _safe_pct_diff(value, benchmark):
    if abs(benchmark) < 1e-12:
        return None
    return abs(value - benchmark) / abs(benchmark) * 100


@st.cache_data(show_spinner=False)
def _compute_all_greeks(
    option_type: str,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    binomial_method: str,
    steps: int,
    american: bool,
    num_simulations: int,
    num_steps: int,
    seed: int,
    antithetic: bool,
):
    ana = calculate_analytical_greeks(
        option_type,
        S=S,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        q=q,
    )

    bt = calculate_binomial_greeks(
        option_type,
        S=S,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        q=q,
        steps=steps,
        american=american,
        method=binomial_method,
    )

    mc = calculate_monte_carlo_greeks(
        option_type,
        S=S,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        q=q,
        num_simulations=num_simulations,
        num_steps=num_steps,
        seed=seed,
        antithetic=antithetic,
    )

    return ana, bt, mc


def _get_greeks_for_inputs(inputs):
    return _compute_all_greeks(
        inputs.option_type,
        S=inputs.S,
        K=inputs.K,
        T=inputs.T,
        r=inputs.r,
        sigma=inputs.sigma,
        q=inputs.q,
        binomial_method=inputs.binomial_method,
        steps=inputs.steps,
        american=inputs.american,
        num_simulations=inputs.num_simulations,
        num_steps=inputs.num_steps,
        seed=inputs.seed,
        antithetic=inputs.antithetic,
    )


def render_top5_greeks_table(inputs):
    st.subheader("Top 5 Greeks Comparison")

    ana, bt, mc = _get_greeks_for_inputs(inputs)

    rows = []

    for greek in TOP_FIVE_GREEKS:
        rows.append({
            "Greek": greek.capitalize(),
            "Analytical (BS)": round(ana[greek], 6),
            "Binomial": round(bt[greek], 6),
            "Monte Carlo": round(mc[greek], 6)
        })

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True
    )


def render_single_greek_comparison(inputs):
    st.subheader("Individual Greek Comparison")

    selected_greek = st.selectbox(
        "Select Greek",
        TOP_FIVE_GREEKS,
        format_func=lambda x: x.capitalize()
    )

    ana, bt, mc = _get_greeks_for_inputs(inputs)

    values = [
        ana[selected_greek],
        bt[selected_greek],
        mc[selected_greek]
    ]

    labels = [
        "Analytical",
        "Binomial",
        "Monte Carlo"
    ]

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.bar(labels, values)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    ax.set_title(f"{selected_greek.capitalize()} Comparison")
    ax.set_ylabel("Greek Value")
    ax.grid(axis="y", alpha=0.3)

    bt_diff = _safe_pct_diff(values[1], values[0])
    mc_diff = _safe_pct_diff(values[2], values[0])

    if bt_diff is not None and mc_diff is not None:
        ax.set_xlabel(
            f"Binomial Difference: {bt_diff:.2f}% | "
            f"Monte Carlo Difference: {mc_diff:.2f}%"
        )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def _compute_surface_data(
    option_type: str,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
):
    surfaces = {}

    for greek in TOP_FIVE_GREEKS:
        if greek in ("delta", "gamma", "vega"):
            x_values = np.linspace(
                max(1.0, S * 0.6),
                S * 1.4,
                35
            )
            y_values = np.linspace(
                0.02,
                max(0.60, sigma * 1.8),
                35
            )
            x_title = "Spot Price"
            y_title = "Volatility"

            def calculate_value(x, y, g=greek):
                result = calculate_analytical_greeks(
                    option_type,
                    S=float(x),
                    K=K,
                    T=max(T, 0.0001),
                    r=r,
                    sigma=float(y),
                    q=q
                )
                return result[g]

        elif greek == "theta":
            x_values = np.linspace(
                0.05,
                max(2.0, T * 2),
                35
            )
            y_values = np.linspace(
                max(1.0, S * 0.6),
                S * 1.4,
                35
            )
            x_title = "Time to Expiry"
            y_title = "Spot Price"

            def calculate_value(x, y, g=greek):
                result = calculate_analytical_greeks(
                    option_type,
                    S=float(y),
                    K=K,
                    T=float(x),
                    r=r,
                    sigma=max(sigma, 0.0001),
                    q=q
                )
                return result[g]

        else:
            x_values = np.linspace(
                -0.02,
                max(0.15, r * 2 + 0.05),
                35
            )
            y_values = np.linspace(
                max(1.0, S * 0.6),
                S * 1.4,
                35
            )
            x_title = "Interest Rate"
            y_title = "Spot Price"

            def calculate_value(x, y, g=greek):
                result = calculate_analytical_greeks(
                    option_type,
                    S=float(y),
                    K=K,
                    T=max(T, 0.0001),
                    r=float(x),
                    sigma=max(sigma, 0.0001),
                    q=q
                )
                return result[g]

        z_values = []
        for y in y_values:
            row = []
            for x in x_values:
                row.append(calculate_value(float(x), float(y)))
            z_values.append(row)

        surfaces[greek] = {
            "x": x_values.tolist(),
            "y": y_values.tolist(),
            "z": z_values,
            "x_title": x_title,
            "y_title": y_title
        }

    return surfaces


def build_top5_greeks_surface(inputs):
    surfaces = _compute_surface_data(
        inputs.option_type,
        S=inputs.S,
        K=inputs.K,
        T=inputs.T,
        r=inputs.r,
        sigma=inputs.sigma,
        q=inputs.q,
    )

    default_greek = "delta"

    fig = go.Figure(
        data=[
            go.Surface(
                x=surfaces[default_greek]["x"],
                y=surfaces[default_greek]["y"],
                z=surfaces[default_greek]["z"],
                colorscale="Viridis"
            )
        ]
    )

    buttons = []

    for greek in TOP_FIVE_GREEKS:
        buttons.append({
            "label": greek.capitalize(),
            "method": "update",
            "args": [
                {
                    "x": [surfaces[greek]["x"]],
                    "y": [surfaces[greek]["y"]],
                    "z": [surfaces[greek]["z"]],
                    "name": [greek.capitalize()]
                },
                {
                    "scene.xaxis.title.text": surfaces[greek]["x_title"],
                    "scene.yaxis.title.text": surfaces[greek]["y_title"],
                    "scene.zaxis.title.text": greek.capitalize() + " Value"
                }
            ]
        })

    fig.update_layout(
        title="3D Greeks Surface",
        scene={
            "xaxis": {"title": {"text": surfaces[default_greek]["x_title"]}},
            "yaxis": {"title": {"text": surfaces[default_greek]["y_title"]}},
            "zaxis": {"title": {"text": "Delta Value"}}
        },
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "x": 0,
                "y": 1.12
            }
        ],
        height=650
    )

    return fig


def render_top5_greeks_surface(inputs):
    st.subheader("3D Greeks Surface")

    fig = build_top5_greeks_surface(inputs)

    st.plotly_chart(
        fig,
        use_container_width=True
    )