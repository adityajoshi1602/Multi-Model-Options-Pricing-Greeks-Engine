import streamlit as st

from src.models.binomial_tree import binomial_tree_price
from src.models.black_scholes import black_scholes_price
from src.models.monte_carlo import monte_carlo_gbm

from src.ui.general_plots import (
    render_expiry_sensitivity_chart,
    render_monte_carlo_paths_and_histogram,
    render_price_comparison_chart,
    render_strike_sensitivity_chart,
    render_volatility_sensitivity_chart,
)

from src.ui.greeks_plots import (
    render_single_greek_comparison,
    render_top5_greeks_surface,
    render_top5_greeks_table,
)

from src.ui.styling import (
    configure_page,
    render_app_header,
    render_help_section,
    render_sidebar_inputs,
)


def main():

    configure_page("Options Pricing & Greeks Lab")
    render_app_header()

    inputs = render_sidebar_inputs()

    try:
        bs_price = black_scholes_price(
            inputs.option_type,
            inputs.S, inputs.K, inputs.T,
            inputs.r, inputs.sigma, inputs.q
        )

        bt_price = binomial_tree_price(
            inputs.option_type,
            inputs.S, inputs.K, inputs.T,
            inputs.r, inputs.sigma, inputs.q,
            inputs.steps, inputs.american, inputs.binomial_method
        )

        mc_res = monte_carlo_gbm(
            inputs.option_type,
            inputs.S, inputs.K, inputs.T,
            inputs.r, inputs.sigma, inputs.q,
            inputs.num_simulations, inputs.num_steps,
            inputs.seed, inputs.antithetic
        )

    except ValueError as e:
        st.error(f"Invalid inputs: {e}")
        return

    col1, col2, col3 = st.columns(3)

    col1.metric("Black-Scholes Price", f"{bs_price:.4f}")
    col2.metric("Binomial Price", f"{bt_price:.4f}")
    col3.metric(
        "Monte Carlo Price",
        f"{mc_res.price:.4f}",
        delta=f"95% CI [{mc_res.ci_lower:.2f}, {mc_res.ci_upper:.2f}]"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Price & Sensitivity",
        "Greeks Analysis",
        "Monte Carlo Simulation",
        "Help"
    ])

    with tab1:
        render_price_comparison_chart(inputs, bs_price, bt_price, mc_res)

        st.markdown("---")

        c1, c2, c3 = st.columns(3)

        with c1:
            render_strike_sensitivity_chart(inputs)

        with c2:
            render_volatility_sensitivity_chart(inputs)

        with c3:
            render_expiry_sensitivity_chart(inputs)

    with tab2:
        render_top5_greeks_table(inputs)
        st.markdown("---")

        render_single_greek_comparison(inputs)
        st.markdown("---")

        render_top5_greeks_surface(inputs)

    with tab3:
        render_monte_carlo_paths_and_histogram(inputs, mc_res, bs_price)

    # Tab 4: Help
    with tab4:
        render_help_section()


if __name__ == "__main__":
    main()