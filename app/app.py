import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from google import genai
import time

from pathlib import Path
from backend.portfolio import (
    calculate_portfolio_metrics,
    calculate_risk_diagnosis,
    classify_portfolio_risk,
    optimize_minimum_variance,
    optimize_maximum_sharpe,
    calculate_efficient_frontier
)

st.set_page_config(
    page_title="Portfolio Risk Dashboard",
    page_icon="💰",
    layout="wide"
)

# Loading the Custom CSS file

CSS_FILE = Path(__file__).parent / "style.css"

with open(CSS_FILE) as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

st.title("AI-Assisted Portfolio Risk Analysis and Optimization")

st.markdown(
    '<p class="dashboard-tagline">'
    'An AI-explained interactive dashboard for portfolio risk diagnosis and optimization.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# Main Navigation Bar
# --------------------------------------------------

tab_portfolio, tab_risk, tab_optimization, tab_genai = st.tabs([
    "📊 Portfolio Setup",
    "⚠️ Risk Diagnosis",
    "📈 Optimization",
    "🤖 GenAI"
])


# --------------------------------------------------
# Data
# --------------------------------------------------

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "JPM", "KO", "WMT", "JNJ", "PG", "V", "XOM", "MCD"
]

DATA_RAW = Path("Data/raw")

daily_data = {}

for ticker in TICKERS:
    file_path = DATA_RAW / f"{ticker}_daily.csv"
    daily_data[ticker] = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

prices = pd.DataFrame({
    ticker: daily_data[ticker]["Close"]
    for ticker in TICKERS
})

daily_returns = prices.pct_change().dropna()

# --------------------------------------------------
# Default Portfolio
# --------------------------------------------------

DEFAULT_PORTFOLIO = pd.Series({
    "AAPL": 0.30,
    "MSFT": 0.25,
    "NVDA": 0.20,
    "AMZN": 0.15,
    "JPM": 0.10
})

# Storing the currently analyzed portfolio in session state
if "portfolio_weights" not in st.session_state:
    st.session_state.portfolio_weights = DEFAULT_PORTFOLIO.copy()

# --------------------------------------------------
# Default GenAI Analysis
# --------------------------------------------------

DEFAULT_ANALYSIS_FILE = (
    Path(__file__).parent.parent
    / "saved_results"
    / "default_genai_analysis.md"
)

if "genai_analysis" not in st.session_state:
    st.session_state["genai_analysis"] = (
        DEFAULT_ANALYSIS_FILE.read_text(encoding="utf-8")
        if DEFAULT_ANALYSIS_FILE.exists()
        else None
    )

if "genai_analysis_weights" not in st.session_state:
    st.session_state["genai_analysis_weights"] = (
        DEFAULT_PORTFOLIO.copy()
    )

# --------------------------------------------------
# Active Portfolio
# --------------------------------------------------

portfolio_weights = st.session_state.portfolio_weights

# --------------------------------------------------
# Calculations
# --------------------------------------------------

metrics = calculate_portfolio_metrics(
    portfolio_weights,
    daily_returns
)

#Risk Diagnosis

current_volatility, current_risk_contribution = calculate_risk_diagnosis(
    portfolio_weights,
    daily_returns
)

# Risk classification

LOW_RISK_THRESHOLD = 0.152042
HIGH_RISK_THRESHOLD = 0.200311

current_risk_class = classify_portfolio_risk(
    current_volatility,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)

#portfolio optimization

min_variance_weights = optimize_minimum_variance(
    portfolio_weights,
    daily_returns
)

max_sharpe_weights = optimize_maximum_sharpe(
    portfolio_weights,
    daily_returns
)

# Efficient frontier calculations use the currently selected portfolio's tickers.
efficient_frontier_results = calculate_efficient_frontier(
    portfolio_weights,
    daily_returns,
    min_variance_weights
)
simulated_portfolios_df = efficient_frontier_results["simulated_portfolios"]
frontier_df = efficient_frontier_results["frontier"]
frontier_expected_returns = efficient_frontier_results["expected_returns"]
frontier_covariance = efficient_frontier_results["covariance_matrix"]

frontier_tickers = portfolio_weights.index
frontier_current_weights = portfolio_weights.reindex(frontier_tickers).to_numpy()
frontier_min_weights = min_variance_weights.reindex(frontier_tickers).to_numpy()
frontier_max_weights = max_sharpe_weights.reindex(frontier_tickers).to_numpy()

frontier_mu = frontier_expected_returns.to_numpy()
frontier_cov = frontier_covariance.to_numpy()

current_frontier_return = float(frontier_current_weights @ frontier_mu)
current_frontier_volatility = float(
    np.sqrt(max(frontier_current_weights @ frontier_cov @ frontier_current_weights, 0.0))
)
min_frontier_return = float(frontier_min_weights @ frontier_mu)
min_frontier_volatility = float(
    np.sqrt(max(frontier_min_weights @ frontier_cov @ frontier_min_weights, 0.0))
)
max_frontier_return = float(frontier_max_weights @ frontier_mu)
max_frontier_volatility = float(
    np.sqrt(max(frontier_max_weights @ frontier_cov @ frontier_max_weights, 0.0))
)

min_variance_metrics = calculate_portfolio_metrics(
    min_variance_weights,
    daily_returns
)

max_sharpe_metrics = calculate_portfolio_metrics(
    max_sharpe_weights,
    daily_returns
)

# Risk diagnosis for optimized portfolios

min_variance_volatility, min_variance_risk_contribution = (
    calculate_risk_diagnosis(
        min_variance_weights,
        daily_returns
    )
)

max_sharpe_volatility, max_sharpe_risk_contribution = (
    calculate_risk_diagnosis(
        max_sharpe_weights,
        daily_returns
    )
)

min_variance_risk_class = classify_portfolio_risk(
    min_variance_volatility,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)

max_sharpe_risk_class = classify_portfolio_risk(
    max_sharpe_volatility,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)

#Before vs After Comparison

comparison_data = {
    "Current Portfolio": [
        metrics["annualized_return"],
        metrics["annualized_volatility"],
        metrics["sharpe_ratio"],
        metrics["max_drawdown"],
    ],

    "Minimum Variance": [
        min_variance_metrics["annualized_return"],
        min_variance_metrics["annualized_volatility"],
        min_variance_metrics["sharpe_ratio"],
        min_variance_metrics["max_drawdown"],
    ],

    "Maximum Sharpe": [
        max_sharpe_metrics["annualized_return"],
        max_sharpe_metrics["annualized_volatility"],
        max_sharpe_metrics["sharpe_ratio"],
        max_sharpe_metrics["max_drawdown"],
    ]
}

comparison_table = pd.DataFrame(
    comparison_data,
    index=[
        "Annualized Return",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Maximum Drawdown"
    ]
)

# --------------------------------------------------
# Portfolio Setup
# --------------------------------------------------

with tab_portfolio:

    st.header("Portfolio Setup")

    if "selected_tickers" not in st.session_state:
        st.session_state.selected_tickers = DEFAULT_PORTFOLIO.index.tolist()

    # Select Assets

    st.subheader("1. Select Assets")

    selected_assets = st.multiselect(
        "Choose the stocks you want in your portfolio.",
        options=TICKERS,
        default=st.session_state.selected_tickers,
        key="asset_selector"
    )

        
    # Update the selected assets and initialize newly added weights.
    if st.button("Done Selecting Assets"):
        if not selected_assets:
            st.error("Please select at least one asset.")
        else:
            old_weights = st.session_state.portfolio_weights.to_dict()

            st.session_state.selected_tickers = selected_assets
            st.session_state.assets_confirmed = True

        # Preserve existing weights where possible.
        # New assets start at zero until the user assigns weights.
            for ticker in selected_assets:
                weight_key = f"weight_{ticker}"

                if ticker not in old_weights:
                    st.session_state[weight_key] = 0.0
                elif weight_key not in st.session_state:
                    st.session_state[weight_key] = old_weights[ticker] * 100

            st.rerun()

# Confirmation message
    if st.session_state.get("assets_confirmed", False):
        num_assets = len(st.session_state.selected_tickers)
        st.success(f"{num_assets} assets selected.")


    # Set Portfolio Weights

    st.subheader("2. Set Portfolio Weights")

    selected_tickers = st.session_state.selected_tickers

    entered_weights = {}

    for ticker in selected_tickers:
        weight_key = f"weight_{ticker}"

        # Initialize a widget only if it has no saved value.
        if weight_key not in st.session_state:
            st.session_state[weight_key] = (
                st.session_state.portfolio_weights.get(ticker, 0.0) * 100
            )

        entered_weights[ticker] = st.number_input(
            f"{ticker} weight (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key=weight_key
        )


    # Analyze Portfolio


    analyze_button = st.button("Analyze Portfolio")

    if analyze_button:
        total_weight = sum(entered_weights.values())

        if not np.isclose(total_weight, 100.0):
            st.error(
                f"Portfolio weights must sum to 100%. "
                f"Current total: {total_weight:.1f}%"
            )
        else:
            st.session_state.portfolio_weights = pd.Series({
                ticker: weight / 100
                for ticker, weight in entered_weights.items()
            })

            # Save the success message before restarting.
            st.session_state.portfolio_submitted = True

            # Recalculate the dashboard using the new weights.
            st.rerun()

    # Display the success message after the rerun.
    if st.session_state.get("portfolio_submitted", False):
        st.success("Portfolio submitted successfully.")
        st.session_state.portfolio_submitted = False

    # Display the saved portfolio weights.
    portfolio_weights = st.session_state.portfolio_weights

    portfolio_display = pd.DataFrame({
        "Stock": portfolio_weights.index,
        "Weight": portfolio_weights.values
    })

    portfolio_display["Weight"] = portfolio_display["Weight"].map(
        lambda x: f"{x:.1%}"
    )

    st.dataframe(
        portfolio_display,
        use_container_width=True,
        hide_index=True
    )

    st.divider()


# --------------------------------------------------
# Current Portfolio
# --------------------------------------------------

    st.header("Current Portfolio")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Annualized Return",
        f"{metrics['annualized_return']:.2%}"
    )

    col2.metric(
        "Annualized Volatility",
        f"{metrics['annualized_volatility']:.2%}"
    )

    col3.metric(
        "Sharpe Ratio",
        f"{metrics['sharpe_ratio']:.3f}"
    )

    col4.metric(
        "Maximum Drawdown",
        f"{metrics['max_drawdown']:.2%}"
    )

    col5.metric(
        "Risk Class",
        current_risk_class
    )

    st.divider()

# --------------------------------------------------
# Risk Diagnosis
# --------------------------------------------------
with tab_risk:

    st.header("Risk Diagnosis")

    st.write(
        "Risk contribution shows how much each holding contributes "
        "to the overall portfolio risk."
    )

    risk_display = pd.DataFrame({
        "Stock": current_risk_contribution.index,
        "Risk Contribution": current_risk_contribution.values
    })

    risk_display["Risk Contribution"] = risk_display[
        "Risk Contribution"
    ].map(
        lambda x: f"{x:.2%}"
    )

    st.dataframe(
        risk_display,
        use_container_width=True,
        hide_index=True
    )

    top_risk_asset = current_risk_contribution.idxmax()
    top_risk_share = current_risk_contribution.max()

    st.info(
        f"**Largest risk contributor:** {top_risk_asset} "
        f"({top_risk_share:.2%} of total portfolio risk)"
    )

    st.subheader("Portfolio Risk Classification")

    st.caption(
        "Risk classification is relative to the historical volatility "
        "distribution of simulated portfolios constructed from the available "
        "15-stock universe. It is not a universal or regulatory risk standard."
    )

    st.metric(
        "Risk Class",
        current_risk_class
    )

    st.divider()

# --------------------------------------------------
# Optimization
# --------------------------------------------------
with tab_optimization:

    st.header("Portfolio Optimization")

    st.write(
        "Two hypothetical allocations are generated based on minimizing variance and maximizing returns"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Minimum Variance")

        st.write(
            "Hypothetical allocation designed to minimize "
            "historical portfolio volatility."
        )

        min_variance_display = pd.DataFrame({
            "Stock": min_variance_weights.index,
            "Weight": min_variance_weights.values
        })

        min_variance_display["Weight"] = (
            min_variance_display["Weight"]
            .map(lambda x: f"{x:.2%}")
        )

        st.dataframe(
            min_variance_display,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Annualized Volatility",
            f"{min_variance_metrics['annualized_volatility']:.2%}"
        )

        st.metric(
        "Risk Class",
        min_variance_risk_class
        )


    with col2:

        st.subheader("Maximum Sharpe")

        st.write(
            "Hypothetical allocation designed to maximize "
            "historical Sharpe ratio."
        )

        max_sharpe_display = pd.DataFrame({
            "Stock": max_sharpe_weights.index,
            "Weight": max_sharpe_weights.values
        })

        max_sharpe_display["Weight"] = (
            max_sharpe_display["Weight"]
            .map(lambda x: f"{x:.2%}")
        )

        st.dataframe(
            max_sharpe_display,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Sharpe Ratio",
            f"{max_sharpe_metrics['sharpe_ratio']:.3f}"
        )

        st.metric(
        "Risk Class",
        max_sharpe_risk_class
        )

    st.subheader("Risk Contribution")

    risk_col1, risk_col2 = st.columns(2)

    with risk_col1:

        st.write("Minimum Variance")

        min_risk_display = pd.DataFrame({
            "Stock": min_variance_risk_contribution.index,
            "Risk Contribution": min_variance_risk_contribution.values
        })

        min_risk_display["Risk Contribution"] = (
            min_risk_display["Risk Contribution"]
            .map(lambda x: f"{x:.2%}")
        )

        st.dataframe(
            min_risk_display,
            use_container_width=True,
            hide_index=True
        )


    with risk_col2:

        st.write("Maximum Sharpe")

        max_risk_display = pd.DataFrame({
            "Stock": max_sharpe_risk_contribution.index,
            "Risk Contribution": max_sharpe_risk_contribution.values
        })

        max_risk_display["Risk Contribution"] = (
            max_risk_display["Risk Contribution"]
            .map(lambda x: f"{x:.2%}")
        )

        st.dataframe(
            max_risk_display,
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# Before vs After
# --------------------------------------------------

    st.header("Before vs After")

    st.write(
        "Comparison of current portfolio vs the two optimized portfolios"
    )

# Create a display-only table.
# Keep the original comparison_table numeric and unchanged.
    percentage_rows = [
        "Annualized Return",
        "Annualized Volatility",
        "Maximum Drawdown"
    ]

    comparison_display = comparison_table.copy().astype(object)

# Format percentage rows for display only
    for row in percentage_rows:
        if row in comparison_display.index:
            comparison_display.loc[row] = comparison_table.loc[row].map(
                lambda x: f"{x:.2%}" if pd.notna(x) else "-"
            )

# Format Sharpe Ratio for display only
    if "Sharpe Ratio" in comparison_display.index:
        comparison_display.loc["Sharpe Ratio"] = (
            comparison_table.loc["Sharpe Ratio"].map(
                lambda x: f"{x:.3f}" if pd.notna(x) else "-"
            )
        )

    st.dataframe(
        comparison_display,
        use_container_width=True
    )

    st.divider()

    st.subheader("Risk Classification")

    risk_class_comparison = pd.DataFrame({
        "Portfolio": [
            "Current Portfolio",
            "Minimum Variance",
            "Maximum Sharpe"
        ],
        "Risk Class": [
            current_risk_class,
            min_variance_risk_class,
            max_sharpe_risk_class
        ]
    })

    st.dataframe(
        risk_class_comparison,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Portfolio Allocation Comparison")

    allocation_comparison = pd.DataFrame({
        "Current Portfolio": portfolio_weights,
        "Minimum Variance": min_variance_weights,
        "Maximum Sharpe": max_sharpe_weights
    }).fillna(0)


    def style_allocation_column(col):
        styles = pd.Series("", index=col.index)

        styles.loc[col.idxmax()] = (
            "color: #800000; font-weight: bold;"
        )

        styles.loc[col.idxmin()] = (
            "color: #228B22; font-weight: bold;"
        )

        return styles


    allocation_styled = (
        allocation_comparison.style
        .format("{:.2%}")
        .apply(style_allocation_column, axis=0)
    )

    st.dataframe(
        allocation_styled,
        use_container_width=True
    )

    st.subheader("Risk Contribution Comparison")

    risk_comparison = pd.DataFrame({
        "Current Portfolio": current_risk_contribution,
        "Minimum Variance": min_variance_risk_contribution,
        "Maximum Sharpe": max_sharpe_risk_contribution
    }).fillna(0)


    def style_risk_column(col):
        styles = pd.Series("", index=col.index)

        styles.loc[col.idxmax()] = (
            "color: #800000; font-weight: bold;"
        )

        styles.loc[col.idxmin()] = (
            "color: #228B22; font-weight: bold;"
        )

        return styles


    risk_styled = (
        risk_comparison.style
        .format("{:.2%}")
        .apply(style_risk_column, axis=0)
    )

    st.dataframe(
        risk_styled,
        use_container_width=True
    )

# Visualizations

    
    st.subheader("Allocation vs Risk Contribution Across Portfolios")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    portfolios = [
        (
            "Current Portfolio",
            portfolio_weights,
            current_risk_contribution
        ),
        (
            "Minimum Variance",
            min_variance_weights,
            min_variance_risk_contribution
        ),
        (
            "Maximum Sharpe",
            max_sharpe_weights,
            max_sharpe_risk_contribution
        )
    ]

    for ax, (title, weights, risk_contribution) in zip(
        axes, portfolios
    ):
        comparison = pd.DataFrame({
            "Portfolio Weight": weights,
            "Risk Contribution": risk_contribution
        }).fillna(0)

        x = np.arange(len(comparison.index))
        width = 0.32

        ax.bar(
            x - width / 2,
            comparison["Portfolio Weight"] * 100,
            width,
            label="Portfolio Weight",
            color="#1F24A9",
            edgecolor="none"
        )

        ax.bar(
            x + width / 2,
            comparison["Risk Contribution"] * 100,
            width,
            label="Risk Contribution",
            color="#1FA992",
            edgecolor="none"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            comparison.index,
            rotation=45,
            ha="right",
            fontsize=8
        )

        ax.set_ylabel("Percentage (%)", fontsize=8)
        ax.set_title(title, fontsize=10, pad=8)
        ax.tick_params(axis="y", labelsize=8)

        # Cleaner appearance
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.2)
        ax.set_axisbelow(True)

    # One shared, compact legend above all three charts
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=8,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.5
    )

    # Reserve space for the shared legend
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


    st.subheader("Annualized Return Comparison")

    return_data = pd.Series({
        "Current Portfolio": metrics["annualized_return"],
        "Minimum Variance": min_variance_metrics["annualized_return"],
        "Maximum Sharpe": max_sharpe_metrics["annualized_return"]
    })

    fig, ax = plt.subplots(figsize=(4, 2.3))

    bars = ax.bar(
        return_data.index,
        return_data.values * 100,
        width=0.55,
        color="#1FA992",
        edgecolor="none"
    )

    ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=6
    )

    # Clean chart appearance
    ax.set_ylabel("Annualized Return (%)", fontsize=5)
    ax.set_title("Annualized Return Across Portfolios", fontsize=7, pad=8)
    ax.tick_params(axis="both", labelsize=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # Leave space for labels above bars
    ax.margins(y=0.18)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)



    st.subheader("Annualized Volatility Comparison")

    volatility_data = pd.Series({
        "Current Portfolio": metrics["annualized_volatility"],
        "Minimum Variance": min_variance_metrics["annualized_volatility"],
        "Maximum Sharpe": max_sharpe_metrics["annualized_volatility"]
    })

    fig, ax = plt.subplots(figsize=(4, 2.3))

    bars = ax.bar(
        volatility_data.index,
        volatility_data.values * 100,
        width=0.55,
        color="#1FA992",
        edgecolor="none"
    )

    ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=6
    )

    # Clean chart appearance
    ax.set_ylabel("Annualized Volatility (%)", fontsize=5)
    ax.set_title("Annualized Volatility Across Portfolios", fontsize=7, pad=8)
    ax.tick_params(axis="both", labelsize=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # Leave space for labels above bars
    ax.margins(y=0.18)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    
    st.subheader("Return vs Volatility Comparison")

    comparison = pd.DataFrame({
        "Annualized Return": [
            metrics["annualized_return"],
            min_variance_metrics["annualized_return"],
            max_sharpe_metrics["annualized_return"]
        ],
        "Annualized Volatility": [
            metrics["annualized_volatility"],
            min_variance_metrics["annualized_volatility"],
            max_sharpe_metrics["annualized_volatility"]
        ]
    }, index=[
        "Current Portfolio",
        "Minimum Variance",
        "Maximum Sharpe"
    ])

    x = np.arange(len(comparison.index))
    width = 0.32

    fig, ax = plt.subplots(figsize=(4, 2.3))

    ax.bar(
        x - width / 2,
        comparison["Annualized Return"] * 100,
        width=width,
        label="Annualized Return",
        color="#1F24A9",
        edgecolor="none"
    )

    ax.bar(
        x + width / 2,
        comparison["Annualized Volatility"] * 100,
        width=width,
        label="Annualized Volatility",
        color="#1FA992",
        edgecolor="none"
    )

    # Chart title and axis labels
    ax.set_title(
        "Annualized Return vs Volatility",
        fontsize=7,
        pad=8
    )
    ax.set_ylabel("Percentage (%)", fontsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        comparison.index,
        fontsize=5
    )
    ax.tick_params(axis="y", labelsize=5)

    # Compact legend above the chart
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=5,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.2
    )

    # Cleaner styling
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.set_axisbelow(True)
    ax.margins(y=0.20)

    plt.tight_layout()

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


    st.divider()
    st.subheader("Efficient Frontier")
    st.write(
        "Position of current portfolio with respect to the optimized portfolios and the efficient frontier."
    )

    fig, ax = plt.subplots(figsize=(5, 2.5))

    scatter = ax.scatter(
        simulated_portfolios_df["Volatility"] * 100,
        simulated_portfolios_df["Return"] * 100,
        c=simulated_portfolios_df["Sharpe Ratio"],
        cmap="viridis",
        alpha=0.45,
        s=6,
        label="Simulated Portfolios"
    )

    cbar = fig.colorbar(
    scatter,
    ax=ax,
    label="Sharpe Ratio",
    fraction=0.035,
    pad=0.03
    )

    # Reduce colorbar label size
    cbar.set_label("Sharpe Ratio", fontsize=6)

    # Reduce the numbers on the color scale
    cbar.ax.tick_params(labelsize=5)

    if not frontier_df.empty:
        ax.plot(
            frontier_df["Volatility"] * 100,
            frontier_df["Return"] * 100,
            color="black",
            linewidth=1.5,
            label="Efficient Frontier",
            zorder=3
        )
    else:
        st.warning(
            "The frontier optimizer did not converge for any target returns. "
            "The simulated portfolios are still shown."
        )

    ax.scatter(
        current_frontier_volatility * 100,
        current_frontier_return * 100,
        color="red",
        marker="X",
        s=70,
        edgecolor="black",
        label="Current Portfolio",
        zorder=5
    )
    ax.scatter(
        min_frontier_volatility * 100,
        min_frontier_return * 100,
        color="blue",
        marker="D",
        s=60,
        edgecolor="black",
        label="Minimum Variance",
        zorder=5
    )
    ax.scatter(
        max_frontier_volatility * 100,
        max_frontier_return * 100,
        color="orange",
        marker="*",
        s=90,
        edgecolor="black",
        label="Maximum Sharpe",
        zorder=5
    )

    ax.set_xlabel("Annualized Volatility (%)", fontsize=7)
    ax.set_ylabel("Annualized Expected Return (%)", fontsize=7)
    ax.set_title("Portfolio Efficient Frontier", fontsize=9, pad=5)
    ax.legend(
    loc="best",
    fontsize=7,
    frameon=False,
    markerscale=0.5,
    handlelength=1,
    labelspacing=0.3,
    borderaxespad=0.4
    )
    ax.tick_params(axis="both", labelsize=6)
    ax.grid(alpha=0.2)
    fig.tight_layout(pad=0.8)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)





# --------------------------------------------------
# GenAI
# --------------------------------------------------

with tab_genai:

    st.header("GenAI Explanation")

    st.write(
        "AI-assisted interpretation of portfolio risk, "
        "diversification and optimization results."
    )

    st.subheader("AI Portfolio Risk Analyst")

    st.caption(
        "Generate an explanation of your current portfolio "
        "and compare it with the optimized portfolios."
    )

    if st.button("Generate AI Risk Analysis", type="primary"):

        try:
            api_key = st.secrets["GEMINI_API_KEY"]

            # Initialize Gemini client
            client = genai.Client(api_key=api_key)

            # --------------------------------------------------
            # Prepare actual calculated results
            # --------------------------------------------------

            def clean_weights(weights):
                """Clean negligible floating-point weights."""
                cleaned = weights.astype(float).copy()
                cleaned[cleaned.abs() < 1e-8] = 0.0
                return cleaned.to_dict()

            portfolio_data = {
                "Current Portfolio": {
                    "risk_class": str(current_risk_class),
                    "annualized_return":
                        float(metrics["annualized_return"]),
                    "annualized_volatility":
                        float(metrics["annualized_volatility"]),
                    "sharpe_ratio":
                        float(metrics["sharpe_ratio"]),
                    "maximum_drawdown":
                        float(metrics["max_drawdown"]),
                    "allocations":
                        clean_weights(portfolio_weights),
                    "risk_contributions":
                        current_risk_contribution.astype(float).to_dict()
                },

                "Minimum Variance": {
                    "risk_class": str(min_variance_risk_class),
                    "annualized_return":
                        float(min_variance_metrics["annualized_return"]),
                    "annualized_volatility":
                        float(min_variance_metrics["annualized_volatility"]),
                    "sharpe_ratio":
                        float(min_variance_metrics["sharpe_ratio"]),
                    "maximum_drawdown":
                        float(min_variance_metrics["max_drawdown"]),
                    "allocations":
                        clean_weights(min_variance_weights),
                    "risk_contributions":
                        min_variance_risk_contribution.astype(float).to_dict()
                },

                "Maximum Sharpe": {
                    "risk_class": str(max_sharpe_risk_class),
                    "annualized_return":
                        float(max_sharpe_metrics["annualized_return"]),
                    "annualized_volatility":
                        float(max_sharpe_metrics["annualized_volatility"]),
                    "sharpe_ratio":
                        float(max_sharpe_metrics["sharpe_ratio"]),
                    "maximum_drawdown":
                        float(max_sharpe_metrics["max_drawdown"]),
                    "allocations":
                        clean_weights(max_sharpe_weights),
                    "risk_contributions":
                        max_sharpe_risk_contribution.astype(float).to_dict()
                }
            }

            # --------------------------------------------------
            # Prepare prompt
            # --------------------------------------------------

            prompt = f"""
You are an educational portfolio risk analyst
for a data science finance dashboard.

Analyze the following calculated portfolio statistics.

PORTFOLIO RESULTS:
{json.dumps(portfolio_data, indent=2, allow_nan=False)}

Write the response using these sections:

## 1. Current Portfolio Risk Summary

- Explain annualized volatility in clear language.
- Explain the current risk classification.
- Treat the risk classification as relative to this
  dashboard's classification methodology, not a universal
  or regulatory risk rating.
- Discuss concentration and diversification using
  the supplied allocations only.
- Identify the largest risk contributor, if it can
  be determined from the supplied values.
- Explain how allocation differs from risk contribution.

## 2. Portfolio Strategy Comparison

Compare:
- Current Portfolio
- Minimum Variance
- Maximum Sharpe

Discuss:
- Annualized return
- Annualized volatility
- Sharpe ratio
- Maximum drawdown
- Relevant allocation changes
- Relevant risk contribution changes

Explain the trade-offs supported by the statistics.

Describe optimizer results as historical, model-based
results, not guaranteed improvements.

## 3. Key Observations

Give exactly 3 concise observations grounded
in the supplied statistics.

## 4. Limitations

Briefly mention the following:
- Historical performance does not predict future results.
- Optimization results depend on the estimation period,
  data and assumptions.
- The analysis is educational and not investment advice.

IMPORTANT ANALYTICAL RULES:

1. Use only the supplied statistics for numerical claims.
2. Do not invent missing values, sector classifications,
   market events, or economic explanations.
3. Do not describe volatility risk contributions as
   tail risk. Maximum drawdown is a separate measure.
4. Do not call an asset a risk dampener solely because
   its risk contribution is smaller than its allocation.
5. Discuss concentration carefully. Do not claim
   diversification is adequate or inadequate without
   sufficient supporting evidence.
6. Do not describe any portfolio as universally optimal
   or suboptimal. Qualify comparisons as historical
   and conditional on the model's assumptions.
7. Treat negligible allocations as zero.
8. Do not claim that a change in allocation necessarily
   caused a change in returns or risk.
9. Distinguish percentage values from decimal values.
   Returns, volatility, drawdown and risk contributions
   are supplied in their original numeric units.
10. Do not recommend buying or selling securities.
11. Use clear, professional language suitable for
    a data science finance dashboard.
12. Format the response with clear headings and bullets.
"""

            # --------------------------------------------------
            # Generate analysis
            # --------------------------------------------------

            with st.spinner(
                "Gemini is analyzing your portfolio..."
            ):
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

            # --------------------------------------------------
            # Save successful response
            # --------------------------------------------------

            if response.text and response.text.strip():

                st.session_state["genai_analysis"] = (
                    response.text.strip()
                )

                st.session_state["genai_analysis_weights"] = (
                    portfolio_weights.copy()
                )

                st.session_state["genai_analysis_success"] = True

            else:
                st.warning(
                    "Gemini returned an empty response. "
                    "Your previous analysis, if any, is preserved."
                )

        except Exception as e:

            st.error(
                "AI analysis is temporarily unavailable. "
                "Your portfolio analytics are unaffected."
            )

            error_text = str(e).upper()

            if "503" in error_text or "UNAVAILABLE" in error_text:
                st.warning(
                    "Gemini may be experiencing temporary "
                    "service congestion. Please try again later."
                )

            elif (
                "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
            ):
                st.warning(
                    "Gemini's rate limit or quota may have "
                    "been reached. Check your API usage and quota."
                )

            else:
                st.caption(
                    f"Technical details: {type(e).__name__}: {e}"
                )

    # --------------------------------------------------
    # Display generated analysis
    # --------------------------------------------------

    if st.session_state.get("genai_analysis"):

        st.divider()
        st.subheader("AI-Generated Portfolio Insights")

        st.markdown(
            st.session_state["genai_analysis"]
        )

        # Check whether the analysis matches current holdings
        previous_weights = st.session_state.get(
            "genai_analysis_weights"
        )

        if previous_weights is not None:

            current_weights = portfolio_weights.reindex(
                previous_weights.index,
                fill_value=0.0
            )

            previous_weights_aligned = previous_weights.reindex(
                current_weights.index,
                fill_value=0.0
            )

            if not np.allclose(
                current_weights.to_numpy(dtype=float),
                previous_weights_aligned.to_numpy(dtype=float),
                atol=1e-8
            ):
                st.warning(
                    "Your portfolio weights have changed since "
                    "this analysis was generated. Generate a new "
                    "analysis to reflect your current portfolio."
                )

        st.caption(
            "AI-generated educational interpretation of historical "
            "statistics. Not investment advice."
        )

