import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from backend.portfolio import (
    calculate_portfolio_metrics,
    calculate_risk_diagnosis,
    classify_portfolio_risk,
    optimize_minimum_variance,
    optimize_maximum_sharpe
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

st.caption(
    "An AI-explained interactive dashboard for portfolio risk diagnosis and optimization."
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

DATA_RAW = Path("data/raw")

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
        default=st.session_state.selected_tickers
    )

    if st.button("Done Selecting Assets"):

        if not selected_assets:
            st.error("Please select at least one asset.")

        else:
            st.session_state.selected_tickers = selected_assets

            st.success(
                f"{len(selected_assets)} assets selected."
            )


    # Set Portfolio Weights

    st.subheader("2. Set Portfolio Weights")

    selected_tickers = st.session_state.selected_tickers

    entered_weights = {}

    default_weights = {
        ticker: weight * 100
        for ticker, weight in DEFAULT_PORTFOLIO.items()
    }

    for ticker in selected_tickers:

        entered_weights[ticker] = st.number_input(
            f"{ticker} weight (%)",
            min_value=0.0,
            max_value=100.0,
            value=default_weights.get(ticker, 0.0),
            step=1.0,
            key=f"weight_{ticker}"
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

            portfolio_weights = st.session_state.portfolio_weights

            st.success("Portfolio submitted successfully.")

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

    comparison_display = comparison_table.copy()

    percentage_rows = [
        "Annualized Return",
        "Annualized Volatility",
        "Maximum Drawdown"
    ]

    comparison_display.loc[percentage_rows] = (
        comparison_display.loc[percentage_rows]
        .map(lambda x: f"{x:.2%}")
    )

    comparison_display.loc["Sharpe Ratio"] = (
        comparison_display.loc["Sharpe Ratio"]
        .map(lambda x: f"{x:.3f}")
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

    allocation_display = allocation_comparison.map(
        lambda x: f"{x:.2%}"
    )

    st.dataframe(
        allocation_display,
        use_container_width=True
    )

    st.subheader("Risk Contribution Comparison")

    risk_comparison = pd.DataFrame({
        "Current Portfolio": current_risk_contribution,
        "Minimum Variance": min_variance_risk_contribution,
        "Maximum Sharpe": max_sharpe_risk_contribution
    }).fillna(0)

    risk_display = risk_comparison.map(
        lambda x: f"{x:.2%}"
    )

    st.dataframe(
        risk_display,
        use_container_width=True
    )

# Visualizations

    st.subheader("Allocation vs Risk Contribution Across Portfolios")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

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
        axes,
        portfolios
    ):

        comparison = pd.DataFrame({
            "Portfolio Weight": weights,
            "Risk Contribution": risk_contribution
        }).fillna(0)

        x = np.arange(len(comparison.index))
        width = 0.35

        ax.bar(
            x - width / 2,
            comparison["Portfolio Weight"] * 100,
            width,
            label="Portfolio Weight"
        )

        ax.bar(
            x + width / 2,
            comparison["Risk Contribution"] * 100,
            width,
            label="Risk Contribution"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            comparison.index,
            rotation=45
        )

        ax.set_ylabel("Percentage (%)")
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Annualized Return Comparison")

    return_data = pd.Series({
        "Current Portfolio": metrics["annualized_return"],
        "Minimum Variance": min_variance_metrics["annualized_return"],
        "Maximum Sharpe": max_sharpe_metrics["annualized_return"]
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        return_data.index,
        return_data.values * 100
    )

    ax.set_ylabel("Annualized Return (%)")
    ax.set_title("Annualized Return Across Portfolios")

    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()

    st.pyplot(fig)

    st.subheader("Annualized Volatility Comparison")

    volatility_data = pd.Series({
        "Current Portfolio": metrics["annualized_volatility"],
        "Minimum Variance": min_variance_metrics["annualized_volatility"],
        "Maximum Sharpe": max_sharpe_metrics["annualized_volatility"]
    })

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        volatility_data.index,
        volatility_data.values * 100
    )

    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_title("Annualized Volatility Across Portfolios")

    ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()

    st.pyplot(fig)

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
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.bar(
        x - width/2,
        comparison["Annualized Return"] * 100,
        width,
        label="Annualized Return"
    )

    ax.bar(
        x + width/2,
        comparison["Annualized Volatility"] * 100,
        width,
        label="Annualized Volatility"
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison.index)
    ax.set_title("Annualized Return vs Volatility")
    ax.legend()

    plt.tight_layout()
    st.pyplot(fig)

# --------------------------------------------------
# GenAI
# --------------------------------------------------

with tab_genai:

    st.header("GenAI Explanation")

    st.warning(
        "GenAI explains the statistical results."
    )