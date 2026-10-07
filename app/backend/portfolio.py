import numpy as np
import pandas as pd
from scipy.optimize import minimize

def calculate_portfolio_metrics(weights, daily_returns):

    portfolio_returns = daily_returns[weights.index].dot(weights)

    cumulative_return = (1 + portfolio_returns).prod() - 1

    years = (
        portfolio_returns.index[-1]
        - portfolio_returns.index[0]
    ).days / 365.25

    annualized_return = (
        (1 + cumulative_return) ** (1 / years)
    ) - 1

    annualized_volatility = (
        portfolio_returns.std() * np.sqrt(252)
    )

    sharpe_ratio = (
        annualized_return / annualized_volatility
    )

    portfolio_value = (1 + portfolio_returns).cumprod()

    running_max = portfolio_value.cummax()

    drawdown = (
        portfolio_value / running_max
    ) - 1

    max_drawdown = drawdown.min()

    return {
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown
    }


def calculate_risk_diagnosis(weights, daily_returns):

    tickers = weights.index

    portfolio_returns = daily_returns[tickers]

    # Annualized covariance matrix
    covariance_matrix = portfolio_returns.cov() * 252

    w = weights.values
    cov = covariance_matrix.values

    # Portfolio volatility
    portfolio_volatility = np.sqrt(
        w @ cov @ w
    )

    # Marginal contribution to risk
    marginal_contribution = (
        cov @ w
    ) / portfolio_volatility

    # Component contribution to risk
    component_contribution = (
        w * marginal_contribution
    )

    # Percentage contribution to total portfolio risk
    risk_contribution = (
        component_contribution / portfolio_volatility
    )

    risk_contribution = pd.Series(
        risk_contribution,
        index=tickers
    )

    return portfolio_volatility, risk_contribution


def classify_portfolio_risk(
    portfolio_volatility,
    low_threshold,
    high_threshold
):
    if portfolio_volatility < low_threshold:
        return "Low"
    elif portfolio_volatility <= high_threshold:
        return "Moderate"
    else:
        return "High"


def optimize_minimum_variance(weights, daily_returns):

    tickers = weights.index
    n_assets = len(tickers)

    covariance_matrix = (
        daily_returns[tickers].cov() * 252
    )

    initial_weights = weights.values

    bounds = tuple(
        (0, 1)
        for _ in range(n_assets)
    )

    constraints = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }

    def portfolio_variance(w):
        return (
            w
            @ covariance_matrix.values
            @ w
        )

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    optimized_weights = pd.Series(
        result.x,
        index=tickers
    )

    return optimized_weights


def optimize_maximum_sharpe(weights, daily_returns):

    tickers = weights.index
    n_assets = len(tickers)

    covariance_matrix = (
        daily_returns[tickers].cov() * 252
    )

    expected_returns = (
        daily_returns[tickers].mean() * 252
    )

    initial_weights = weights.values

    bounds = tuple(
        (0, 1)
        for _ in range(n_assets)
    )

    constraints = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }

    def negative_sharpe(w):

        portfolio_return = (
            w @ expected_returns.values
        )

        portfolio_volatility = np.sqrt(
            w
            @ covariance_matrix.values
            @ w
        )

        sharpe = (
            portfolio_return
            / portfolio_volatility
        )

        return -sharpe

    result = minimize(
        negative_sharpe,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    optimized_weights = pd.Series(
        result.x,
        index=tickers
    )

    return optimized_weights