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


def calculate_efficient_frontier(
    weights,
    daily_returns,
    min_variance_weights,
    n_simulations=5000,
    n_frontier_points=40,
    random_seed=42
):
    """
    Calculate simulated portfolios and an approximate long-only
    efficient frontier for the tickers in the supplied portfolio.

    Returns a dictionary containing:
      - simulated_portfolios: random portfolio return/volatility/Sharpe data
      - frontier: optimized return/volatility points
      - expected_returns: annualized arithmetic mean returns by ticker
      - covariance_matrix: annualized covariance matrix
    """
    tickers = weights.index
    asset_returns = daily_returns.loc[:, tickers].dropna()

    expected_returns = asset_returns.mean() * 252
    covariance_matrix = asset_returns.cov() * 252

    mu = expected_returns.to_numpy()
    cov = covariance_matrix.to_numpy()
    n_assets = len(tickers)

    # Simulate long-only portfolios whose weights sum to 1.
    rng = np.random.default_rng(random_seed)
    simulated_weights = rng.dirichlet(
        np.ones(n_assets),
        size=n_simulations
    )

    simulated_returns = simulated_weights @ mu
    simulated_variances = np.einsum(
        "ij,jk,ik->i",
        simulated_weights,
        cov,
        simulated_weights
    )
    simulated_volatilities = np.sqrt(
        np.maximum(simulated_variances, 0)
    )

    simulated_sharpe = np.divide(
        simulated_returns,
        simulated_volatilities,
        out=np.zeros_like(simulated_returns),
        where=simulated_volatilities > 0
    )

    simulated_portfolios = pd.DataFrame({
        "Return": simulated_returns,
        "Volatility": simulated_volatilities,
        "Sharpe Ratio": simulated_sharpe
    })

    # Start at the minimum-variance portfolio's expected return.
    min_variance_return = float(
        min_variance_weights.reindex(tickers).to_numpy() @ mu
    )

    # The maximum asset expected return is the long-only upper bound.
    # The optimizer may skip a target if numerical convergence fails.
    upper_return = float(mu.max())
    target_returns = np.linspace(
        min_variance_return,
        upper_return,
        n_frontier_points
    )

    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    frontier_points = []
    initial_guess = min_variance_weights.reindex(tickers).to_numpy()

    for target_return in target_returns:
        constraints = [
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0
            },
            {
                "type": "eq",
                "fun": lambda w, target=target_return:
                    float(w @ mu) - target
            }
        ]

        result = minimize(
            lambda w: float(w @ cov @ w),
            initial_guess,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-10}
        )

        if result.success:
            optimized_weights = result.x
            variance = float(optimized_weights @ cov @ optimized_weights)
            frontier_points.append({
                "Return": float(optimized_weights @ mu),
                "Volatility": float(np.sqrt(max(variance, 0.0)))
            })
            # Warm-start the next target from the last successful solution.
            initial_guess = optimized_weights

    frontier = pd.DataFrame(
        frontier_points,
        columns=["Return", "Volatility"]
    ).sort_values("Return").reset_index(drop=True)

    return {
        "simulated_portfolios": simulated_portfolios,
        "frontier": frontier,
        "expected_returns": expected_returns,
        "covariance_matrix": covariance_matrix
    }
