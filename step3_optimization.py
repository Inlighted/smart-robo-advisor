"""
============================================================
STEP 3: PORTFOLIO OPTIMIZATION (The HEART of the project)
============================================================
Purpose: Find the BEST mix of assets for any risk appetite.

THIS IS WHERE MODERN PORTFOLIO THEORY HAPPENS!

WHAT WE BUILD:
1. Minimum-Variance Portfolio  (safest possible mix)
2. Maximum-Sharpe Portfolio    (best risk-adjusted return)
3. Efficient Frontier          (best portfolio for EVERY risk level)
4. Risk-profile based portfolios (Conservative / Balanced / Aggressive)

WHY CVXPY?
- It's a "convex optimizer" — guaranteed to find the global best
- Not like ML where you might get stuck in local minima
- One reason MPT is so trusted: the math is exact, not approximate
============================================================
"""

import cvxpy as cp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def _clean_cov(cov_matrix):
    """Make covariance matrix numerically stable."""
    cov = cov_matrix.values if hasattr(cov_matrix, 'values') else cov_matrix
    cov = (cov + cov.T) / 2  # Force symmetry
    cov = cov + np.eye(cov.shape[0]) * 1e-6  # Tiny ridge for stability
    return cov

# ----------------------------------------------------------
# CORE OPTIMIZATION FUNCTIONS
# ----------------------------------------------------------

def minimum_variance_portfolio(cov_matrix):
    """
    Find the portfolio with the LOWEST possible risk.

    THE MATH (in words):
    --------------------
    Minimize:    portfolio_variance = w' Σ w
    Subject to:  sum(w) = 1  (we invest 100% of money)
                 w >= 0      (no short selling — can't sell what we don't own)

    Where:
    - w = vector of weights (how much in each asset)
    - Σ = covariance matrix
    """
    n = cov_matrix.shape[0]
    w = cp.Variable(n)

    portfolio_variance = cp.quad_form(w, _clean_cov(cov_matrix), assume_PSD=True)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
    ]

    problem = cp.Problem(cp.Minimize(portfolio_variance), constraints)
    problem.solve(solver=cp.CLARABEL)

    weights = pd.Series(w.value, index=cov_matrix.index, name="weight")
    weights[weights < 1e-4] = 0  # Round near-zero to zero
    weights = weights / weights.sum()  # Re-normalize

    return weights


def maximum_sharpe_portfolio(expected_returns, cov_matrix, risk_free_rate=0.04):
    """
    Find the portfolio with the HIGHEST Sharpe Ratio.

    WHAT IS SHARPE RATIO?
    ---------------------
    Sharpe = (Return - Risk-Free-Rate) / Risk

    It tells you: "How much extra return per unit of risk?"
    Higher is better. Sharpe > 1 is good. Sharpe > 2 is great.

    Risk-free rate = what you'd earn with ZERO risk
    (e.g., US Treasury bills ≈ 4-5% currently)

    WHY THIS MATTERS:
    The max-Sharpe portfolio is the "Tangency Portfolio" —
    professional fund managers target this.
    """
    n = len(expected_returns)

    # Trick: maximize Sharpe is non-convex, so we transform it.
    # We minimize variance subject to fixed excess return.
    y = cp.Variable(n)
    excess = expected_returns.values - risk_free_rate

    constraints = [
        excess @ y == 1,
        y >= 0,
    ]
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, _clean_cov(cov_matrix), assume_PSD=True)), constraints)
    problem.solve(solver=cp.CLARABEL)

    weights = y.value / y.value.sum()
    weights = pd.Series(weights, index=expected_returns.index, name="weight")
    weights[weights < 1e-4] = 0
    weights = weights / weights.sum()

    return weights


def efficient_frontier(expected_returns, cov_matrix, n_points=50):
    """
    Build the entire EFFICIENT FRONTIER.

    For every possible target return, find the LOWEST risk portfolio.
    This curve shows the best portfolio for any risk appetite.

    Anything BELOW the frontier = inefficient (you can do better)
    Anything ON the frontier    = optimal
    Anything ABOVE the frontier = impossible
    """
    n = len(expected_returns)
    min_ret = expected_returns.min()
    max_ret = expected_returns.max()

    target_returns = np.linspace(min_ret, max_ret * 0.95, n_points)

    frontier_volatility = []
    frontier_returns = []
    frontier_weights = []

    for target in target_returns:
        w = cp.Variable(n)

        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            expected_returns.values @ w == target,
        ]

        problem = cp.Problem(
            cp.Minimize(cp.quad_form(w, _clean_cov(cov_matrix), assume_PSD=True)),
            constraints
        )

        try:
            problem.solve(solver=cp.CLARABEL)
            if w.value is not None and problem.status == "optimal":
                vol = np.sqrt(w.value @ cov_matrix.values @ w.value)
                frontier_volatility.append(vol)
                frontier_returns.append(target)
                frontier_weights.append(w.value)
        except:
            continue

    return (np.array(frontier_returns),
            np.array(frontier_volatility),
            np.array(frontier_weights))


# ----------------------------------------------------------
# RISK PROFILE-BASED PORTFOLIOS (FOR REAL USERS!)
# ----------------------------------------------------------

def get_portfolio_by_risk_profile(expected_returns, cov_matrix, profile="balanced"):
    """
    Build portfolios for different types of investors.

    PROFILES:
    ---------
    Conservative: low risk, low return
                  → retirees, near retirement
                  → "I can't afford to lose money"

    Balanced:     medium risk, medium return
                  → working professionals 30-50
                  → "I want growth but not crazy"

    Aggressive:   high risk, high return
                  → young investors with long time horizon
                  → "I can stomach big swings for big gains"
    """
    n = len(expected_returns)
    w = cp.Variable(n)

    # Risk aversion parameter (higher = more conservative)
    risk_aversion = {
        "conservative": 10.0,
        "balanced":      3.0,
        "aggressive":    1.0,
    }
    gamma = risk_aversion[profile]

    # Mean-Variance Utility: maximize (return - gamma × risk)
    portfolio_return = expected_returns.values @ w
    portfolio_risk = cp.quad_form(w, _clean_cov(cov_matrix), assume_PSD=True)

    objective = cp.Maximize(portfolio_return - gamma * portfolio_risk)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= 0.30,  # Max 30% in any single asset (safety rule)
    ]

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)

    weights = pd.Series(w.value, index=expected_returns.index, name="weight")
    weights[weights < 1e-4] = 0
    weights = weights / weights.sum()

    return weights


# ----------------------------------------------------------
# PORTFOLIO STATISTICS
# ----------------------------------------------------------

def portfolio_stats(weights, expected_returns, cov_matrix, risk_free_rate=0.04):
    """Calculate return, volatility, and Sharpe Ratio of a portfolio."""
    w = weights.values if isinstance(weights, pd.Series) else weights

    ret = float(expected_returns.values @ w)
    vol = float(np.sqrt(w @ cov_matrix.values @ w))
    sharpe = (ret - risk_free_rate) / vol if vol > 0 else 0

    return {
        "expected_return": ret,
        "volatility": vol,
        "sharpe_ratio": sharpe,
    }


# ----------------------------------------------------------
# VISUALIZATION
# ----------------------------------------------------------

def plot_efficient_frontier(expected_returns, cov_matrix,
                            save_path="outputs/efficient_frontier.png"):
    """Plot the efficient frontier with key portfolios marked."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Calculate frontier
    fr_ret, fr_vol, fr_w = efficient_frontier(expected_returns, cov_matrix)

    # Key portfolios
    min_var_w = minimum_variance_portfolio(cov_matrix)
    max_sharpe_w = maximum_sharpe_portfolio(expected_returns, cov_matrix)

    min_var_stats = portfolio_stats(min_var_w, expected_returns, cov_matrix)
    max_sharpe_stats = portfolio_stats(max_sharpe_w, expected_returns, cov_matrix)

    # Individual asset stats
    asset_vols = np.sqrt(np.diag(cov_matrix.values))
    asset_rets = expected_returns.values

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))

    ax.plot(fr_vol, fr_ret, "b-", linewidth=2.5, label="Efficient Frontier", zorder=3)
    ax.scatter(asset_vols, asset_rets, c="gray", s=80, alpha=0.6,
               label="Individual Assets", zorder=2)

    # Label assets
    for i, ticker in enumerate(expected_returns.index):
        ax.annotate(ticker, (asset_vols[i], asset_rets[i]),
                    fontsize=8, alpha=0.7, xytext=(5, 5), textcoords="offset points")

    # Key portfolios
    ax.scatter(min_var_stats["volatility"], min_var_stats["expected_return"],
               c="green", s=300, marker="*", label=f"Min-Variance (Safest)",
               edgecolor="black", linewidth=2, zorder=5)

    ax.scatter(max_sharpe_stats["volatility"], max_sharpe_stats["expected_return"],
               c="red", s=300, marker="*", label=f"Max-Sharpe (Best Risk-Adjusted)",
               edgecolor="black", linewidth=2, zorder=5)

    ax.set_xlabel("Annualized Volatility (Risk)", fontsize=12)
    ax.set_ylabel("Annualized Expected Return", fontsize=12)
    ax.set_title("Efficient Frontier — The Best Possible Portfolios",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved efficient frontier: {save_path}")


def plot_portfolio_pie(weights, title, save_path):
    """Pie chart of a portfolio."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    nonzero = weights[weights > 0.001].sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab20(np.linspace(0, 1, len(nonzero)))

    wedges, texts, autotexts = ax.pie(
        nonzero, labels=nonzero.index,
        autopct="%1.1f%%", colors=colors,
        startangle=90, textprops={"fontsize": 11}
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("ROBO-ADVISOR — STEP 3: OPTIMIZATION")
    print("=" * 60)

    # Load processed data
    exp_returns = pd.read_csv("data/expected_returns.csv", index_col=0).squeeze()
    cov_matrix = pd.read_csv("data/covariance_matrix.csv", index_col=0)

    print(f"\n📊 Loaded data: {len(exp_returns)} assets\n")

    # 1. Minimum Variance Portfolio
    print("=" * 60)
    print("PORTFOLIO 1: MINIMUM VARIANCE (Safest)")
    print("=" * 60)
    min_var = minimum_variance_portfolio(cov_matrix)
    stats = portfolio_stats(min_var, exp_returns, cov_matrix)
    print(min_var[min_var > 0.001].sort_values(ascending=False).apply(lambda x: f"{x:.2%}"))
    print(f"\nExpected Return: {stats['expected_return']:.2%}")
    print(f"Volatility:      {stats['volatility']:.2%}")
    print(f"Sharpe Ratio:    {stats['sharpe_ratio']:.2f}")
    min_var.to_csv("data/portfolio_min_variance.csv")
    plot_portfolio_pie(min_var, "Minimum Variance Portfolio",
                       "outputs/portfolio_min_variance.png")

    # 2. Maximum Sharpe Portfolio
    print("\n" + "=" * 60)
    print("PORTFOLIO 2: MAXIMUM SHARPE (Best Risk-Adjusted)")
    print("=" * 60)
    max_sharpe = maximum_sharpe_portfolio(exp_returns, cov_matrix)
    stats = portfolio_stats(max_sharpe, exp_returns, cov_matrix)
    print(max_sharpe[max_sharpe > 0.001].sort_values(ascending=False).apply(lambda x: f"{x:.2%}"))
    print(f"\nExpected Return: {stats['expected_return']:.2%}")
    print(f"Volatility:      {stats['volatility']:.2%}")
    print(f"Sharpe Ratio:    {stats['sharpe_ratio']:.2f}")
    max_sharpe.to_csv("data/portfolio_max_sharpe.csv")
    plot_portfolio_pie(max_sharpe, "Maximum Sharpe Portfolio",
                       "outputs/portfolio_max_sharpe.png")

    # 3. Risk Profiles
    for profile in ["conservative", "balanced", "aggressive"]:
        print(f"\n" + "=" * 60)
        print(f"PORTFOLIO 3: {profile.upper()} INVESTOR")
        print("=" * 60)
        port = get_portfolio_by_risk_profile(exp_returns, cov_matrix, profile)
        stats = portfolio_stats(port, exp_returns, cov_matrix)
        print(port[port > 0.001].sort_values(ascending=False).apply(lambda x: f"{x:.2%}"))
        print(f"\nExpected Return: {stats['expected_return']:.2%}")
        print(f"Volatility:      {stats['volatility']:.2%}")
        print(f"Sharpe Ratio:    {stats['sharpe_ratio']:.2f}")
        port.to_csv(f"data/portfolio_{profile}.csv")
        plot_portfolio_pie(port, f"{profile.title()} Portfolio",
                           f"outputs/portfolio_{profile}.png")

    # 4. Efficient Frontier
    print("\n" + "=" * 60)
    print("PLOTTING EFFICIENT FRONTIER...")
    print("=" * 60)
    plot_efficient_frontier(exp_returns, cov_matrix)

    print("\n✅ DONE! Next step: run step4_backtesting.py")
