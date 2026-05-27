"""
============================================================
STEP 2: DATA PROCESSING
============================================================
Purpose: Turn raw prices into the inputs our model needs:
         1. Expected returns (how much each asset earns)
         2. Covariance matrix (how assets move together)

WHY WE NEED THIS:
The optimizer doesn't care about prices ($150, $200, etc.).
It cares about RETURNS — percentage changes.
And it cares about how they MOVE TOGETHER.
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def calculate_returns(prices):
    """
    Convert prices to monthly returns (percent change).

    EXAMPLE:
    --------
    If Apple goes from $100 → $110, return = +10%
    If Apple goes from $110 → $99,  return = -10%

    Why log returns are sometimes used:
    - We use simple returns (pct_change) — easier for beginners
    - Log returns are slightly better for stats but harder to interpret
    - For this project, simple returns are fine
    """
    returns = prices.pct_change().dropna()
    return returns


def estimate_expected_returns(returns, method="historical_mean"):
    """
    Estimate how much each asset will earn IN THE FUTURE.

    METHODS:
    --------
    1. historical_mean: Just average past returns
       (Simple but biased — past ≠ future)

    2. ewma: Exponentially weighted (recent months matter more)
       (Better — adapts to changing markets)

    WHY THIS IS HARD (be honest in your interview!):
    - "Past returns do NOT guarantee future returns" — every fund says this
    - Real funds use complex models (CAPM, Fama-French, ML)
    - For a portfolio project, historical mean is acceptable
    """
    if method == "historical_mean":
        expected = returns.mean()

    elif method == "ewma":
        # Recent months get more weight
        expected = returns.ewm(span=12).mean().iloc[-1]

    # Annualize: monthly returns × 12
    annualized = expected * 12
    return annualized


def estimate_covariance(returns):
    """
    Calculate the COVARIANCE MATRIX — the most important piece!

    WHAT IS COVARIANCE?
    -------------------
    Positive  → Two assets move together (both go up, both go down)
    Negative  → Two assets move OPPOSITE (one up, other down)
    Zero      → No relationship

    WHY IT'S MAGICAL FOR DIVERSIFICATION:
    -------------------------------------
    If you own Asset A (risky) and Asset B (risky):
    - If covariance is HIGH → portfolio is still risky
    - If covariance is LOW or NEGATIVE → risks CANCEL OUT
    - This is the only "free lunch" in investing!

    Example:
    - Stocks + Gold often have NEGATIVE covariance
    - When stocks crash, gold often rises → cushions the fall
    """
    # Monthly covariance, annualized
    cov_matrix = returns.cov() * 12
    return cov_matrix


def plot_correlation_heatmap(returns, save_path="outputs/correlation_heatmap.png"):
    """
    Visualize how assets correlate.

    CORRELATION = covariance scaled to [-1, +1]
    Easier to interpret visually.

    RED   = move together (bad for diversification)
    BLUE  = move opposite (good for diversification)
    WHITE = independent (also good!)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    corr = returns.corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Correlation"})
    plt.title("Asset Correlation Heatmap\n(Red = move together, Blue = move opposite)",
              fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved correlation heatmap: {save_path}")


def plot_returns_distribution(returns, save_path="outputs/returns_distribution.png"):
    """Plot histogram of returns for each asset."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n_assets = len(returns.columns)
    n_cols = 4
    n_rows = (n_assets + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows))
    axes = axes.flatten()

    for i, col in enumerate(returns.columns):
        axes[i].hist(returns[col]*100, bins=20, color="steelblue", edgecolor="white")
        axes[i].axvline(0, color="red", linestyle="--", alpha=0.5)
        axes[i].set_title(col, fontweight="bold")
        axes[i].set_xlabel("Monthly Return %")
        axes[i].set_ylabel("Frequency")

    for j in range(i+1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Distribution of Monthly Returns", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"💾 Saved returns distribution: {save_path}")


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("ROBO-ADVISOR — STEP 2: DATA PROCESSING")
    print("=" * 60)

    # Load the prices we saved in Step 1
    prices = pd.read_csv("data/raw_prices.csv", index_col=0, parse_dates=True)
    print(f"Loaded prices: {prices.shape}")

    # Calculate returns
    returns = calculate_returns(prices)
    returns.to_csv("data/returns.csv")
    print(f"\n✅ Calculated returns: {returns.shape}")

    # Expected returns
    exp_returns = estimate_expected_returns(returns)
    exp_returns.to_csv("data/expected_returns.csv")
    print(f"\n📈 Annualized Expected Returns:")
    print(exp_returns.sort_values(ascending=False).apply(lambda x: f"{x:.2%}"))

    # Covariance matrix
    cov_matrix = estimate_covariance(returns)
    cov_matrix.to_csv("data/covariance_matrix.csv")
    print(f"\n✅ Saved covariance matrix: {cov_matrix.shape}")

    # Visualizations
    plot_correlation_heatmap(returns)
    plot_returns_distribution(returns)

    print("\n✅ DONE! Next step: run step3_optimization.py")
