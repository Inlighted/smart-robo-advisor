"""
Generate realistic synthetic data for demo (since Yahoo Finance is blocked in sandbox).
On your local machine, step1_data_collection.py will use REAL data from Yahoo Finance.
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("data", exist_ok=True)

# Realistic parameters based on actual historical data
ASSETS = {
    "AAPL": (0.0180, 0.075),  # (monthly mean return, monthly std)
    "MSFT": (0.0175, 0.065),
    "GOOG": (0.0155, 0.072),
    "AMZN": (0.0150, 0.085),
    "META": (0.0190, 0.095),
    "NVDA": (0.0350, 0.130),
    "JPM":  (0.0110, 0.058),
    "JNJ":  (0.0065, 0.038),
    "WMT":  (0.0095, 0.045),
    "XOM":  (0.0090, 0.068),
    "SPY":  (0.0110, 0.045),
    "QQQ":  (0.0150, 0.060),
    "TLT":  (-0.0020, 0.052),  # Bonds have done poorly recently
    "BND":  (0.0008, 0.020),
    "GLD":  (0.0080, 0.045),
    "VXUS": (0.0060, 0.048),
    "BTC-USD": (0.0250, 0.180),
    "ETH-USD": (0.0220, 0.220),
}

n_months = 60  # 5 years
dates = pd.date_range(end="2025-10-31", periods=n_months, freq="ME")

# Create correlated returns
n_assets = len(ASSETS)
tickers = list(ASSETS.keys())

# Build a realistic correlation structure
corr = np.eye(n_assets)
# Tech stocks correlate with each other
tech_idx = [0, 1, 2, 3, 4, 5, 11]  # AAPL, MSFT, GOOG, AMZN, META, NVDA, QQQ
for i in tech_idx:
    for j in tech_idx:
        if i != j:
            corr[i, j] = 0.65
# Stock ETFs correlate with stocks
corr[10, tech_idx] = 0.75
corr[tech_idx, 10] = 0.75
# Bonds negatively correlate with stocks
for i in [12, 13]:  # TLT, BND
    for j in tech_idx + [10]:
        corr[i, j] = -0.25
        corr[j, i] = -0.25
# Gold weak correlation
for j in tech_idx + [10]:
    corr[14, j] = 0.05
    corr[j, 14] = 0.05
# Crypto somewhat correlates with tech
for i in [16, 17]:
    for j in tech_idx:
        corr[i, j] = 0.45
        corr[j, i] = 0.45
corr[16, 17] = 0.85
corr[17, 16] = 0.85

# Make positive semi-definite
eigvals = np.linalg.eigvalsh(corr)
if eigvals.min() < 0:
    corr = corr + (-eigvals.min() + 0.01) * np.eye(n_assets)
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)

# Build covariance from std and correlation
stds = np.array([v[1] for v in ASSETS.values()])
means = np.array([v[0] for v in ASSETS.values()])
cov = corr * np.outer(stds, stds)

# Generate returns
returns = np.random.multivariate_normal(means, cov, size=n_months)

# Convert to prices starting at 100
prices = pd.DataFrame(np.cumprod(1 + returns, axis=0) * 100,
                       index=dates, columns=tickers)

# Add a market shock in month 20 to make it realistic (mini-crash)
prices.iloc[20:23] *= 0.92

prices.to_csv("data/raw_prices.csv")
print(f"✅ Generated synthetic data: {prices.shape}")
print(f"   Date range: {prices.index.min().date()} → {prices.index.max().date()}")
print(prices.head())
