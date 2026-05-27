import pandas as pd
import numpy as np

# Load data
prices = pd.read_csv("data/raw_prices.csv", index_col=0, parse_dates=True)
returns = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
cov = pd.read_csv("data/covariance_matrix.csv", index_col=0)

print("=" * 60)
print("PRICES")
print("=" * 60)
print(f"Shape: {prices.shape}")
print(f"NaN count per column:\n{prices.isna().sum()}")
print(f"\nFirst 3 rows:\n{prices.head(3)}")
print(f"\nLast 3 rows:\n{prices.tail(3)}")

print("\n" + "=" * 60)
print("RETURNS")
print("=" * 60)
print(f"Shape: {returns.shape}")
print(f"NaN count: {returns.isna().sum().sum()}")
print(f"Inf count: {np.isinf(returns.values).sum()}")
print(f"Max abs return: {returns.abs().max().max()}")

print("\n" + "=" * 60)
print("COVARIANCE MATRIX")
print("=" * 60)
print(f"Shape: {cov.shape}")
print(f"NaN count: {cov.isna().sum().sum()}")
print(f"Inf count: {np.isinf(cov.values).sum()}")

# Eigenvalue check (the real test)
eigenvalues = np.linalg.eigvalsh(cov.values)
print(f"\nMin eigenvalue: {eigenvalues.min()}")
print(f"Max eigenvalue: {eigenvalues.max()}")
print(f"Negative eigenvalues: {(eigenvalues < 0).sum()}")
print(f"Near-zero eigenvalues (< 1e-8): {(np.abs(eigenvalues) < 1e-8).sum()}")