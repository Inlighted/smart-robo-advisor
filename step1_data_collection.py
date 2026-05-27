"""
============================================================
STEP 1: DATA COLLECTION
============================================================
Project: Smart Robo-Advisor
Purpose: Download historical stock data we need to build portfolios

WHAT THIS FILE DOES (in simple words):
- Connects to Yahoo Finance (free, no API key needed)
- Downloads 5 years of price data for 18 different assets
- Saves the data to a CSV file so we don't re-download every time

WHY 5 YEARS OF DATA?
- Less than 2 years = not enough to see market cycles (bull + bear)
- More than 10 years = too old, market structure has changed
- 5 years = sweet spot — captures COVID crash + recovery + recent volatility
============================================================
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime

# ----------------------------------------------------------
# STEP 1.1 — Define our universe of assets
# ----------------------------------------------------------
# We picked these 18 assets to cover ALL major asset classes.
# This is what makes diversification actually work!
# ----------------------------------------------------------

ASSETS = {
    # --- US Large-Cap Tech (high growth, high risk) ---
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOG": "Alphabet (Google)",
    "AMZN": "Amazon",
    "META": "Meta (Facebook)",
    "NVDA": "Nvidia",

    # --- US Non-Tech (more stable) ---
    "JPM":  "JPMorgan Chase (Bank)",
    "JNJ":  "Johnson & Johnson (Healthcare)",
    "WMT":  "Walmart (Retail)",
    "XOM":  "ExxonMobil (Energy)",

    # --- ETFs (baskets — already diversified) ---
    "SPY":  "S&P 500 ETF",
    "QQQ":  "Nasdaq 100 ETF",

    # --- Bonds (low risk, anchor your portfolio) ---
    "TLT":  "20+ Year Treasury Bond ETF",
    "BND":  "Total Bond Market ETF",

    # --- Commodities (hedge against inflation) ---
    "GLD":  "Gold ETF",

    # --- International (geography diversification) ---
    "VXUS": "International Stocks ETF",

    # --- Crypto (optional high-risk satellite) ---
    #"BTC-USD": "Bitcoin",
    #"ETH-USD": "Ethereum",
}

TICKERS = list(ASSETS.keys())


# ----------------------------------------------------------
# STEP 1.2 — Download data
# ----------------------------------------------------------
def download_data(tickers, period="5y", interval="1mo"):
    """
    Download historical price data.

    Parameters:
    -----------
    tickers : list of stock symbols (e.g., ['AAPL', 'MSFT'])
    period  : how far back ('1y', '2y', '5y', '10y', 'max')
    interval: how often ('1d' = daily, '1wk' = weekly, '1mo' = monthly)

    WHY MONTHLY DATA?
    - Daily data has too much noise (random jumps)
    - Monthly data shows true trends
    - Less data points = faster training
    - Standard practice in finance research
    """
    print(f"Downloading {period} of {interval} data for {len(tickers)} assets...")

    prices = pd.DataFrame()

    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period, interval=interval)

            if hist.empty:
                print(f"  ⚠️  No data for {ticker}, skipping")
                continue

            prices[ticker] = hist['Close']
            print(f"  ✅ {ticker:10s} | {len(hist)} months | {ASSETS[ticker]}")

        except Exception as e:
            print(f"  ❌ Failed for {ticker}: {e}")

    return prices


# ----------------------------------------------------------
# STEP 1.3 — Clean and save the data
# ----------------------------------------------------------
def clean_and_save(prices, filepath="data/raw_prices.csv"):
    """
    Clean the data and save to CSV.

    CLEANING STEPS:
    1. Convert timezone-aware dates to plain dates (avoids merge bugs)
    2. Forward-fill missing values (if a market was closed that day)
    3. Drop any rows that are still empty (early dates with no data)
    """
    # Make sure folder exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Strip timezone (causes bugs later)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)

    # Forward-fill — if Monday is missing, use Friday's value
    prices = prices.ffill()

    # Backward-fill — for missing values at the start
    prices = prices.bfill()

    # Drop rows that are STILL all empty (very old dates)
    prices = prices.dropna(how="all")

    # Save
    prices.to_csv(filepath)
    print(f"\n💾 Saved cleaned data to: {filepath}")
    print(f"   Shape: {prices.shape[0]} rows × {prices.shape[1]} columns")
    print(f"   Date range: {prices.index.min().date()} → {prices.index.max().date()}")

    return prices


# ----------------------------------------------------------
# MAIN — Run everything
# ----------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("ROBO-ADVISOR — STEP 1: DATA COLLECTION")
    print("=" * 60)

    raw_prices = download_data(TICKERS, period="5y", interval="1mo")
    final_prices = clean_and_save(raw_prices)

    print("\n✅ DONE! Next step: run step2_data_processing.py")
