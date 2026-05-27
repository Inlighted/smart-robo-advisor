"""
============================================================
STEP 5: STREAMLIT WEB APP (DEPLOYMENT)
============================================================
Purpose: Turn our model into a REAL product anyone can use.

WHY STREAMLIT?
- Pure Python — no HTML/CSS/JavaScript needed
- Free hosting on streamlit.io
- Used by real data scientists in production
- Perfect for beginner-friendly demos

HOW TO RUN:
  pip install streamlit
  streamlit run step5_streamlit_app.py

THEN GO TO: http://localhost:8501

HOW TO DEPLOY (FREE):
1. Push project to GitHub
2. Go to streamlit.io
3. Connect GitHub → Deploy → DONE!
   You'll get a URL like:  https://your-app.streamlit.app
4. Add this link to your RESUME — it's a real working product!
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

from step3_optimization import (
    minimum_variance_portfolio,
    maximum_sharpe_portfolio,
    get_portfolio_by_risk_profile,
    portfolio_stats,
    efficient_frontier,
)

# ----------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------
st.set_page_config(
    page_title="Smart Robo-Advisor",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Smart Robo-Advisor")
st.markdown("### *AI-powered portfolio optimization using Modern Portfolio Theory*")
st.markdown("---")


# ----------------------------------------------------------
# SIDEBAR — User Input
# ----------------------------------------------------------
with st.sidebar:
    st.header("🎯 Your Investment Profile")

    # Risk profile
    risk_profile = st.selectbox(
        "What is your risk appetite?",
        ["Conservative (Low Risk)", "Balanced (Medium Risk)", "Aggressive (High Risk)"],
        index=1,
    )

    # Investment amount
    amount = st.number_input(
        "How much do you want to invest? (₹)",
        min_value=10000,
        max_value=100000000,
        value=500000,
        step=10000,
    )

    # Time horizon
    horizon = st.slider(
        "Time horizon (years)",
        min_value=1, max_value=30, value=10,
    )

    st.markdown("---")
    st.markdown("### 📚 About")
    st.markdown(
        "Built using **Modern Portfolio Theory** "
        "(Harry Markowitz, Nobel Prize 1990)."
    )


# ----------------------------------------------------------
# LOAD DATA (Cached so it's fast)
# ----------------------------------------------------------
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_data():
    """Load latest data from Yahoo Finance."""
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA",
               "JPM", "JNJ", "WMT", "XOM",
               "SPY", "QQQ", "TLT", "BND", "GLD", "VXUS"]

    prices = pd.DataFrame()
    for t in tickers:
        try:
            stock = yf.Ticker(t)
            hist = stock.history(period="5y", interval="1mo")
            if not hist.empty:
                prices[t] = hist['Close']
        except:
            pass

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.ffill().dropna()
    return prices


with st.spinner("Loading latest market data..."):
    prices = load_data()

returns = prices.pct_change().dropna()
exp_returns = returns.mean() * 12
cov_matrix = returns.cov() * 12


# ----------------------------------------------------------
# OPTIMIZE
# ----------------------------------------------------------
profile_map = {
    "Conservative (Low Risk)": "conservative",
    "Balanced (Medium Risk)":  "balanced",
    "Aggressive (High Risk)":  "aggressive",
}
profile_key = profile_map[risk_profile]

with st.spinner("🧠 Building your optimal portfolio..."):
    weights = get_portfolio_by_risk_profile(exp_returns, cov_matrix, profile_key)
    stats = portfolio_stats(weights, exp_returns, cov_matrix)


# ----------------------------------------------------------
# DISPLAY RESULTS
# ----------------------------------------------------------
st.header(f"💼 Your Recommended Portfolio: {risk_profile}")

# Key Metrics Row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Expected Annual Return", f"{stats['expected_return']:.2%}")
with col2:
    st.metric("Annual Volatility (Risk)", f"{stats['volatility']:.2%}")
with col3:
    st.metric("Sharpe Ratio", f"{stats['sharpe_ratio']:.2f}",
              help="Higher is better. >1 = good, >2 = great")
with col4:
    future_value = amount * ((1 + stats['expected_return']) ** horizon)
    st.metric(f"Estimated value in {horizon}y", f"₹{future_value:,.0f}")

st.markdown("---")

# ----------------------------------------------------------
# CHARTS ROW
# ----------------------------------------------------------
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("📊 Asset Allocation")
    nonzero_weights = weights[weights > 0.001].sort_values(ascending=False)

    fig_pie = go.Figure(data=[go.Pie(
        labels=nonzero_weights.index,
        values=nonzero_weights.values,
        hole=0.4,
        textinfo="label+percent",
    )])
    fig_pie.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("💰 Rupee Allocation")
    allocation = nonzero_weights * amount
    alloc_df = pd.DataFrame({
        "Asset": nonzero_weights.index,
        "Weight": nonzero_weights.values,
        "Amount (₹)": allocation.values,
    })
    alloc_df["Weight"] = alloc_df["Weight"].apply(lambda x: f"{x:.2%}")
    alloc_df["Amount (₹)"] = alloc_df["Amount (₹)"].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(alloc_df, hide_index=True, use_container_width=True)

# ----------------------------------------------------------
# EFFICIENT FRONTIER
# ----------------------------------------------------------
st.markdown("---")
st.subheader("📈 The Efficient Frontier")
st.markdown(
    "This curve shows the BEST possible portfolios. "
    "Your portfolio (red star) sits on this curve."
)

with st.spinner("Calculating efficient frontier..."):
    fr_ret, fr_vol, _ = efficient_frontier(exp_returns, cov_matrix, n_points=30)

fig_ef = go.Figure()

# Frontier
fig_ef.add_trace(go.Scatter(
    x=fr_vol, y=fr_ret,
    mode="lines", name="Efficient Frontier",
    line=dict(color="blue", width=3),
))

# Individual assets
asset_vols = np.sqrt(np.diag(cov_matrix.values))
fig_ef.add_trace(go.Scatter(
    x=asset_vols, y=exp_returns.values,
    mode="markers+text", name="Individual Assets",
    text=exp_returns.index,
    textposition="top center",
    marker=dict(size=10, color="gray"),
))

# Your portfolio
fig_ef.add_trace(go.Scatter(
    x=[stats["volatility"]], y=[stats["expected_return"]],
    mode="markers", name="Your Portfolio",
    marker=dict(size=20, color="red", symbol="star",
                line=dict(width=2, color="black")),
))

fig_ef.update_layout(
    xaxis_title="Risk (Volatility)",
    yaxis_title="Expected Return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
    hovermode="closest",
)
st.plotly_chart(fig_ef, use_container_width=True)


# ----------------------------------------------------------
# DISCLAIMER
# ----------------------------------------------------------
st.markdown("---")
st.warning(
    "⚠️ **Disclaimer:** This is an educational project. Past returns do not guarantee future returns. "
    "Do not use this for actual investment decisions without consulting a registered financial advisor."
)
