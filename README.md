# 📈 Smart Robo-Advisor

> An end-to-end AI-powered investment portfolio optimizer using **Modern Portfolio Theory** (Markowitz, Nobel Prize 1990).

## 🎯 What This Project Does

Takes the chaos out of investing. Given a risk appetite (Conservative / Balanced / Aggressive), this system:

1. Downloads live market data for 18 diversified assets (stocks, bonds, ETFs, gold, crypto)
2. Calculates expected returns and how assets move together (covariance)
3. Uses **convex optimization** (CVXPY) to find the mathematically optimal portfolio
4. Backtests the strategy on 5 years of historical data
5. Serves recommendations through a **Streamlit web app** anyone can use

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Yahoo Finance  │───▶│  Data Pipeline   │───▶│  CVXPY Optimizer│
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Streamlit UI   │◀───│   Backtester     │◀───│  Portfolios     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 📂 Project Structure

```
robo_advisor/
├── requirements.txt           # Python dependencies
├── step1_data_collection.py   # Download from Yahoo Finance
├── step2_data_processing.py   # Compute returns & covariance
├── step3_optimization.py      # The MPT engine (CVXPY)
├── step4_backtesting.py       # Test on historical data
├── step5_streamlit_app.py     # Deploy as web app
├── data/                      # Generated data
└── outputs/                   # Generated charts
```

## 🚀 How to Run (Beginner-Friendly)

### Step 1: Install Python (if not already)
Download from python.org (version 3.10+)

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the pipeline in order
```bash
python step1_data_collection.py
python step2_data_processing.py
python step3_optimization.py
python step4_backtesting.py
```

### Step 4: Launch the web app
```bash
streamlit run step5_streamlit_app.py
```
Then open http://localhost:8501 in your browser.

## 🌐 Deploy for Free (Make it Live!)

1. Push this project to **GitHub**
2. Go to **streamlit.io** → Sign in with GitHub
3. Click "Deploy app" → Select your repo
4. Done! You get a public URL like `your-app.streamlit.app`
5. Put this URL on your **resume** — it's a real working product!

## 📊 Key Concepts (For Your Interview)

| Concept | What it means |
|---|---|
| **Expected Return** | Average return we predict for each asset |
| **Covariance Matrix** | How asset returns move together (key to diversification) |
| **Efficient Frontier** | The set of optimal portfolios for every risk level |
| **Sharpe Ratio** | (Return − Risk-Free Rate) / Volatility — higher is better |
| **Max Drawdown** | Worst peak-to-trough loss — measures pain |
| **Walk-Forward Backtest** | Testing without "looking into the future" |
| **Convex Optimization** | Mathematical method guaranteed to find global optimum |

## ⚠️ Honest Limitations (Mention These — It Shows Maturity)

1. **Past ≠ Future**: Historical returns don't predict future returns
2. **Mean estimates are noisy**: Expected returns are notoriously hard to estimate
3. **Assumes normal returns**: Real markets have fat tails (crashes are more common than assumed)
4. **No transaction costs**: Real trading has fees and slippage
5. **No taxes**: Tax-loss harvesting isn't modeled

**How real funds improve this**: They use Black-Litterman, factor models (Fama-French), shrinkage estimators (Ledoit-Wolf), and CVaR optimization. These are GREAT next steps to mention you'd add.

## 💼 Business Impact

If this were a real fintech product:
- **Revenue model**: 0.25%-0.50% AUM fee (industry standard for robo-advisors)
- **At ₹100 Cr AUM**: ₹25-50 lakhs annual revenue
- **Customer benefit**: Lower management fees vs. mutual funds (1-2%) → meaningful savings compounded over decades
- **Scalability**: Marginal cost of serving each customer ≈ ₹0 (it's just code)

## 📜 License

Educational project. Not financial advice.
