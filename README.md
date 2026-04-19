# S&P 500 Market Direction Predictor

An AI-powered decision-support system that predicts whether the S&P 500 index will rise or fall on the next trading day. The system fetches historical market data from Yahoo Finance, engineers technical indicator features, trains a **HistGradientBoostingClassifier**, and presents predictions through an interactive **Streamlit** web dashboard.

> **Disclaimer:** This project is for educational and research purposes only. It is NOT financial advice.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

The dashboard will open in your browser. On first launch, it automatically fetches data, trains the model, and displays predictions.

---

## Project Structure

```
.
├── app.py                     # Streamlit web dashboard (entry point)
├── config.py                  # All tunable parameters in one place
├── requirements.txt           # Python dependencies
├── runtime.txt                # Python version for Streamlit Community Cloud
├── README.md                  # This file
├── src/
│   ├── data_loader.py         # Fetch S&P 500 data via yfinance
│   ├── feature_engineer.py    # Technical indicator computation
│   ├── model.py               # Train, evaluate, predict
│   └── utils.py               # Save/load model, logging, helpers
├── models/
│   └── trained_model.joblib   # Saved model (generated after first run)
├── notebooks/
│   └── exploration.ipynb      # Optional EDA notebook
└── report/
    └── methodology_report.md  # Methodology and analysis report
```

**Workspace tip:** Open this folder as the Cursor/VS Code workspace root (the folder that contains `app.py` and `.git`). Streamlit’s **Deploy** button looks for a Git repository at the project root; a parent folder without `.git` will show “not connected to GitHub.”

---

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (from this project root): `git push origin master` (or `main` if you rename the branch).
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize the app if prompted.
3. **New app** → pick the GitHub repo `MrThamer01/sp500-market-direction-predictor` (or your fork).
4. **Main file path:** `app.py` · **Branch:** `master` (or `main`).
5. Deploy. The service installs dependencies from `requirements.txt` and runs `streamlit run app.py`.

No API keys are required for the default Yahoo Finance data source. Do not commit secrets; use Streamlit **Secrets** only if you add private credentials later.

---

## How It Works

1. **Data Acquisition** — Downloads daily OHLCV data for `^GSPC` (S&P 500) from Yahoo Finance via `yfinance`.
2. **Feature Engineering** — Computes 26 technical features: trend indicators (SMA, EMA, MACD), momentum (RSI, ROC), volatility (Bollinger Bands, ATR), volume signals, and calendar features.
3. **Model Training** — Uses `HistGradientBoostingClassifier` with a **time-based train/test split** (80/20) to prevent look-ahead bias. Early stopping prevents overfitting.
4. **Prediction** — Produces a binary UP/DOWN prediction with a confidence score for the next trading day.
5. **Dashboard** — Displays the prediction, recent price charts, model performance metrics, and feature importances.

---

## Configuration

All parameters are centralized in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TICKER` | `^GSPC` | Yahoo Finance symbol |
| `START_DATE` | `2010-01-01` | Training data start |
| `MAX_ITER` | `300` | Max boosting iterations |
| `LEARNING_RATE` | `0.05` | Step size per tree |
| `TEST_SIZE` | `0.2` | Fraction held for testing |

---

## Tech Stack

- **Python 3.10+**
- **yfinance** — market data
- **pandas / numpy** — data processing
- **ta** — technical analysis indicators
- **scikit-learn** — HistGradientBoostingClassifier
- **Streamlit** — web dashboard
- **Plotly / Matplotlib / Seaborn** — visualizations
