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

## V2 Knowledge Scaffold (Non-Breaking)

This project now includes a Version 2 scaffold that can combine market technical features with structured daily features derived from financial headlines.

- V1 remains the default path and is unchanged.
- V2 is opt-in through `config.py`.
- Current extractor is deterministic/rule-based (no paid APIs, no external LLMs, no vector DB).

### New Modules

- `src/news_loader.py` — Loads and validates local CSV headline data.
- `src/knowledge_extractor.py` — Converts headlines into daily knowledge features.
- `src/feature_fusion.py` — Merges market + knowledge features by date.
- `data/sample_news.csv` — Small local sample dataset for immediate testing.
- `data/sample_news_expanded.csv` — Expanded local scaffold dataset with broad date coverage.

### V1 vs V2 Toggle

In `config.py`:

- `USE_KNOWLEDGE_FEATURES = False` -> V1 behavior (default)
- `USE_KNOWLEDGE_FEATURES = True` -> V2 scaffold enabled
- `NEWS_DATA_PATH = "data/sample_news.csv"`
- `NEWS_DATA_PATH_OPTIONS` includes both tiny and expanded local datasets
- `KNOWLEDGE_MODE = "rule_based"`

In the app sidebar, use **News dataset** to switch between:

- `Tiny sample` -> `data/sample_news.csv`
- `Expanded scaffold` -> `data/sample_news_expanded.csv`

No model code changes are needed when switching datasets.

### Local News Dataset Notes

- `data/sample_news.csv` is intentionally tiny for smoke tests and schema checks.
- `data/sample_news_expanded.csv` is a broader scaffold dataset for coverage diagnostics and V2 impact testing.
- The expanded file is semi-synthetic (template-based headlines) and is included for local development only, not as a production news source.

### Multi-Window V1 vs V2 Experiments

To test whether V2 improvements are consistent (not split-specific), run:

```bash
python scripts/run_v1_v2_window_experiments.py
```

Design used:

- Rolling fixed-size chronological windows
- Default window size: 756 rows (~3 trading years)
- Step size: 126 rows (~6 trading months)
- For each window, V1 and V2 both use the existing `prepare_data` time split and the same metrics

Outputs:

- `report/experiments/v1_v2_window_results.csv` (window-level rows, V1 and V2)
- `report/experiments/v1_v2_window_summary.csv` (mean metrics + average deltas + outperformance counts)
- `report/experiments/v1_v2_coverage_bucket_summary.csv` (bucketed by test knowledge coverage)

Coverage bucket analysis (from saved results):

```bash
python scripts/summarize_coverage_buckets.py
```

Default bucket rule:

- `low`: test knowledge coverage < 20%
- `adequate`: test knowledge coverage >= 20%

Robustness/significance summary (bootstrap on paired per-window deltas):

```bash
python scripts/summarize_significance.py
```

Output:

- `report/experiments/v1_v2_significance_summary.csv`

Interpretation:

- `mean_delta_v2_minus_v1` > 0 suggests V2 is better on average for that metric.
- If the 95% bootstrap CI (`ci_lower`, `ci_upper`) is entirely above 0, the gain is more robust.
- If the CI overlaps 0, the observed gain may be noise at current sample size.

### Rule-Based Knowledge Features

The current deterministic extractor aggregates headlines by day and produces:

- `news_count`
- `positive_headline_count`
- `negative_headline_count`
- `neutral_headline_count`
- `avg_sentiment_score`
- `high_impact_event_count`
- `earnings_event_count`
- `macro_event_count`
- `policy_event_count`

Sentiment/event tagging is keyword-driven to keep the scaffold simple and transparent.

### Time Assumption and Leakage Note

Because sample news is date-only (no intraday timestamps), the scaffold assumes:

- News labeled on day `D` is available for feature row `D`.
- The target predicts next trading day (`D+1`), matching the existing setup.

This avoids obvious future leakage while keeping the first V2 step lightweight.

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
