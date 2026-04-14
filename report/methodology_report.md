# Methodology Report — S&P 500 Market Direction Prediction

## 1. Problem Statement

Can we predict whether the S&P 500 index will close higher or lower on the next trading day, using only historical price and volume data?

This is a **binary classification** problem: the target is 1 (UP) if tomorrow's close exceeds today's close, and 0 (DOWN) otherwise.

---

## 2. Why the S&P 500?

Individual stocks are driven by company-specific noise — earnings surprises, management changes, sector-specific disruptions. The S&P 500 is a broad market index that smooths out single-stock volatility and reflects the overall U.S. equity market. This gives the model cleaner, more stable patterns to learn from compared to predicting any single stock.

---

## 3. Why yfinance?

Transparency in data sourcing is essential. `yfinance` connects directly to Yahoo Finance's public market data. We know exactly where every data point originates. There are no black-box data pipelines, no proprietary feeds, and no hidden transformations. The data includes standard OHLCV (Open, High, Low, Close, Volume) columns for every trading day.

---

## 4. Why HistGradientBoostingClassifier?

### How It Works

Unlike linear models (e.g., Logistic Regression) that assign a single weight to each feature, gradient boosting builds a **sequence of decision trees**. Each tree corrects the errors of the ensemble so far:

1. Start with a rough prediction.
2. Compute the residual error.
3. Build a small tree that predicts the error.
4. Add that tree's contribution (scaled by the learning rate) to the ensemble.
5. Repeat.

This **iterative self-correction** is powerful for noisy data where no single linear rule captures the pattern well.

### Why "Hist" (Histogram-Based)?

`HistGradientBoostingClassifier` bins continuous features into discrete histograms before building trees. This makes it significantly faster than traditional gradient boosting on large datasets, handles missing values natively, and produces comparable accuracy.

### Key Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `max_iter` | 300 | Upper bound on trees; early stopping prevents using all |
| `max_depth` | 5 | Limits tree complexity to reduce overfitting |
| `learning_rate` | 0.05 | Small steps for stable convergence |
| `min_samples_leaf` | 20 | Prevents leaves with too few observations |
| `early_stopping` | True | Stops when validation loss plateaus |
| `n_iter_no_change` | 30 | Patience before stopping |

---

## 5. Feature Engineering

We compute 26 features organized into five categories:

### Trend Indicators (9 features)
- **SMA_5, SMA_20, SMA_50**: Simple Moving Averages at 5, 20, and 50 days — capture short, medium, and long-term trends.
- **EMA_12, EMA_26**: Exponential Moving Averages — give more weight to recent prices.
- **MACD, MACD_Signal, MACD_Histogram**: Moving Average Convergence Divergence — a widely used trend-following momentum indicator.
- **SMA_5_vs_SMA_20**: Binary crossover signal (1 when short-term MA is above medium-term MA).

### Momentum Indicators (6 features)
- **RSI_14**: Relative Strength Index — identifies overbought (>70) and oversold (<30) conditions.
- **ROC_5, ROC_20**: Rate of Change — percentage price change over 5 and 20 days.
- **Daily_Return**: Previous day's percentage return.
- **Return_5d, Return_20d**: Cumulative returns over 5 and 20 days.

### Volatility Indicators (5 features)
- **Bollinger_Upper, Bollinger_Lower, Bollinger_Width**: Bollinger Bands — measure price relative to its recent volatility envelope.
- **ATR_14**: Average True Range — 14-day measure of daily price range.
- **Volatility_20d**: Rolling 20-day standard deviation of returns.

### Volume Indicators (2 features)
- **Volume_SMA_20**: 20-day average volume.
- **Volume_Ratio**: Today's volume divided by 20-day average — detects unusual trading activity.

### Calendar Features (4 features)
- **Day_of_Week, Month**: Capture seasonal and day-of-week effects.
- **Is_Month_End, Is_Quarter_End**: Institutional rebalancing often occurs at period boundaries.

### Why the `ta` Library?
Rather than implementing indicators from scratch (error-prone), we use the `ta` (Technical Analysis) library, which provides tested, widely-used implementations.

---

## 6. Train/Test Split — Time-Based

Financial data is inherently sequential. Random train/test splitting would **leak future information** into the training set (look-ahead bias). Instead, we split chronologically:

- **Training set**: First 80% of rows (sorted by date).
- **Test set**: Last 20% of rows.

This mirrors real-world deployment: the model is trained on past data and evaluated on unseen future data.

---

## 7. Evaluation Results

### Metrics

The model is evaluated on the held-out test set using:

- **Accuracy**: Fraction of correct predictions.
- **Precision**: Of predictions labeled "Up", how many were actually up?
- **Recall**: Of actual "Up" days, how many did we catch?
- **F1-Score**: Harmonic mean of precision and recall.
- **ROC-AUC**: Area under the ROC curve — measures how well the model separates Up and Down across all thresholds.
- **Confusion Matrix**: Breakdown of true positives, true negatives, false positives, and false negatives.

### Naive Baseline

The S&P 500 has a historical upward bias — it goes up roughly 54% of trading days. A model that always predicts "Up" achieves ~54% accuracy. Our model must beat this baseline to demonstrate it has learned something meaningful.

### Interpretation

Market prediction is inherently difficult. Financial markets are influenced by countless unobservable factors (geopolitical events, policy changes, institutional flows, sentiment). Achieving accuracy in the 52–58% range is considered a meaningful edge. Even modest improvements over the baseline, when applied consistently, can have significant cumulative impact.

---

## 8. Adversarial Challenges

| Challenge | Description | Mitigation |
|-----------|-------------|------------|
| Incomplete Knowledge | Many market-moving factors are unobservable | Diverse technical indicators serve as proxy signals |
| Noisy Observations | Raw prices contain random fluctuations | Smoothed indicators (moving averages, RSI) filter noise |
| Deceptive Signals | False breakouts and temporary patterns | Sequential correction in boosting resists single misleading signals; time-based split detects overfitting |
| Regime Changes | Market behavior shifts over time | Periodic retraining on recent data |

---

## 9. Limitations

1. **No external data**: The model uses only price/volume data. News, earnings, macroeconomic indicators, and sentiment are excluded by design.
2. **Regime sensitivity**: A model trained on a bull market may underperform during a crash, and vice versa. Periodic retraining is essential.
3. **Transaction costs ignored**: Even if the model predicts direction correctly 55% of the time, transaction costs and slippage could erode or eliminate the edge in live trading.
4. **Not financial advice**: This system is a research and educational tool. It should not be used as the sole basis for investment decisions.

---

## 10. Conclusion

This project demonstrates a complete machine-learning pipeline for financial market prediction: transparent data sourcing, systematic feature engineering, a well-motivated model choice, rigorous evaluation with no data leakage, and an accessible web interface. While perfect market prediction remains impossible, the system provides a principled framework for exploring what structured market data can and cannot tell us about tomorrow's direction.
