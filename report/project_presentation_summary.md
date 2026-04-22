# AI-Assisted S&P 500 Direction Prediction System

## Problem Statement
Predict whether the S&P 500 index will close up or down on the next trading day using a practical, explainable, and reproducible machine learning workflow suitable for educational and research settings.

## Why This Problem Is Difficult
- Financial markets are noisy and influenced by many interacting factors.
- Market behavior changes over time, so patterns that worked in one period may weaken later.
- Purely technical indicators can miss important macroeconomic and policy context.
- Knowledge signals from news are useful but often sparse or inconsistently available.

## Our Solution
We built one integrated AI-assisted prediction system that combines:
- market-derived technical features from historical OHLCV data, and
- structured daily knowledge features extracted from financial headlines.

The system is modular, so each layer (data loading, feature engineering, knowledge extraction, feature fusion, modeling, and diagnostics) can be improved without redesigning the full pipeline.

## System Architecture
1. Load historical S&P 500 OHLCV data.
2. Generate technical indicators and calendar features.
3. Load local financial headline data.
4. Convert headlines into structured daily knowledge signals using deterministic extraction rules.
5. Merge market and knowledge features by date using chronology-safe assumptions.
6. Train and evaluate a classifier with time-ordered train/test splitting.
7. Serve predictions and diagnostics through a Streamlit dashboard.

## Data Sources
- **Market data:** Yahoo Finance (`^GSPC`) daily OHLCV.
- **Knowledge data:** local CSV headline files (tiny sample and expanded scaffold dataset).
- Current knowledge dataset is local/scaffold and intended for controlled development and evaluation.

## Feature Engineering
- Trend features: SMA, EMA, MACD family.
- Momentum features: RSI, ROC, daily and rolling returns.
- Volatility features: Bollinger bands, ATR, rolling volatility.
- Volume features: rolling volume average and volume ratio.
- Calendar features: day-of-week, month, month-end, quarter-end.

## Knowledge Extraction and Feature Fusion
- Headlines are transformed into daily structured signals:
  - sentiment counts and average sentiment score,
  - event counts (high-impact, earnings, macro, policy).
- Features are aggregated by date and merged with market features.
- Missing knowledge signals are safely filled with neutral defaults.
- Date alignment is explicitly documented to avoid obvious leakage in next-day prediction.

## Model and Evaluation Methodology
- Model: `HistGradientBoostingClassifier`.
- Target: next-day direction (up/down).
- Evaluation: strict chronological split (no random shuffling).
- Metrics: accuracy, precision, recall, F1, ROC-AUC.
- Additional internal diagnostics evaluate:
  - knowledge feature coverage,
  - feature usage/importance,
  - behavior across multiple rolling chronological windows.

## Main Findings
The integrated system is technically stable and reproducible, and it can incorporate structured knowledge signals without disrupting the core market-feature pipeline. Internal controlled evaluations indicate that the knowledge component is most useful when test-period knowledge coverage is sufficient. Under adequate coverage, average performance deltas are modestly positive; under low coverage, the effect is negligible. This suggests the main bottleneck is currently knowledge signal availability/quality, not pipeline integration.

## Limitations
- Current knowledge source is local scaffold data rather than production-grade real-time news ingestion.
- Rule-based extraction is transparent but limited in semantic depth.
- Effect sizes are modest, and robustness confidence intervals still overlap zero in current experiments.
- Performance is sensitive to knowledge coverage across time windows.

## Future Work
- Replace/augment rule-based extraction with richer NLP/LLM-based structured extraction.
- Improve knowledge data quality, breadth, and temporal continuity.
- Expand robustness checks across more rolling configurations and market regimes.
- Add calibration and uncertainty reporting for decision-support usage.
- Introduce lightweight model governance artifacts (dataset versioning, run metadata, experiment tracking).

## Speaking Points
- We built one integrated AI-assisted market-direction prediction system.
- The system combines quantitative market signals with structured knowledge signals.
- The pipeline remains chronology-safe, modular, and reproducible.
- The knowledge layer is already integrated and testable without changing model fundamentals.
- Internal controlled analysis shows knowledge helps most when coverage is adequate.
- Low knowledge coverage leads to little measurable impact, which is expected.
- Current results are promising but reported conservatively with clear limitations.

## Q&A / Backup Evidence
- We performed controlled internal ablation/comparison analyses to validate the knowledge component contribution.
- Across low-coverage windows, the knowledge component produced no measurable effect.
- Across adequate-coverage windows, average deltas were modestly positive for key metrics.
- This evidence supports the integration decision while highlighting that data coverage and knowledge quality are the next priorities.
