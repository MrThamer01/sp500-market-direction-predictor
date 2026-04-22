# Presentation Slides Content
## AI-Assisted S&P 500 Direction Prediction System

---

## Slide 1: Title and Project Overview
**Slide title:** AI-Assisted S&P 500 Direction Prediction System

- Final project: next-day S&P 500 direction prediction.
- One integrated pipeline combining market and knowledge signals.
- Built for reproducible, chronology-safe evaluation.
- Delivered with diagnostics and interactive dashboard reporting.

**Speaker note (2-4 sentences):**  
This project presents one integrated AI-assisted system for predicting whether the S&P 500 closes up or down on the next trading day. We combine quantitative market features with structured knowledge features from financial text. The pipeline is designed to be modular, reproducible, and suitable for clear academic evaluation.

---

## Slide 2: Problem Statement
**Slide title:** Problem Statement

- Goal: predict next-day S&P 500 direction (UP/DOWN).
- Support decision-making with transparent, data-driven signals.
- Use only information available at prediction time.
- Evaluate performance with realistic time-ordered methodology.

**Speaker note (2-4 sentences):**  
The task is a binary classification problem focused on next-day market direction. We aim to provide a practical decision-support signal, not guaranteed profit prediction. A key requirement is strict temporal integrity so the model only uses information that would have been known at the time.

---

## Slide 3: Why the Problem Is Difficult
**Slide title:** Why This Problem Is Difficult

- Financial markets are noisy and non-stationary.
- Multiple drivers interact: technical, macroeconomic, and policy factors.
- Short-term direction signals can be weak and unstable.
- Knowledge signals may be sparse or inconsistent across time.

**Speaker note (2-4 sentences):**  
Market prediction is difficult because useful patterns are often small and change over time. Technical indicators alone may miss major context from macro and policy events. At the same time, text-derived knowledge signals are not always available with uniform coverage, which affects reliability.

---

## Slide 4: Our Integrated Solution
**Slide title:** Our Integrated AI-Assisted Solution

- Combine technical market features with structured knowledge features.
- Use deterministic extraction to convert headlines into daily signals.
- Merge signals into one model-ready feature table by date.
- Keep architecture modular for future extractor/data upgrades.

**Speaker note (2-4 sentences):**  
Our system integrates two complementary information streams: price/volume behavior and structured knowledge context. Headlines are transformed into interpretable daily features such as sentiment and event counts, then fused with technical features. This gives one coherent model input while preserving extensibility for future improvements.

---

## Slide 5: System Architecture
**Slide title:** System Architecture

- Market data ingestion (Yahoo Finance OHLCV).
- Technical feature engineering (trend, momentum, volatility, volume, calendar).
- Local headline ingestion and structured knowledge extraction.
- Feature fusion, model training/evaluation, and dashboard reporting.

**Architecture diagram note (for slide design):**  
Use boxes/arrows in this order:  
`Market Data Loader -> Technical Feature Engineering -> Feature Fusion -> Model Training & Evaluation -> Dashboard`  
and a parallel branch:  
`News Loader -> Knowledge Extraction -> (joins at) Feature Fusion`  
Add a small annotation near fusion: “Chronology-safe date alignment.”

**Speaker note (2-4 sentences):**  
The architecture has two upstream branches: market data and knowledge data. Both branches generate daily features that are fused into a single training table. After fusion, we run a standard, time-ordered ML workflow and present results in Streamlit.

---

## Slide 6: Model and Evaluation Methodology
**Slide title:** Model and Evaluation Methodology

- Model: HistGradientBoostingClassifier.
- Target: next-day S&P 500 direction (binary).
- Split: chronological train/test (no random shuffling).
- Metrics: accuracy, precision, recall, F1, ROC-AUC.
- Robustness checks: rolling window and coverage-aware analyses.

**Speaker note (2-4 sentences):**  
We selected a tree-based gradient boosting model that works well with tabular features. Evaluation is strictly chronological to avoid look-ahead bias. We report multiple classification metrics and include rolling-window robustness checks to test consistency across time regimes.

---

## Slide 7: Results and Key Finding
**Slide title:** Results and Key Finding

- The integrated system runs reliably across the full pipeline.
- Controlled internal analysis shows coverage-dependent behavior.
- With adequate knowledge coverage, average metric deltas are modestly positive.
- With low knowledge coverage, impact is negligible.
- Conclusion: integration is effective; data coverage is the main bottleneck.

**Speaker note (2-4 sentences):**  
Our key result is not a dramatic jump, but a consistent pattern tied to knowledge coverage. When coverage is sufficient, the knowledge component contributes modest positive average improvements. When coverage is sparse, gains disappear, which indicates the next priority is improving knowledge signal availability and quality.

---

## Slide 8: Limitations and Future Work
**Slide title:** Limitations and Future Work

- Current knowledge source is local scaffold data.
- Rule-based extraction is transparent but semantically limited.
- Effect sizes are modest and uncertainty remains.
- Future work: richer knowledge extraction and better data continuity.
- Future work: expanded robustness studies across regimes/configurations.

**Speaker note (2-4 sentences):**  
This system is a strong technical foundation, but not yet a production forecasting engine. The main limitations are knowledge-data realism and extraction depth. Our future work focuses on improving signal quality, expanding robustness testing, and strengthening confidence in observed gains.

---

## Backup Slide (Q&A Only): Internal Validation / Ablation Evidence
**Slide title:** Backup (Q&A): Internal Validation of Knowledge Contribution

- Controlled internal comparisons isolate knowledge component impact.
- Low-coverage windows show no measurable change.
- Adequate-coverage windows show modest positive average deltas.
- Bootstrap robustness intervals narrow with denser windows but still overlap zero.
- Interpretation: promising signal, conservative conclusion.

**Speaker note (2-4 sentences):**  
This backup slide provides the evidence behind our main claim. We used controlled internal comparisons to test the knowledge component under different coverage conditions. Results support a positive direction under adequate coverage, while still requiring cautious interpretation because uncertainty intervals remain overlapping zero.
