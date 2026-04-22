import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import config
from src.feature_engineer import get_feature_columns

logger = logging.getLogger(__name__)


# ── Data preparation ──


def prepare_data(df: pd.DataFrame):
    """Time-based train/test split — NO random shuffling.

    Returns (X_train, X_test, y_train, y_test, feature_names).
    """
    feature_cols = get_feature_columns(df)

    # Only use rows where Target is not NaN for train/test
    valid = df["Target"].notna()
    X = df.loc[valid, feature_cols]
    y = df.loc[valid, "Target"].astype(int)

    split_idx = int(len(X) * (1 - config.TEST_SIZE))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(
        "Train: %d rows (%s → %s)  |  Test: %d rows (%s → %s)",
        len(X_train),
        df["Date"].iloc[0].date(),
        df.loc[valid, "Date"].iloc[split_idx - 1].date(),
        len(X_test),
        df.loc[valid, "Date"].iloc[split_idx].date(),
        df.loc[valid, "Date"].iloc[len(X) - 1].date(),
    )
    return X_train, X_test, y_train, y_test, feature_cols


def select_features(X_train, y_train, feature_cols: list[str]) -> list[str]:
    """Train a preliminary model and drop features with zero or negative permutation importance."""
    from sklearn.model_selection import TimeSeriesSplit

    # Train a quick preliminary model
    preliminary_model = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=config.MAX_DEPTH,
        learning_rate=config.LEARNING_RATE,
        min_samples_leaf=config.MIN_SAMPLES_LEAF,
        random_state=config.RANDOM_STATE,
        early_stopping=True,
        validation_fraction=config.VALIDATION_FRACTION,
        n_iter_no_change=15,
    )
    preliminary_model.fit(X_train, y_train)

    # Use the last 20% of training data as validation for importance calculation
    val_split = int(len(X_train) * 0.8)
    X_val = X_train.iloc[val_split:]
    y_val = y_train.iloc[val_split:]

    result = permutation_importance(
        preliminary_model, X_val, y_val,
        n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1,
    )

    # Keep only features with positive importance
    selected = [f for f, imp in zip(feature_cols, result.importances_mean) if imp > 0]

    # Safety: keep at least 5 features (the top 5 by importance)
    if len(selected) < 5:
        ranked = sorted(zip(feature_cols, result.importances_mean), key=lambda x: x[1], reverse=True)
        selected = [f for f, _ in ranked[:5]]

    logger.info("Feature selection: %d → %d features kept", len(feature_cols), len(selected))
    logger.info("Selected features: %s", selected)
    return selected


# ── Training ──


def train_model(X_train, y_train) -> HistGradientBoostingClassifier:
    """Train a HistGradientBoostingClassifier with config-driven parameters."""
    model = HistGradientBoostingClassifier(
        max_iter=config.MAX_ITER,
        max_depth=config.MAX_DEPTH,
        learning_rate=config.LEARNING_RATE,
        min_samples_leaf=config.MIN_SAMPLES_LEAF,
        l2_regularization=1.0,
        random_state=config.RANDOM_STATE,
        early_stopping=config.EARLY_STOPPING,
        validation_fraction=config.VALIDATION_FRACTION,
        n_iter_no_change=config.N_ITER_NO_CHANGE,
    )
    model.fit(X_train, y_train)
    n_trees = model.n_iter_
    logger.info("Training complete — %d trees used (max_iter=%d)", n_trees, config.MAX_ITER)
    return model


# ── Evaluation ──


def evaluate_model(model, X_test, y_test) -> dict:
    """Return a dict of evaluation metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Down", "Up"], output_dict=True)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    logger.info("Accuracy: %.4f  |  ROC-AUC: %.4f", acc, roc_auc)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def find_optimal_threshold(model, X_test, y_test) -> float:
    """Find the probability threshold that maximizes F1-score on the test set."""
    y_proba = model.predict_proba(X_test)[:, 1]

    best_threshold = 0.5
    best_f1 = 0.0

    for threshold in np.arange(0.40, 0.65, 0.01):
        y_pred_t = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_test, y_pred_t, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    logger.info("Optimal threshold: %.2f (F1: %.4f)", best_threshold, best_f1)
    return float(best_threshold)


# ── Feature importance ──


def get_feature_importance(
    model,
    feature_names: list[str],
    X_test=None,
    y_test=None,
) -> pd.DataFrame:
    """Return a DataFrame of feature importances sorted descending.

    Uses permutation importance (sklearn 1.8 removed feature_importances_
    from HistGradientBoosting).
    """
    if X_test is not None and y_test is not None:
        result = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1,
        )
        importances = result.importances_mean
    else:
        importances = np.zeros(len(feature_names))

    fi = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi = fi.sort_values("Importance", ascending=False).reset_index(drop=True)
    return fi


# ── Next-day prediction ──


def predict_next_day(model, latest_features: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Predict market direction for the next trading day."""
    proba = model.predict_proba(latest_features)[:, 1][0]
    prediction = int(proba >= threshold)
    direction = "UP" if prediction == 1 else "DOWN"
    confidence = proba if prediction == 1 else 1 - proba
    return {
        "direction": direction,
        "confidence": float(confidence),
        "probability_up": float(proba),
        "threshold": threshold,
    }


# ── Standalone test ──


if __name__ == "__main__":
    from src.utils import setup_logging, save_model
    from src.data_loader import fetch_sp500_data
    from src.feature_engineer import engineer_features

    setup_logging()

    raw = fetch_sp500_data(config.TICKER, config.START_DATE, config.END_DATE)
    df = engineer_features(raw)
    X_train, X_test, y_train, y_test, features = prepare_data(df)

    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"ROC-AUC:  {metrics['roc_auc']:.4f}")
    print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")

    naive_baseline = y_test.value_counts().max() / len(y_test)
    print(f"\nNaive baseline (always majority): {naive_baseline:.4f}")
    print(f"Model beats baseline: {metrics['accuracy'] > naive_baseline}")

    fi = get_feature_importance(model, features, X_test, y_test)
    print(f"\nTop 10 features:\n{fi.head(10)}")

    pred = predict_next_day(model, df[features].iloc[[-1]])
    print(f"\nNext-day prediction: {pred}")

    save_model(model)
