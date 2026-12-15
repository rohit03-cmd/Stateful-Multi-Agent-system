"""End-to-end ML training & cost-sensitive decision threshold pipeline.

Generates realistic imbalanced cluster telemetry, compares a LogisticRegression
baseline against HistGradientBoostingClassifier inside a leakage-free
ColumnTransformer pipeline, optimizes the probability threshold against
asymmetric business costs ($10,000 missed outage vs. $500 false alarm),
and exports the serialized model + business metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COST_FALSE_NEGATIVE = 10_000.0  # Unplanned outage / SLA penalty
COST_FALSE_POSITIVE = 500.0     # Unnecessary remediation / failover

NUMERIC_FEATURES = [
    "cpu_pct",
    "memory_pct",
    "p99_latency_ms",
    "error_rate_pct",
    "disk_io_wait_ms",
    "active_connections",
]
CATEGORICAL_FEATURES = ["region_tier"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def generate_cluster_telemetry(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create realistic imbalanced cluster telemetry with missingness and non-linear risk."""
    rng = np.random.default_rng(seed)

    cpu_pct = np.clip(rng.normal(52, 18, n_samples), 5, 99.5)
    memory_pct = np.clip(rng.normal(58, 16, n_samples), 10, 99.5)
    p99_latency_ms = np.clip(rng.lognormal(mean=4.8, sigma=0.55, size=n_samples), 20, 2500)
    error_rate_pct = np.clip(rng.exponential(scale=1.1, size=n_samples), 0.0, 25.0)
    disk_io_wait_ms = np.clip(rng.gamma(shape=2.2, scale=6.0, size=n_samples), 0.5, 120.0)
    active_connections = np.clip(rng.normal(420, 160, n_samples), 20, 1500)
    region_tier = rng.choice(["primary", "secondary", "edge"], size=n_samples, p=[0.5, 0.3, 0.2])

    # Non-linear latent incident log-odds (~14% base incident rate)
    tier_risk = np.where(region_tier == "edge", 0.9, np.where(region_tier == "secondary", 0.3, 0.0))
    logit = (
        -5.6
        + 0.08 * np.maximum(cpu_pct - 62, 0)
        + 0.07 * np.maximum(memory_pct - 68, 0)
        + 0.012 * np.maximum(p99_latency_ms - 220, 0)
        + 0.95 * error_rate_pct
        + 0.07 * np.maximum(disk_io_wait_ms - 18, 0)
        + 0.003 * np.maximum(active_connections - 550, 0)
        + 0.008 * np.maximum(cpu_pct - 68, 0) * np.maximum(error_rate_pct - 1.2, 0)
        + tier_risk
        + rng.normal(0, 0.35, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    incident = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "cpu_pct": np.round(cpu_pct, 2),
            "memory_pct": np.round(memory_pct, 2),
            "p99_latency_ms": np.round(p99_latency_ms, 2),
            "error_rate_pct": np.round(error_rate_pct, 3),
            "disk_io_wait_ms": np.round(disk_io_wait_ms, 2),
            "active_connections": np.round(active_connections, 0),
            "region_tier": region_tier,
            "incident": incident,
        }
    )

    # Inject ~3% realistic sensor missingness
    for col in ["cpu_pct", "p99_latency_ms", "disk_io_wait_ms"]:
        mask = rng.random(n_samples) < 0.03
        df.loc[mask, col] = np.nan

    return df


def build_preprocessor() -> ColumnTransformer:
    """Leakage-free preprocessing pipeline for numeric and categorical telemetry."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def compute_business_cost(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, Dict[str, int]]:
    """Compute asymmetric business cost = FN * $10,000 + FP * $500."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE)
    return total_cost, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def optimize_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> Tuple[float, float]:
    """Find the probability threshold that minimizes expected business cost on validation data."""
    best_threshold = 0.50
    best_cost = float("inf")
    for thresh in np.linspace(0.05, 0.90, 86):
        preds = (val_probs >= thresh).astype(int)
        cost, _ = compute_business_cost(y_val, preds)
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(round(thresh, 2))
    return best_threshold, best_cost


def evaluate_model(y_test: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Compute ML metrics + business cost comparison on the held-out test set."""
    preds_opt = (probs >= threshold).astype(int)
    preds_naive = (probs >= 0.50).astype(int)

    cost_opt, cm_opt = compute_business_cost(y_test, preds_opt)
    cost_naive, _ = compute_business_cost(y_test, preds_naive)
    no_ml_cost = float(int(y_test.sum()) * COST_FALSE_NEGATIVE)

    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1_score": round(float(f1_score(y_test, preds_opt, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, preds_opt, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds_opt, zero_division=0)), 4),
        "confusion_matrix": cm_opt,
        "test_cost_optimal_usd": round(cost_opt, 2),
        "test_cost_naive_050_usd": round(cost_naive, 2),
        "test_cost_no_ml_usd": round(no_ml_cost, 2),
        "net_savings_vs_no_ml_usd": round(no_ml_cost - cost_opt, 2),
        "cost_reduction_pct": round(((no_ml_cost - cost_opt) / no_ml_cost) * 100, 1) if no_ml_cost > 0 else 0.0,
    }


def train_and_export(output_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Train baseline + gradient boosted pipeline, optimize threshold, and save artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = generate_cluster_telemetry(n_samples=3000, seed=42)

    X = df[ALL_FEATURES]
    y = df["incident"].to_numpy()

    # 60% train, 20% validation (for threshold tuning), 20% held-out test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )

    candidates = {
        "logistic_regression_baseline": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=5,
            learning_rate=0.06,
            max_iter=150,
            class_weight="balanced",
            random_state=42,
        ),
    }

    best_name = ""
    best_pipeline = None
    best_threshold = 0.50
    best_val_cost = float("inf")
    comparison: Dict[str, Any] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)

        val_probs = pipe.predict_proba(X_val)[:, 1]
        opt_thresh, val_cost = optimize_threshold(y_val, val_probs)
        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_model(y_test, test_probs, opt_thresh)

        comparison[name] = {
            "optimal_threshold": opt_thresh,
            "val_expected_cost_usd": round(val_cost, 2),
            **test_metrics,
        }

        if val_cost < best_val_cost:
            best_val_cost = val_cost
            best_name = name
            best_pipeline = pipe
            best_threshold = opt_thresh

    # Save healthy baseline stats for explainability (z-score risk drivers)
    healthy_train = X_train[y_train == 0][NUMERIC_FEATURES]
    baseline_stats = {
        col: {
            "mean": round(float(healthy_train[col].mean()), 3),
            "std": round(float(max(healthy_train[col].std(), 1e-5)), 3),
        }
        for col in NUMERIC_FEATURES
    }

    model_path = output_dir / "risk_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "selected_model": best_name,
        "optimal_threshold": best_threshold,
        "dataset": {
            "name": "Synthetic Production Cluster Telemetry",
            "total_samples": int(len(df)),
            "incident_rate_pct": round(float(y.mean() * 100), 2),
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "features": ALL_FEATURES,
        },
        "business_costs": {
            "false_negative_outage_usd": COST_FALSE_NEGATIVE,
            "false_positive_remediation_usd": COST_FALSE_POSITIVE,
            "cost_ratio": f"{int(COST_FALSE_NEGATIVE / COST_FALSE_POSITIVE)}:1",
        },
        "test_metrics": comparison[best_name],
        "model_comparison": comparison,
        "healthy_baseline_stats": baseline_stats,
    }

    meta_path = output_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = train_and_export()
    print(f"Selected model: {result['selected_model']}")
    print(f"Optimal business threshold: {result['optimal_threshold']}")
    print(f"Test ROC-AUC: {result['test_metrics']['roc_auc']} | PR-AUC: {result['test_metrics']['pr_auc']}")
    print(
        f"Test Net Savings vs No-ML: ${result['test_metrics']['net_savings_vs_no_ml_usd']:,.2f} "
        f"({result['test_metrics']['cost_reduction_pct']}% cost reduction)"
    )
