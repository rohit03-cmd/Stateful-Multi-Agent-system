import functools
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List

import joblib
import pandas as pd

from core.schemas import DatabaseQueryInput, DataFetchInput, TelemetrySample
from ml.train_pipeline import (
    ALL_FEATURES,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    NUMERIC_FEATURES,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WorkflowTools")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "risk_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

_model_cache = None
_metadata_cache: Dict[str, Any] | None = None


def load_ml_artifacts():
    """Lazily load serialized scikit-learn pipeline and business metadata."""
    global _model_cache, _metadata_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run 'python -m ml.train_pipeline'.")
        _model_cache = joblib.load(MODEL_PATH)
    if _metadata_cache is None:
        if METADATA_PATH.exists():
            _metadata_cache = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        else:
            _metadata_cache = {"optimal_threshold": 0.35, "healthy_baseline_stats": {}}
    return _model_cache, _metadata_cache


def get_model_metadata() -> Dict[str, Any]:
    """Return model card & business impact metrics for API/UI."""
    _, metadata = load_ml_artifacts()
    return metadata


def heuristic_fallback(fallback_fn: Callable[[Exception, tuple, dict], Dict[str, Any]]):
    """Intercepts runtime tool errors and routes to a safe deterministic fallback."""
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                logger.warning(f"[Fallback Route Triggered] '{func.__name__}' error: {exc}")
                return fallback_fn(exc, args, kwargs)
        return wrapper
    return decorator


def db_query_fallback(exc: Exception, args: tuple, kwargs: dict) -> Dict[str, Any]:
    return {
        "status": "fallback_applied",
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "data": [{"mock_id": 999, "status": "simulated_safe_state", "note": "Recovered via heuristic fallback"}],
    }


def fetch_fallback(exc: Exception, args: tuple, kwargs: dict) -> Dict[str, Any]:
    return {
        "status": "cached_fallback",
        "error_message": str(exc),
        "records": [{"metric": "cpu_load", "value": "42%", "timestamp": "cached"}],
    }


def risk_scoring_fallback(exc: Exception, args: tuple, kwargs: dict) -> Dict[str, Any]:
    return {
        "status": "fallback_applied",
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "node_id": getattr(args[0], "node_id", "Cluster-A") if args else "Cluster-A",
        "incident_probability": 0.65,
        "optimal_threshold": 0.35,
        "risk_tier": "FALLBACK_HIGH",
        "recommended_action": "recheck_telemetry",
        "expected_outage_cost_usd": round(0.65 * COST_FALSE_NEGATIVE, 2),
        "remediation_cost_usd": COST_FALSE_POSITIVE,
        "expected_net_savings_usd": 0.0,
        "top_risk_drivers": ["telemetry_stream_interrupted"],
        "note": "Recovered via deterministic heuristic fallback without crashing workflow.",
    }


def _compute_top_drivers(sample: TelemetrySample, baseline_stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rank telemetry features by positive z-score relative to healthy baseline."""
    drivers = []
    for feat in NUMERIC_FEATURES:
        val = getattr(sample, feat)
        if val is None or feat not in baseline_stats:
            continue
        mean = baseline_stats[feat]["mean"]
        std = baseline_stats[feat]["std"]
        z = (float(val) - mean) / max(std, 1e-5)
        if z > 0.5:
            drivers.append({"feature": feat, "value": val, "z_score": round(z, 2)})
    drivers.sort(key=lambda x: x["z_score"], reverse=True)
    return drivers[:3]


@heuristic_fallback(risk_scoring_fallback)
def predict_incident_risk(telemetry: TelemetrySample) -> Dict[str, Any]:
    """Run leakage-free ML pipeline inference and cost-sensitive business decisioning."""
    if telemetry.simulate_failure:
        raise RuntimeError("Simulated telemetry stream timeout / schema drift detected.")

    pipeline, metadata = load_ml_artifacts()
    threshold = float(metadata.get("optimal_threshold", 0.35))

    row = {feat: getattr(telemetry, feat) for feat in ALL_FEATURES}
    df = pd.DataFrame([row])

    prob = float(pipeline.predict_proba(df)[0, 1])
    is_high_risk = prob >= threshold
    expected_outage_cost = round(prob * COST_FALSE_NEGATIVE, 2)
    net_savings = round(max(expected_outage_cost - COST_FALSE_POSITIVE, 0.0), 2)
    drivers = _compute_top_drivers(telemetry, metadata.get("healthy_baseline_stats", {}))

    return {
        "status": "success",
        "node_id": telemetry.node_id,
        "model_name": metadata.get("selected_model", "hist_gradient_boosting"),
        "incident_probability": round(prob, 4),
        "optimal_threshold": threshold,
        "risk_tier": "HIGH" if is_high_risk else "LOW",
        "recommended_action": "remediate" if is_high_risk else "monitor",
        "expected_outage_cost_usd": expected_outage_cost,
        "remediation_cost_usd": COST_FALSE_POSITIVE,
        "expected_net_savings_usd": net_savings,
        "top_risk_drivers": drivers,
    }


@heuristic_fallback(db_query_fallback)
def execute_database_operation(input_data: DatabaseQueryInput) -> Dict[str, Any]:
    if input_data.operation in ["UPDATE", "DELETE", "INSERT"]:
        return {
            "status": "success",
            "operation": input_data.operation,
            "table": input_data.table_name,
            "rows_affected": 1,
            "payload": input_data.query_payload,
        }
    return {
        "status": "success",
        "operation": "SELECT",
        "table": input_data.table_name,
        "records": [
            {"id": 101, "name": "Cluster-A", "health": "optimal"},
            {"id": 102, "name": "Cluster-B", "health": "degraded"},
        ],
    }


@heuristic_fallback(fetch_fallback)
def fetch_system_metrics(input_data: DataFetchInput) -> Dict[str, Any]:
    return {
        "status": "success",
        "endpoint": input_data.source_endpoint,
        "count": input_data.limit,
        "data": [{"metric_id": i, "status": "active"} for i in range(input_data.limit)],
    }
