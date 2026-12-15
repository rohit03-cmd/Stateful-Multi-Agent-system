from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_and_model_info():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "online"

    info = client.get("/api/model-info")
    assert info.status_code == 200
    data = info.json()
    assert "optimal_threshold" in data
    assert "test_metrics" in data
    assert data["test_metrics"]["roc_auc"] > 0.7


def test_low_risk_standard_pipeline():
    res = client.post(
        "/api/run",
        json={
            "goal": "Score cluster telemetry and run routine health validation",
            "telemetry": {
                "node_id": "Cluster-A",
                "cpu_pct": 40.0,
                "memory_pct": 48.0,
                "p99_latency_ms": 95.0,
                "error_rate_pct": 0.2,
                "disk_io_wait_ms": 7.0,
                "active_connections": 320,
                "region_tier": "primary",
                "simulate_failure": False,
            },
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["is_interrupted"] is False
    assert body["state"]["verification"]["is_valid"] is True
    assert body["state"]["tool_results"][0]["risk_tier"] == "LOW"


def test_high_risk_hitl_approve_and_reject():
    high_telemetry = {
        "node_id": "Cluster-A",
        "cpu_pct": 94.0,
        "memory_pct": 91.0,
        "p99_latency_ms": 850.0,
        "error_rate_pct": 7.5,
        "disk_io_wait_ms": 48.0,
        "active_connections": 950,
        "region_tier": "edge",
        "simulate_failure": False,
    }

    # 1. Approve path
    res = client.post(
        "/api/run",
        json={"goal": "Check critical cluster risk", "telemetry": high_telemetry},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["is_interrupted"] is True
    assert body["interrupt_details"]["remediation_cost_usd"] == 500.0
    thread_id = body["thread_id"]

    resumed = client.post("/api/resume", json={"thread_id": thread_id, "approved": True})
    assert resumed.status_code == 200
    resumed_body = resumed.json()
    assert resumed_body["is_interrupted"] is False
    assert resumed_body["state"]["tool_results"][-1]["operation"] == "UPDATE"

    # 2. Reject path
    res2 = client.post(
        "/api/run",
        json={"goal": "Check critical cluster risk", "telemetry": high_telemetry},
    )
    thread_id_2 = res2.json()["thread_id"]
    rejected = client.post("/api/resume", json={"thread_id": thread_id_2, "approved": False})
    assert rejected.status_code == 200
    rejected_body = rejected.json()
    assert rejected_body["is_interrupted"] is False
    assert rejected_body["state"]["tool_results"][-1]["status"] == "rejected"


def test_heuristic_fallback_triggers_cyclical_replan():
    res = client.post(
        "/api/run",
        json={
            "goal": "Induce network failure on data fetch to trigger heuristic fallback route",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["is_interrupted"] is False
    assert body["state"]["iteration"] == 2
    assert body["state"]["tool_results"][0]["status"] == "fallback_applied"
    assert body["state"]["verification"]["is_valid"] is True
