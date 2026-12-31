"""Integration tests for ML artifact loading, privacy redaction, and FastAPI endpoints."""

from __future__ import annotations

from backend.ml_engine.predict import predictor
from backend.services.redaction import hash_message, prepare_storage_payload, redact_message


def test_privacy_redaction_and_hashing():
    raw = "Call +1-555-019-2834 or email alice@example.com. OTP code 482910. Link https://evil.xyz/secret?token=abc123"
    redacted = redact_message(raw)
    assert "555-019-2834" not in redacted
    assert "alice@example.com" not in redacted
    assert "482910" not in redacted
    assert "token=abc123" not in redacted
    assert "[REDACTED]" in redacted
    assert "[EMAIL]" in redacted
    assert "[CODE]" in redacted

    payload = prepare_storage_payload(raw, store_raw=False)
    assert payload["raw_message"] is None
    assert payload["storage_mode"] == "redacted_hash_only"
    assert len(payload["message_hash"]) == 64
    assert payload["message_hash"] == hash_message(raw)


def test_model_artifact_loaded_and_metadata_valid(client):
    resp = client.get("/api/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["loaded"] is True
    assert predictor.loaded is True
    assert "metadata" in body
    assert "selected_test_metrics" in body["metadata"]
    metrics = body["metadata"]["selected_test_metrics"]
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix"):
        assert key in metrics


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["database_connected"] is True
    assert data["privacy_store_raw"] is False


def test_analyze_directional_scenarios_and_contract(client):
    scenarios = [
        (
            "Hey, are we still meeting for lunch around 12:30 today?",
            "Legitimate",
            "Low",
        ),
        (
            "Your GitHub two-factor authentication code is 849201. Do not share this code with anyone.",
            "Legitimate",
            "Low",
        ),
        (
            "USPS: Your package could not be delivered. Update address within 12 hours at http://usps-redelivery-help.xyz/track",
            "Scam",
            "High",
        ),
        (
            "Security Alert: Share the 6-digit OTP sent to your phone with our agent immediately to block the attack.",
            "Scam",
            "High",
        ),
        (
            "B @ n k Alert: Your card is frozen. V-e-r-i-f-y account urgently at http://192.168.45.12:8080/unlock",
            "Scam",
            "High",
        ),
    ]

    for msg, expected_pred, expected_risk in scenarios:
        resp = client.post("/api/analyze", json={"message": msg})
        assert resp.status_code == 200
        d = resp.json()
        assert 0.0 <= d["ml_confidence"] <= 1.0
        assert 0.0 <= d["risk_score"] <= 100.0
        assert d["prediction"] == expected_pred, f"Unexpected prediction for: {msg} -> {d}"
        assert d["risk_level"] == expected_risk, f"Unexpected risk_level for: {msg} -> {d}"
        assert "sub_scores" in d
        assert "ml_attribution" in d
        assert "explanations" in d
        assert "ml_summary" in d["explanations"]
        assert "heuristic_summary" in d["explanations"]
        assert "safety_actions" in d and len(d["safety_actions"]) >= 1
        assert "disclaimer" in d and "probabilistic" in d["disclaimer"].lower()


def test_analyze_ambiguous_message_bounds(client):
    resp = client.post("/api/analyze", json={"message": "Reminder: Your bill is due tomorrow, check your app."})
    assert resp.status_code == 200
    d = resp.json()
    assert 0.0 <= d["ml_confidence"] <= 1.0
    assert d["risk_level"] in ("Low", "Medium", "High")


def test_analyze_validation_errors(client):
    # Empty / whitespace
    assert client.post("/api/analyze", json={"message": ""}).status_code == 422
    assert client.post("/api/analyze", json={"message": "   "}).status_code == 422
    # Missing field
    assert client.post("/api/analyze", json={}).status_code == 422
    # Exceeds max length (2000)
    assert client.post("/api/analyze", json={"message": "a" * 2005}).status_code == 422


def test_history_crud_filters_and_privacy(client):
    # Seed 2 records
    r1 = client.post(
        "/api/analyze",
        json={"message": "URGENT: Verify bank KYC at http://sbi-kyc-check.xyz/login?uid=99999"},
    ).json()
    r2 = client.post(
        "/api/analyze",
        json={"message": "See you at the coffee shop at 4pm!"},
    ).json()

    # Check raw query token was redacted in persisted preview
    assert "uid=99999" not in r1["message_preview"]
    assert "[REDACTED]" in r1["message_preview"]

    # List all
    h_all = client.get("/api/history?page=1&page_size=10").json()
    assert h_all["total"] == 2
    assert len(h_all["items"]) == 2

    # Filter by verdict
    h_scam = client.get("/api/history?verdict=scam").json()
    assert h_scam["total"] == 1
    assert h_scam["items"][0]["id"] == r1["id"]

    # Filter by risk level
    h_low = client.get("/api/history?risk_level=Low").json()
    assert h_low["total"] == 1
    assert h_low["items"][0]["id"] == r2["id"]

    # Search
    h_search = client.get("/api/history?search=coffee").json()
    assert h_search["total"] == 1

    # Detail
    detail = client.get(f"/api/history/{r1['id']}").json()
    assert detail["raw_message"] is None
    assert detail["storage_mode"] == "redacted_hash_only"

    # Dashboard stats
    stats = client.get("/api/dashboard/stats").json()
    assert stats["total_analyzed"] == 2
    assert stats["scams_detected"] == 1
    assert stats["legitimate_count"] == 1
    assert stats["detection_rate_pct"] == 50.0

    # Delete
    del_resp = client.delete(f"/api/history/{r1['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # 404 after delete
    assert client.get(f"/api/history/{r1['id']}").status_code == 404
    assert client.delete(f"/api/history/{r1['id']}").status_code == 404
    assert client.get("/api/history/999999").status_code == 404
