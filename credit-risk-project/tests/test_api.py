"""Integration tests: request -> API -> model -> response."""
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

VALID = {
    "amount_inr": 23005.3, "txn_type": "Part-payment", "channel": "Branch",
    "city": "Mumbai", "device_fingerprint_match": 1, "ip_location_match": 1,
    "time_since_last_txn_hrs": 631.9, "hour": 12,
}


def test_valid_request_returns_score_and_reasons():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert len(body["top_reasons"]) == 3


def test_missing_field_is_rejected():
    bad = {k: v for k, v in VALID.items() if k != "amount_inr"}
    assert client.post("/predict", json=bad).status_code == 422


def test_wrong_type_is_rejected():
    bad = {**VALID, "amount_inr": "abc"}
    assert client.post("/predict", json=bad).status_code == 422


def test_unknown_city_still_answers():
    response = client.post("/predict", json={**VALID, "city": "Unknown"})
    assert response.status_code == 200