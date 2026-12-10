from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "model_ready" in response.json()


def test_prediction_rejects_invalid_hour():
    response = client.post("/predict", json={
        "forecast_hour": 25,
        "forecast_day_of_week": 1,
        "forecast_month": 4,
        "traffic_current": 100,
        "traffic_1h_ago": 90,
        "traffic_24h_ago": 80,
        "traffic_168h_ago": 70,
    })
    assert response.status_code == 422


def test_prediction_requires_all_lag_features():
    response = client.post("/predict", json={
        "forecast_hour": 9,
        "forecast_day_of_week": 1,
        "forecast_month": 4,
        "traffic_current": 100,
    })
    assert response.status_code == 422
