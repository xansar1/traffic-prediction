from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_prediction_rejects_invalid_hour():
    response = client.post("/predict", json={
        "hour": 25, "day_of_week": 1, "day_of_year": 20,
        "temperature": 28, "rainfall_mm": 0,
        "vehicle_count": 100, "road_capacity": 500
    })
    assert response.status_code == 422
