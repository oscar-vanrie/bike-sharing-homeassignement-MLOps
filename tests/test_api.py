import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parent.parent / "app"

# main.py laadt model.joblib via een relatief pad, dus we werken vanuit de app-map
os.chdir(APP_DIR)
sys.path.insert(0, str(APP_DIR))

from main import app  # noqa: E402

client = TestClient(app)

VALID_INPUT = {
    "datetime": "2011-07-15 18:00:00",
    "season": 3,
    "holiday": 0,
    "workingday": 1,
    "weather": 1,
    "temp": 28.7,
    "atemp": 32.575,
    "humidity": 55,
    "windspeed": 12.998,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_number():
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    value = response.json()["predicted_count"]
    assert isinstance(value, float)
    assert value >= 0


def test_predict_rejects_missing_field():
    incomplete = {k: v for k, v in VALID_INPUT.items() if k != "temp"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422