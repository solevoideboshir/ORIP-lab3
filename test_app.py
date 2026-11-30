import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_predict_success():
    payload = {
        "longitude": -118.24,
        "latitude": 34.05,
        "housing_median_age": 21.0,
        "total_rooms": 1500.0,
        "total_bedrooms": 300.0,
        "population": 1200.0,
        "households": 400.0,
        "median_income": 3.84
    }
    with client:
        response = client.post("/v1/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data

def test_predict_validation_error():
    # housing_median_age <= 0 вызовет ошибку валидации 422
    payload = {
        "longitude": -118.24,
        "latitude": 34.05,
        "housing_median_age": -5.0,
        "total_rooms": 1500.0,
        "total_bedrooms": 300.0,
        "population": 1200.0,
        "households": 400.0,
        "median_income": 3.84
    }
    with client:
        response = client.post("/v1/predict", json=payload)
        assert response.status_code == 422