import pytest
from fastapi.testclient import TestClient
from app import app  # Убедитесь, что здесь имя вашего файла приложения (app или main)

client = TestClient(app)

def test_predict_success():
    # Валидные данные для Калифорнийского датасета
    payload = {
        "MedInc": 3.84,
        "HouseAge": 21.0,
        "AveRooms": 5.5,
        "AveBedrms": 1.0,
        "Population": 1200.0,
        "AveOccup": 2.5,
        "Latitude": 34.05,
        "Longitude": -118.24
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data

def test_predict_validation_error():
    # Невалидные данные (отрицательный доход — проверка Pydantic)
    payload = {
        "MedInc": -1.0, 
        "HouseAge": 21.0,
        "AveRooms": 5.5,
        "AveBedrms": 1.0,
        "Population": 1200.0,
        "AveOccup": 2.5,
        "Latitude": 34.05,
        "Longitude": -118.24
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422