import pytest
from fastapi import HTTPException
from app import predict, HousingRequestData

def test_predict_success():
    payload = HousingRequestData(
        longitude=-118.24,
        latitude=34.05,
        housing_median_age=21.0,
        total_rooms=1500.0,
        total_bedrooms=300.0,
        population=1200.0,
        households=400.0,
        median_income=3.84
    )
    response = predict(payload)
    assert "prediction" in response.dict() or hasattr(response, "prediction")

def test_predict_validation_error():
    # Проверяем, что Pydantic выбрасывает ошибку валидации при некорректных данных (например, отрицательный возраст)
    with pytest.raises(Exception):
        HousingRequestData(
            longitude=-118.24,
            latitude=34.05,
            housing_median_age=-5.0,  # Недопустимое значение (gt=0)
            total_rooms=1500.0,
            total_bedrooms=300.0,
            population=1200.0,
            households=400.0,
            median_income=3.84
        )
