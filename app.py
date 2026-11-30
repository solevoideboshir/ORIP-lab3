# -*- coding: utf-8 -*-
import os
from contextlib import asynccontextmanager
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = "model.onnx"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    
    ml_models["onnx_session"] = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    print(">>> ONNX model loaded into memory (Singleton lifespan initialized).")
    yield
    ml_models.clear()
    print(">>> ONNX session cleared.")

app = FastAPI(
    title="California Housing ONNX Inference API",
    version="1.0.0",
    lifespan=lifespan
)

# 8 основных числовых признаков, которые ожидает модель
class HousingRequestData(BaseModel):
    longitude: float = Field(..., description="Longitude coordinate")
    latitude: float = Field(..., description="Latitude coordinate")
    housing_median_age: float = Field(..., gt=0, description="Housing median age")
    total_rooms: float = Field(..., gt=0, description="Total rooms")
    total_bedrooms: float = Field(..., gt=0, description="Total bedrooms")
    population: float = Field(..., gt=0, description="Population")
    households: float = Field(..., gt=0, description="Households")
    median_income: float = Field(..., gt=0, description="Median income")

class HousingResponseData(BaseModel):
    prediction: float = Field(..., description="Predicted median house value")
    model_version: str = Field("1.0.0", description="Model version")

@app.post("/v1/predict", response_model=HousingResponseData)
def predict(payload: HousingRequestData):
    session = ml_models.get("onnx_session")
    if not session:
        raise HTTPException(status_code=500, detail="Model session is not initialized")
    
    input_data = np.array([[
        payload.longitude,
        payload.latitude,
        payload.housing_median_age,
        payload.total_rooms,
        payload.total_bedrooms,
        payload.population,
        payload.households,
        payload.median_income
    ]], dtype=np.float32)
    
    input_name = session.get_inputs()[0].name
    
    try:
        raw_preds = session.run(None, {input_name: input_data})
        prediction_value = float(raw_preds[0][0][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
    
    ResponseData = HousingResponseData(prediction=prediction_value)
    return ResponseData