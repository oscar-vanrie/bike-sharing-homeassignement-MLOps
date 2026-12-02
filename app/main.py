import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from features import FEATURES, add_datetime_features

app = FastAPI(title="Bike Sharing Demand API")
model = joblib.load("model.joblib")


class BikeRequest(BaseModel):
    datetime: str  # bijvoorbeeld "2011-01-20 08:00:00"
    season: int
    holiday: int
    workingday: int
    weather: int
    temp: float
    atemp: float
    humidity: float
    windspeed: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: BikeRequest):
    df = pd.DataFrame([req.model_dump()])
    df = add_datetime_features(df)
    prediction = model.predict(df[FEATURES])[0]
    return {"predicted_count": round(float(prediction), 1)}