from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import os
import mlflow

app = FastAPI()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "solar_ridge")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

_model = None

def get_model():
    global _model
    if _model is None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        _model = mlflow.pyfunc.load_model(MODEL_URI)
    return _model

class PredictRequest(BaseModel):
    PLANT_ID: float
    DC_POWER: float
    DAILY_YIELD: float
    TOTAL_YIELD: float
    SOURCE_KEY: str

@app.get("/health")
def health():
    return {"status": "ok", "tracking_uri": MLFLOW_TRACKING_URI, "model_uri": MODEL_URI}

@app.post("/predict")
def predict(req: PredictRequest):
    model = get_model()
    df = pd.DataFrame([req.model_dump()])
    preds = model.predict(df)
    return {"prediction": float(preds[0])}
