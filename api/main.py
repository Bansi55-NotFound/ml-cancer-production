import joblib
from pathlib import Path
from fastapi import FastAPI

from api.schemas import CancerInput
from inference.predict import predict_single


app = FastAPI(title="Breast Cancer Prediction API")

model = None


@app.on_event("startup")
def load_model():
    """
    Runs once when API starts.
    Loads ML model into memory so every request can reuse it.
    """
    global model
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "cancer_pipeline_v1.joblib"

    model = joblib.load(model_path)
    print("✅ Model loaded successfully")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: CancerInput):
    result = predict_single(model=model, payload=data.dict())
    return result
