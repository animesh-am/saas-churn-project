import joblib
import pandas as pd
from fastapi import FastAPI

from src.schema import ChurnRequest, ChurnResponse

MODEL_PATH = "models/churn_model.pkl"

app = FastAPI(title="SaaS Churn Prediction API")

model = joblib.load(MODEL_PATH)

@app.post("/predict", response_model=ChurnResponse)
def predict_churn(req: ChurnRequest):
    data = pd.DataFrame([req.dict()])

    # ---- FEATURE COMPLETION (CRITICAL FIX) ----
    derived_features = [
        "used_analytics_view",
        "used_api_call",
        "used_share",
        "used_create_project",
        "used_upload",
        "used_download",
    ]

    # infer minimal feature adoption from activity
    data["used_upload"] = int(data["events_last_30d"].iloc[0] > 0)
    data["used_download"] = int(data["events_last_30d"].iloc[0] > 5)
    data["used_create_project"] = int(data["total_events"].iloc[0] > 50)
    data["used_share"] = int(data["total_events"].iloc[0] > 80)
    data["used_analytics_view"] = int(data["events_last_90d"].iloc[0] > 40)
    data["used_api_call"] = int(data["events_last_90d"].iloc[0] > 60)

    
    proba = model.predict_proba(data)[0, 1]
    return ChurnResponse(churn_probability=float(proba))

