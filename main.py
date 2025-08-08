from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import predict_heart_disease, predict_diabetes
app = FastAPI(title="Disease Prediction API")
class FeaturesRequest(BaseModel):
    features: list[float]
@app.post("/heart_predict")
def heart_predict(request: FeaturesRequest):
    try:
        risk = predict_heart_disease(request.features)
        return {"risk_score": risk}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/diabetes_predict")
def diabetes_predict(request: FeaturesRequest):
    try:
        risk = predict_diabetes(request.features)
        return {"risk_score": risk}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))