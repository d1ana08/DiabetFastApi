from fastapi import APIRouter
from pydantic import BaseModel
import joblib

model = joblib.load('model_dia.pkl')
scaler = joblib.load('scaler.pkl')

predict_router = APIRouter(prefix='/predict', tags=['Predict Price'])


class DiabetPredictSchema(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@predict_router.post("/")
async def predict_price(diabet: DiabetPredictSchema):
    new = diabet.dict()

    features = [
        new['Pregnancies'],
        new['Glucose'],
        new['BloodPressure'],
        new['SkinThickness'],
        new['Insulin'],
        new['BMI'],
        new['DiabetesPedigreeFunction'],
        new['Age'],
    ]

    scaled_data = scaler.transform([features])
    proba = float(model.predict_proba(scaled_data)[0][1])
    has_diabetes = proba >= 0.5


    return {
        "diabetes": has_diabetes,
        "probability": round(proba, 2)
    }