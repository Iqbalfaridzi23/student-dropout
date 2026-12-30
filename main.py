import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Student Dropout API")

bundle = joblib.load("model.joblib")   # dimuat sekali saat server start
model = bundle["model"]
feature_names = bundle["features"]


class Student(BaseModel):
    features: dict[str, float]         # nama fitur -> angka
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/about")
def about():
    return {"status": "ok"}

@app.post("/predict")
def predict(student: Student):
    missing = [name for name in feature_names if name not in student.features]
    if missing:
        raise HTTPException(status_code=422, detail={"missing": missing})

    row = pd.DataFrame([student.features])[feature_names]   # urutan sesuai training
    probabilities = model.predict_proba(row)[0]

    return {
        "prediction": str(model.predict(row)[0]),
        "probabilities": {
            str(label): round(float(p), 3)
            for label, p in zip(model.classes_, probabilities)
        },
    }