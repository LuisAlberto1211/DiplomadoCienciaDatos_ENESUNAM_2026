from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI(title="Bank Segmentation API")

# Cargar modelo y scaler
model = joblib.load("../model/model.pkl")
scaler = joblib.load("../model/scaler.pkl")

@app.get("/")
def home():
    return {"message": "API funcionando"}

@app.post("/predict")
def predict(data: dict):
    try:
        values = np.array([[
            data["age"],
            data["balance"],
            data["campaign"],
            data["previous"]
        ]])

        scaled = scaler.transform(values)
        cluster = model.predict(scaled)

        return {"cluster": int(cluster[0])}

    except Exception as e:
        return {"error": str(e)}