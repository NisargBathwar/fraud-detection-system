
import joblib
import pandas as pd

from fastapi import FastAPI

app = FastAPI(title="Fraud Detection API")

model = joblib.load("logistic_model.pkl")
feature = joblib.load("feature_columns.pkl")
scaler = joblib.load("scaler.pkl")

print(type(model))
print(type(scaler))
print(hasattr(model, "predict"))
print(hasattr(scaler, "transform"))


@app.get("/health")
def health():
    return {"status": "API is working"}


@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=feature, fill_value=0)
    df = scaler.transform(df)

    prediction = model.predict(df)[0]

    return {
        "prediction": int(prediction),
        "result": "Fraud" if prediction == 1 else "Legitimate"
    }

@app.post("/predict-batch")
def predict_batch(data : list[dict]):
    df = pd.DataFrame(data)
    df = pd.get_dummies(df)
    df = df.reindex(columns=feature , fill_value=0)
    df = scaler.transform(df)

    predictions = model.predict(df)

    res = []

    for pred in predictions:
        res.append({
            "predictions" : int(pred),
            "result" : "Fraud" if pred == 1 else "Legitimate"
            }
        )

    return {"result" : res}