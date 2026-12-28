"""Fraud scoring API with SHAP explanations."""
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
model = xgb.Booster()
model.load_model(HERE / "fraud_model.json")
columns = json.loads((HERE / "columns.json").read_text())
app = FastAPI(title="FinWise fraud API (draft)")


class Txn(BaseModel):
    amount_inr: float
    txn_type: str
    channel: str
    city: str
    device_fingerprint_match: int
    ip_location_match: int
    time_since_last_txn_hrs: float
    hour: int


@app.post("/predict")
async def predict(txn: Txn):
    data = txn.model_dump()
    row = dict.fromkeys(columns, 0)
    for key, value in data.items():
        if key in row:
            row[key] = value
        elif f"{key}_{value}" in row:
            row[f"{key}_{value}"] = 1
    matrix = xgb.DMatrix(pd.DataFrame([row], columns=columns))
    shap = model.predict(matrix, pred_contribs=True)[0][:-1]
    top = sorted(zip(columns, shap), key=lambda x: abs(x[1]), reverse=True)[:3]
    return {
        "fraud_probability": round(float(model.predict(matrix)[0]), 4),
        "top_reasons": {name: round(float(v), 4) for name, v in top},
    }