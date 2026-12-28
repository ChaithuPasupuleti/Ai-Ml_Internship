# Week 8: API handles 50 concurrent requests (plan and draft)

## Data and target
finwise_fraud_transactions.csv, 500 rows. Target: is_fraud (11.8% fraud). fraud_type is excluded because it reveals the answer.

## Run
    python -m pip install pandas xgboost scikit-learn matplotlib fastapi uvicorn
    python src/week8.py
    python -m uvicorn api.app:app
In a second terminal:

    python api/load_test.py

## Results
- Metrics: reports/week8_metrics.md (baseline AUC 0.545, XGBoost 0.300)
- SHAP: reports/week8_shap.png
- Load test: 50/50 successful (reports/week8_load.md), run locally

## Limitations
Neither model is useful yet: AUC 0.5 is random guessing. The API is a draft for testing speed, not for real decisions.

## Next steps
Check for more data, add features from each borrower's history, and use cross-validation.