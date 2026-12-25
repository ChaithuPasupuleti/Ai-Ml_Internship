# Week 5: SHAP waterfall chart - plan and draft

Data: finwise_fraud_transactions.csv (500 rows, 59 fraud, no duplicate rows)
Target: is_fraud
Metrics: ROC-AUC and PR-AUC
Split: stratified 80/20 (100 test rows, 12 fraud)
Code: src/week5_shap.py
Chart: reports/week5_waterfall.png

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline (Logistic Regression) | 0.544 | 0.167 |
| XGBoost | 0.347 | 0.094 |

Removed columns: txn_id, timestamp, borrower_id and fraud_type (fraud_type reveals the answer).

## Checks for the SHAP chart
- A chart can be generated for any single prediction.
- It shows which features raise or lower the score.
- No column that reveals the answer is used.

## Limitations
- The models are close to or worse than random guessing, so the SHAP reasons are not reliable.
- The draft saves one chart, for the highest-scoring test row.
- XGBoost did not beat the baseline.

## Next steps
- Add time-based and borrower history features.
- Generate a chart for any chosen transaction.