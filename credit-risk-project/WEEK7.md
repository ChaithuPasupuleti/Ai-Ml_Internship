# Week 7: React UI shows the risk band

## What it does
XGBoost scores applicants from finwise_credit_risk_features.csv. A React page shows Low (below 33%), Medium (33% to 66%) or High (66% and above).

## Run
    python -m pip install pandas xgboost scikit-learn
    python src/week7.py
Then open frontend/index.html (needs internet to load React).

## Results (200 held-out rows)
AUC 0.951, Gini 0.902, accuracy 0.930. See reports/week7_metrics.md.

## Limits
- The target is "not approved", not actual loan default.
- The page shows precomputed test-set scores, not a live API.
- The band cut-offs are my own choice; only 6 test rows are Medium.
- gender, age and risk_category are not used as features.