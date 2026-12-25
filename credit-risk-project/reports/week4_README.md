# Week 4: Gini >= 0.45 on test set

Data: finwise_loan_applications.csv (target: default_flag)
Split: stratified 80/20 train/test
Code: src/week4_model.py

| Model | Test AUC | Test Gini | Target met |
|---|---|---|---|
| Logistic Regression | 0.931 | 0.863 | Yes |
| XGBoost | 0.920 | 0.840 | Yes |
| XGBoost (tuned, 5-fold CV) | 0.920 | 0.839 | Yes | 

Best settings: learning_rate 0.01, max_depth 3, n_estimators 300

## Error analysis (tuned XGBoost, 200 test rows)
- Correct non-defaults: 145
- Correct defaults: 30
- False alarms: 7
- Missed defaulters: 18 of 48

## Limitations
- The model misses 18 of 48 defaulters at the 0.5 threshold.
- Logistic Regression scored higher than XGBoost.
- The test set is small (200 rows).
- Age is used as a feature. The bias audit is still pending.


