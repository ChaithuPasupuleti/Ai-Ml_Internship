# Week 4: Gini >= 0.45 on test set

Data: finwise_loan_applications.csv (target: default_flag)
Split: stratified 80/20 train/test
Code: src/week4_model.py

| Model | Test AUC | Test Gini | Target met |
|---|---|---|---|
| Logistic Regression | 0.931 | 0.863 | Yes |
| XGBoost | 0.920 | 0.840 | Yes |
| XGBoost (tuned, 5-fold CV) | 0.920 | 0.839 | Yes |


