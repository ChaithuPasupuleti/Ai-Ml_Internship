# Credit Risk Scoring System

## Client need
A credit risk scoring system with explainability. Train an XGBoost model on loan application data, add SHAP explanations for each application, serve it through a REST API, and show results in a React front-end.

## 3 most important deliverables
1. **XGBoost model:** Gini coefficient of at least 0.45 on the test set.
2. **SHAP explanations:** a waterfall chart rendered for each prediction, showing the top 3 risk factors.
3. **REST API + React UI:** shows the score band (low/medium/high), handles 50 concurrent requests, and includes a bias audit across gender and age.

## Acceptance criteria
- Gini coefficient >= 0.45 on test set
- SHAP waterfall chart rendered per prediction
- React UI displays score band (low/medium/high)
- API handles 50 concurrent requests 
- Bias audit across gender and age reported 


## Work plan
The milestone weeks (1, 3, 6 and 9) are marked with a star on the project page. I will check each milestone's description for the exact submission requirements.

| Week | Focus |
|------|-------|
| 1 (milestone) | Set up the workspace, read the brief, explore the loan data, plan the work |
| 2 | Clean the data and engineer features |
| 3 (milestone) | Train the baseline XGBoost model and measure the Gini coefficient |
| 4 | Tune the model to reach a Gini of at least 0.45 |
| 5 | Add SHAP explanations and waterfall charts |
| 6 (milestone) | Build the REST API that returns the score and top 3 risk factors |
| 7 | Build the React front-end with the score band (low/medium/high) |
| 8 | Test with 50 concurrent requests and run the bias audit on gender and age |
| 9 (milestone) | Final report, cleanup and submission |

## ML task type
Binary classification (predict whether a loan applicant is a default risk), evaluated with the Gini coefficient. 

## 3 potential modelling approaches
1. **Logistic regression (baseline):** simple, fast and easy to explain. It gives a baseline Gini score and is the traditional credit scorecard method.
2. **XGBoost (main model):** handles non-linear patterns and mixed feature types well, and usually reaches a higher Gini. It works with SHAP for explanations, as the client asked.
3. **Random forest or LightGBM (comparison):** another tree-based model to compare against XGBoost on Gini and training time.

## Competitive analysis 
- Logistic regression is the most common credit risk model because it is simple and easy to explain.
- Tree-based models like XGBoost are often more accurate than logistic regression, but they are harder to explain.
- Pairing a boosted model with SHAP can improve accuracy over logistic regression     while  still explaining each prediction.
 Sources:
- Shapley values for interpretable credit scorecards (PMC11318906)
- Explainable AI for credit scoring in banking, Journal of Risk
- Enhancing ML Interpretability for Credit Scoring (arXiv 2509.11389)


## Environment
Python 3.14.6 with pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, fastapi, uvicorn, mlflow and jupyter. The brief recommends Python 3.11; I will switch if a package fails.  

## Week 5: Baseline model and SHAP draft

Note: the client data links return 404, so this uses synthetic data.

- Target: default (1 = defaulted, 0 = repaid)
- Metric: Gini = 2 * AUC - 1
- Data: 5000 rows, no missing values, default rate 14.5%

| Model | AUC | Gini |
|---|---|---|
| Logistic Regression (baseline) | 0.866 | 0.732 |
| XGBoost (draft) | 0.877 | 0.753 |

Run: python src/week5.py
Chart: reports/shap_waterfall.png