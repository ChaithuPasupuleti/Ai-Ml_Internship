import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

df = pd.read_csv("../data/finwise_loan_applications.csv")
y = df["default_flag"]
X = df.drop(columns=["application_id", "default_flag"])
X = pd.get_dummies(X, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.8, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(name, "- Test AUC:", round(auc, 3), "Gini:", round(2 * auc - 1, 3))  

    from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix

grid = GridSearchCV(
    XGBClassifier(subsample=0.8, colsample_bytree=0.8, random_state=42),
    {"max_depth": [2, 3, 4], "learning_rate": [0.01, 0.03, 0.1], "n_estimators": [100, 200, 300]},
    scoring="roc_auc", cv=5)
grid.fit(X_train, y_train)

auc = roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1])
print("Best settings:", grid.best_params_)
print("Tuned XGBoost - Test AUC:", round(auc, 3), "Gini:", round(2 * auc - 1, 3))
print("Errors [[TN FP] [FN TP]]:")
print(confusion_matrix(y_test, grid.predict(X_test)))