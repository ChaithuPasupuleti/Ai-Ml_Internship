"""Week 8: fraud baseline, XGBoost and SHAP values."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "finwise_fraud_transactions.csv")
print("Rows:", len(df), "| Missing values:", df.isna().sum().to_dict())
print("Fraud rate:", round(df["is_fraud"].mean(), 3))

df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
X = df.drop(columns=["txn_id", "timestamp", "borrower_id", "is_fraud", "fraud_type"])
X = pd.get_dummies(X, dtype=int)
y = df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
baseline.fit(X_train, y_train)
model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

report = "# Week 8 metrics (test set)\n\n| Model | AUC | Average precision |\n|---|---|---|\n"
for name, m in [("Logistic regression (baseline)", baseline), ("XGBoost", model)]:
    p = m.predict_proba(X_test)[:, 1]
    report += f"| {name} | {roc_auc_score(y_test, p):.3f} | {average_precision_score(y_test, p):.3f} |\n"
report += f"\nFraud rate: {y.mean():.3f}. Test rows: {len(y_test)}.\n"

# XGBoost's built-in TreeSHAP values (last column is the base value)
shap_values = model.get_booster().predict(xgb.DMatrix(X_test), pred_contribs=True)[:, :-1]
importance = pd.Series(abs(shap_values).mean(axis=0), index=X.columns).sort_values()
importance.tail(10).plot.barh(title="Mean |SHAP value| (top 10)")
plt.tight_layout()

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "api").mkdir(exist_ok=True)
plt.savefig(ROOT / "reports" / "week8_shap.png")
(ROOT / "reports" / "week8_metrics.md").write_text(report)
model.save_model(ROOT / "api" / "fraud_model.json")
(ROOT / "api" / "columns.json").write_text(json.dumps(list(X.columns)))
print(report)