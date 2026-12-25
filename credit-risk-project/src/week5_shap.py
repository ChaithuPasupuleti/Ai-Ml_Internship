import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

df = pd.read_csv("../data/finwise_fraud_transactions.csv")
print("Rows:", len(df), "Fraud:", df["is_fraud"].sum(), "Duplicates:", df.duplicated().sum())

y = df["is_fraud"]
# fraud_type is removed because it reveals the answer
X = df.drop(columns=["txn_id", "timestamp", "borrower_id", "fraud_type", "is_fraud"])
X = pd.get_dummies(X, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)

for name, m in [("Baseline (Logistic Regression)", baseline), ("XGBoost", model)]:
    m.fit(X_train, y_train)
    p = m.predict_proba(X_test)[:, 1]
    print(name, "- AUC:", round(roc_auc_score(y_test, p), 3),
          "PR-AUC:", round(average_precision_score(y_test, p), 3))

# SHAP waterfall for the riskiest test transaction
i = model.predict_proba(X_test)[:, 1].argmax()
values = shap.TreeExplainer(model)(X_test)
shap.plots.waterfall(values[i], show=False)
plt.savefig("../reports/week5_waterfall.png", dpi=150, bbox_inches="tight")
print("Waterfall chart saved in reports folder")
