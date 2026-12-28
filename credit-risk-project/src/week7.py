"""Week 7: XGBoost credit risk scores with Low / Medium / High bands."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "finwise_credit_risk_features.csv")

# risk_category is left out because it may give away the answer.
# gender and age are left out to reduce bias.
X = df.drop(columns=["applicant_id", "gender", "age", "risk_category", "approved"])
X = pd.get_dummies(X)
y = 1 - df["approved"]  # 1 = not approved (higher risk)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, prob)
acc = accuracy_score(y_test, prob >= 0.5)


def band(p):
    return "Low" if p < 0.33 else "Medium" if p < 0.66 else "High"


rows = []
for i, p in zip(X_test.index, prob):
    rows.append({
        "id": df.loc[i, "applicant_id"],
        "cibil": int(df.loc[i, "cibil_score"]),
        "income": int(df.loc[i, "monthly_income_inr"]),
        "loan": int(df.loc[i, "loan_amount_inr"]),
        "score": round(float(p) * 100, 1),
        "band": band(p),
    })

(ROOT / "frontend").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "frontend" / "scores.js").write_text("window.SCORES = " + json.dumps(rows) + ";")

counts = pd.Series([r["band"] for r in rows]).value_counts().to_dict()
report = f"""# Week 7 metrics (held-out test set)

| Metric | Value |
|---|---|
| Test rows | {len(y_test)} |
| AUC | {auc:.3f} |
| Gini | {2 * auc - 1:.3f} |
| Accuracy | {acc:.3f} |

Bands: {counts}
"""
(ROOT / "reports" / "week7_metrics.md").write_text(report)
print(report)