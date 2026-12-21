"""Week 5: baseline + SHAP waterfall on SYNTHETIC loan data (client data links return 404)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

for d in ("data", "reports"):
    Path(d).mkdir(exist_ok=True)

# 1. Make sample data
rng = np.random.default_rng(42)
n = 5000
df = pd.DataFrame({
    "income": rng.lognormal(10.5, 0.5, n).round(),
    "employment_years": rng.integers(0, 30, n),
    "credit_history_years": rng.integers(0, 25, n),
    "loan_amount": rng.lognormal(12, 0.6, n).round(),
    "age": rng.integers(21, 65, n),
    "gender": rng.choice(["F", "M"], n),
})
ratio = df.loan_amount / df.income
score = -1.2 + 0.35 * (ratio - 5) - 0.06 * df.employment_years - 0.07 * df.credit_history_years
df["default"] = rng.binomial(1, 1 / (1 + np.exp(-score)))
df.to_csv("data/synthetic_loans.csv", index=False)

# 2. Explore
print("Shape:", df.shape, "| Missing:", int(df.isna().sum().sum()), "| Default rate:", round(df.default.mean(), 3))

# 3. Split (age and gender are kept out of the model, for the bias audit later)
X = df[["income", "employment_years", "credit_history_years", "loan_amount"]]
X_train, X_test, y_train, y_test = train_test_split(X, df.default, test_size=0.2, stratify=df.default, random_state=42)

# 4. Baseline and XGBoost
models = {
    "Logistic Regression (baseline)": make_pipeline(StandardScaler(), LogisticRegression()),
    "XGBoost (draft)": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, random_state=42),
}
rows = []
for name, m in models.items():
    m.fit(X_train, y_train)
    auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    rows.append({"model": name, "AUC": round(auc, 3), "Gini": round(2 * auc - 1, 3)})
metrics = pd.DataFrame(rows)
metrics.to_csv("reports/metrics.csv", index=False)
print(metrics.to_string(index=False))

# 5. SHAP waterfall for one applicant (change i for another)
i = 0
values = shap.TreeExplainer(models["XGBoost (draft)"])(X_test)
shap.plots.waterfall(values[i], show=False)
plt.savefig("reports/shap_waterfall.png", bbox_inches="tight", dpi=150)
print("Saved reports/shap_waterfall.png")
