import mlflow
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Load data
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Two hyperparameter configurations
configs = [
    {"n_estimators": 2, "max_depth": 1},
    {"n_estimators": 200, "max_depth": 10},
]

mlflow.set_experiment("week6-experiments")

results = []

for cfg in configs:
    with mlflow.start_run():
        model = RandomForestClassifier(**cfg, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_params(cfg)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        results.append((cfg, acc, f1))
        print(f"{cfg} -> accuracy: {acc:.4f}, f1: {f1:.4f}")

# Report the best configuration
best = max(results, key=lambda r: r[1])
print("\nBest configuration:", best[0])
print(f"Accuracy: {best[1]:.4f}, F1: {best[2]:.4f}")