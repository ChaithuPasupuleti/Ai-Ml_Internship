# W6D6: Core model + experimentation

Random Forest on the breast cancer dataset, logged with MLflow.

| Run | n_estimators | max_depth | Accuracy | F1 |
|-----|--------------|-----------|----------|--------|
| 1   | 2            | 1         | 0.9123   | 0.9296 |
| 2   | 200          | 10        | 0.9649   | 0.9722 |

Best configuration: n_estimators=200, max_depth=10.