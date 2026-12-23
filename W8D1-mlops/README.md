# W8D1: Dockerised ML API with CI

FastAPI service that predicts the Iris flower species (scikit-learn).

## Run locally
    docker build -t iris-api .
    docker run -p 8000:8000 iris-api

Open http://localhost:8000/docs

## CI pipeline
Lint (ruff), test (pytest), build image, push to GitHub Container Registry.

## Monitoring strategy (planned)

### What to track
- Service: request count, response time, error rate, CPU and memory
- Data: input feature ranges and missing or invalid values
- Model: predicted class distribution, accuracy once true labels arrive

### Alerts
- /health fails 3 times in a row
- Error rate above 5% for 5 minutes
- 95th percentile response time above 500 ms

### Retrain triggers
- Accuracy drops below 90% on newly labelled data
- Input data drifts clearly from the training data
- Enough new labelled data is collected (for example, 100 rows)

A new model is deployed only if it beats the current one on a test set.