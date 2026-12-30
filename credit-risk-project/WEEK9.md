# Week 9: Integration and testing

## Serving layer
FastAPI /predict endpoint (api/app.py).

## Run
    python -m pytest tests -v
    python -m uvicorn api.app:app --no-access-log
In a second terminal:

    python api/load_test_week9.py

## Results
- Integration tests: 4 passed (valid request, missing field, wrong type, unknown city)
- Load test: 500/500 successful, 50 concurrent
- Throughput: 38.1 requests/s
- Latency: p50 1.237 s, p95 1.973 s, p99 2.070 s

## Limitations
- The API and load test ran on the same laptop, so this is not real server performance.
- An unknown city is accepted silently instead of being flagged.
- The fraud model is not accurate enough for real decisions (see Week 8).