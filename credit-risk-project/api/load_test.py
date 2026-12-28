"""Send 50 requests at the same time and record the result."""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BODY = json.dumps({
    "amount_inr": 23005.3, "txn_type": "Part-payment", "channel": "Branch",
    "city": "Mumbai", "device_fingerprint_match": 1, "ip_location_match": 1,
    "time_since_last_txn_hrs": 631.9, "hour": 12,
}).encode()


def call(_):
    start = time.time()
    request = urllib.request.Request(
        "http://127.0.0.1:8000/predict", BODY, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            ok = response.status == 200
    except Exception:
        ok = False
    return ok, time.time() - start


with ThreadPoolExecutor(max_workers=50) as pool:
    results = list(pool.map(call, range(50)))

times = sorted(t for _, t in results)
report = (
    "# Week 8 load test: 50 concurrent requests (local laptop)\n\n"
    f"- Successful: {sum(ok for ok, _ in results)}/50\n"
    f"- Median time: {times[25]:.3f} s\n"
    f"- Slowest: {times[-1]:.3f} s\n"
)
(Path(__file__).resolve().parent.parent / "reports" / "week8_load.md").write_text(report)
print(report)