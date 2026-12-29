"""500 requests, 50 at a time: measure latency and throughput."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from load_test import call

TOTAL, CONCURRENT = 500, 50

start = time.time()
with ThreadPoolExecutor(max_workers=CONCURRENT) as pool:
    results = list(pool.map(call, range(TOTAL)))
elapsed = time.time() - start

times = sorted(t for _, t in results)
success = sum(ok for ok, _ in results)

report = (
    f"# Week 9 load test: {TOTAL} requests, {CONCURRENT} concurrent (local laptop)\n\n"
    "| Metric | Value |\n|---|---|\n"
    f"| Successful | {success}/{TOTAL} |\n"
    f"| Throughput | {TOTAL / elapsed:.1f} requests/s |\n"
    f"| Median latency (p50) | {times[int(TOTAL * 0.50)]:.3f} s |\n"
    f"| p95 latency | {times[int(TOTAL * 0.95)]:.3f} s |\n"
    f"| p99 latency | {times[int(TOTAL * 0.99)]:.3f} s |\n"
    f"| Slowest | {times[-1]:.3f} s |\n"
)
(Path(__file__).resolve().parent.parent / "reports" / "week9_load.md").write_text(report)
print(report)