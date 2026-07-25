"""Benchmark the incremental scorer, including queue-lag statistics."""
import json
import os
import statistics
import time
import sys

import pandas as pd

from config import DATA_DIR
from online_scorer import OnlineScorer, SQLiteStateStore


def run(limit=500):
    frame = pd.read_csv(os.path.join(DATA_DIR, "access_logs.csv"))
    if limit:
        frame = frame.head(limit)
    events = frame.to_dict(orient="records")
    state_path = os.path.join(DATA_DIR, "benchmark_state.sqlite")
    if os.path.exists(state_path):
        os.remove(state_path)
    scorer = OnlineScorer(SQLiteStateStore(state_path))
    latencies, lags = [], []
    t0 = time.perf_counter()
    arrival_interval = 0.001  # synthetic 1 kHz producer for queue-lag testing
    for i, event in enumerate(events):
        start = time.perf_counter()
        scorer.score(event)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)
        expected_arrival = t0 + i * arrival_interval
        lags.append(max(0.0, start - expected_arrival) * 1000)
    wall = time.perf_counter() - t0
    result = {
        "events": len(events), "events_per_sec": round(len(events) / wall, 2) if wall else 0,
        "p50_latency_ms": round(statistics.median(latencies), 3) if latencies else 0,
        "p95_latency_ms": round(sorted(latencies)[max(0, int(len(latencies) * .95) - 1)], 3) if latencies else 0,
        "max_queue_lag_ms": round(max(lags), 3) if lags else 0,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
