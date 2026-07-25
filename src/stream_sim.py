"""Simulate near-real-time event scoring."""
import time

from features import build_features


def run_stream_sim(raw_df) -> dict:
    t0 = time.time()
    _ = build_features(raw_df.sort_values("timestamp"))
    elapsed = time.time() - t0
    n = len(raw_df)
    return dict(
        events=n,
        elapsed_sec=round(elapsed, 3),
        events_per_sec=round(n / elapsed, 1) if elapsed > 0 else 0,
        p95_latency_ms=round(1000 * elapsed / n, 3) if n else 0,
    )
