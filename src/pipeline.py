"""
pipeline.py
End-to-end orchestrator:
  generate_data -> features -> detect -> classify -> explain -> eval -> outputs

Run:
    python3 src/pipeline.py
"""
import json
import os
import sys
import time

# Ensure src/ is on path when run as script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from config import DATA_DIR, OUT_DIR
from generate_data import build_dataset
from features import build_features
from detect import run_detection
from classify import train_classifier, classify_alerts
from explain import build_explanations
from eval import save_metrics
from stream_sim import run_stream_sim

os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t0 = time.time()

    print("[1/7] Generating synthetic access-log data ...")
    # Benchmark run: exclude demo-only coverage injections so metrics reflect
    # the documented random attack process rather than hand-shaped test rows.
    raw_df = build_dataset(include_coverage=False)
    raw_df.to_csv(os.path.join(DATA_DIR, "access_logs.csv"), index=False)

    print("[2/7] Building behavioural features (no-leakage, trailing-window baselines) ...")
    feat_df = build_features(raw_df)

    print("[3/7] Running detection (IF + OneClassSVM + GRU + rules) ...")
    scored_df, _models = run_detection(feat_df)

    print("[4/7] Classifying alert types (RandomForest, class-balanced) ...")
    clf, class_report = train_classifier(scored_df)
    classified_df = classify_alerts(scored_df, clf)

    print("[5/7] Building explanations for each alert ...")
    final_df = build_explanations(classified_df, clf)

    print("[6/7] Streaming simulation ...")
    stream_stats = run_stream_sim(raw_df)

    print("[7/7] Saving outputs ...")
    final_df.to_csv(os.path.join(OUT_DIR, "scored_sessions.csv"), index=False)

    alerts = final_df[final_df["is_alert"]].sort_values("risk_score", ascending=False).copy()
    alerts["timestamp"] = alerts["timestamp"].astype(str)
    alert_cols = [
        "session_id", "entity_id", "entity_type", "timestamp", "risk_score",
        "isolation_forest_score", "baseline_score", "sequence_score", "rule_score",
        "predicted_type", "predicted_type_confidence", "contributing_factors",
        "rule_evidence", "model_evidence",
        "explanation", "narrative_explanation", "recommended_action", "is_cold_start", "baseline_confidence",
        "label", "anomaly_type", "split",
    ]
    alert_records = alerts[alert_cols].to_dict(orient="records")
    with open(os.path.join(OUT_DIR, "alerts.json"), "w") as f:
        json.dump(alert_records, f, indent=2, default=str)

    histories = {}
    for eid, g in final_df.groupby("entity_id"):
        g = g.sort_values("timestamp").tail(25)
        histories[eid] = g[[
            "timestamp", "risk_score", "resource_is_new", "geo_velocity_kmph",
            "label", "is_alert", "anomaly_type",
        ]].assign(timestamp=g["timestamp"].astype(str)).to_dict(orient="records")
    with open(os.path.join(OUT_DIR, "entity_histories.json"), "w") as f:
        json.dump(histories, f, indent=2)

    metrics = save_metrics(final_df, dict(
        classification_report=class_report,
        stream_sim=stream_stats,
        runtime_seconds=round(time.time() - t0, 2),
    ))

    print("[8/8] Filling markdown report ...")
    try:
        report_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report")
        if report_dir not in sys.path:
            sys.path.insert(0, report_dir)
        import fill_report
        fill_report.main()
    except Exception as e:
        print(f"Warning: failed to fill report: {e}")

    print("\n==== TEST-SET METRICS ====")
    for k, v in metrics.items():
        if k not in ("classification_report", "confusion_matrix", "anomaly_type_breakdown"):
            print(f"  {k}: {v}")
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
