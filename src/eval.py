"""Rigorous evaluation on temporal TEST split only."""
import json
import os

import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score,
)

from config import OUT_DIR


def compute_metrics(final_df: pd.DataFrame) -> dict:
    test = final_df[final_df["split"] == "test"].copy()
    alerts = test[test["is_alert"]]
    normals = test[test["label"] == "normal"]
    true_anoms = test[test["label"] == "anomaly"]

    tp = int(alerts["label"].eq("anomaly").sum())
    fp = int(alerts["label"].eq("normal").sum())
    fn = int((~true_anoms["is_alert"]).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    fpr = fp / len(normals) if len(normals) else 0

    y_true = test["label"].eq("anomaly").astype(int)
    y_alert = test["is_alert"].astype(int)
    pr_auc = float(average_precision_score(y_true, test["risk_score"])) if y_true.nunique() > 1 else None
    roc_auc = float(roc_auc_score(y_true, test["risk_score"])) if y_true.nunique() > 1 else None
    balanced_acc = float(balanced_accuracy_score(y_true, y_alert)) if y_true.nunique() > 1 else None

    per_type = {}
    for atype, g in true_anoms.groupby("anomaly_type"):
        caught = g["is_alert"].sum()
        per_type[atype] = round(float(caught / len(g)), 4)

    insider = test[test["anomaly_type"] == "insider_drift"]
    insider_fp = float(insider["is_alert"].mean()) if len(insider) else 0

    cold_alerts = alerts[alerts["is_cold_start"] == 1]
    cold_precision = float(cold_alerts["label"].eq("anomaly").mean()) if len(cold_alerts) else None

    type_subset = alerts[alerts["label"] == "anomaly"]
    type_acc = float((type_subset["predicted_type"] == type_subset["anomaly_type"]).mean()) \
        if len(type_subset) else None

    # Classification is only attempted for alerts, so report its coverage
    # separately from its accuracy.  This prevents a perfect score on a small
    # handful of caught attacks being mistaken for end-to-end type coverage.
    type_coverage = float(len(type_subset) / len(true_anoms)) if len(true_anoms) else None
    type_support = {
        atype: int(len(g)) for atype, g in true_anoms.groupby("anomaly_type")
    }

    # Incident-level recall is more meaningful for burst attacks than raw
    # event recall: fifteen failed attempts from one account are one incident.
    def incident_ids(frame):
        if len(frame) == 0:
            return set()
        x = frame.sort_values(["entity_id", "anomaly_type", "timestamp"]).copy()
        x["timestamp"] = pd.to_datetime(x["timestamp"])
        gap = x.groupby(["entity_id", "anomaly_type"])["timestamp"].diff().dt.total_seconds().fillna(999999)
        x["incident_no"] = (gap > 15 * 60).groupby([x["entity_id"], x["anomaly_type"]]).cumsum()
        return set(zip(x["entity_id"], x["anomaly_type"], x["incident_no"]))

    true_incidents = incident_ids(true_anoms)
    caught_incidents = incident_ids(alerts[alerts["label"] == "anomaly"])
    incident_recall = len(true_incidents & caught_incidents) / len(true_incidents) if true_incidents else None

    conf_mat = []
    if len(type_subset) > 0:
        labels = sorted(type_subset["anomaly_type"].unique())
        conf_mat = confusion_matrix(
            type_subset["anomaly_type"], type_subset["predicted_type"], labels=labels
        ).tolist()

    n_true_anom = int((final_df["label"] == "anomaly").sum())
    n_sessions = len(final_df)

    return dict(
        n_sessions=n_sessions,
        n_true_anomalies=n_true_anom,
        anomaly_rate_pct=round(100 * n_true_anom / n_sessions, 3),
        test_sessions=len(test),
        test_anomalies=len(true_anoms),
        n_alerts=int(alerts["is_alert"].sum()),
        alert_budget_pct=round(100 * alerts["is_alert"].sum() / len(test), 3) if len(test) else 0,
        precision_at_budget=round(precision, 4),
        recall_at_budget=round(recall, 4),
        fpr_at_budget=round(fpr, 4),
        pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
        roc_auc=round(roc_auc, 4) if roc_auc is not None else None,
        balanced_accuracy_at_budget=round(balanced_acc, 4) if balanced_acc is not None else None,
        per_type_recall=per_type,
        insider_drift_fp_rate=round(insider_fp, 4),
        cold_start_alerts=int(cold_alerts["is_alert"].sum()) if len(cold_alerts) else 0,
        cold_start_precision=round(cold_precision, 4) if cold_precision is not None else None,
        anomaly_type_classification_accuracy=round(type_acc, 4) if type_acc is not None else None,
        anomaly_type_classification_coverage=round(type_coverage, 4) if type_coverage is not None else None,
        incident_recall_at_budget=round(float(incident_recall), 4) if incident_recall is not None else None,
        test_anomaly_type_support=type_support,
        anomaly_type_breakdown=final_df["anomaly_type"].value_counts().to_dict(),
        confusion_matrix=conf_mat,
    )


def save_metrics(final_df: pd.DataFrame, extra: dict) -> dict:
    metrics = compute_metrics(final_df)
    metrics.update(extra)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    return metrics
