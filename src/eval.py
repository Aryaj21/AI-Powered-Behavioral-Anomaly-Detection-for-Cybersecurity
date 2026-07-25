"""Rigorous evaluation on temporal TEST split only."""
import json
import os

import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    recall_score, roc_auc_score,
)

from config import OUT_DIR
from config import ALERT_BUDGET
from explain import SHAP_AVAILABLE


def _topk_component_metrics(test: pd.DataFrame, column: str, k: int) -> dict:
    chosen = test.sort_values(column, ascending=False).head(k)
    positives = test["label"].eq("anomaly")
    tp = int(chosen["label"].eq("anomaly").sum())
    fp = int(chosen["label"].eq("normal").sum())
    fn = int(positives.sum()) - tp
    y = positives.astype(int)
    return {
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "fpr": round(fp / max(int((~positives).sum()), 1), 4),
        "pr_auc": round(float(average_precision_score(y, test[column])), 4) if y.nunique() > 1 else None,
        "roc_auc": round(float(roc_auc_score(y, test[column])), 4) if y.nunique() > 1 else None,
    }


def compute_metrics(final_df: pd.DataFrame) -> dict:
    test = final_df[final_df["split"] == "test"].copy()
    alerts = test[test["is_alert"]]
    model_alerts = test[test["model_is_alert"]]
    normals = test[test["label"] == "normal"]
    true_anoms = test[test["label"] == "anomaly"]

    tp = int(alerts["label"].eq("anomaly").sum())
    fp = int(alerts["label"].eq("normal").sum())
    fn = int((~true_anoms["is_alert"]).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    fpr = fp / len(normals) if len(normals) else 0
    model_tp = int(model_alerts["label"].eq("anomaly").sum())
    model_fp = int(model_alerts["label"].eq("normal").sum())
    model_fn = int((~true_anoms["model_is_alert"]).sum())
    model_precision = model_tp / (model_tp + model_fp) if (model_tp + model_fp) else 0
    model_recall = model_tp / (model_tp + model_fn) if (model_tp + model_fn) else 0
    model_fpr = model_fp / len(normals) if len(normals) else 0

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

    # Compare the ensemble against simple, reproducible ranking baselines at
    # the same analyst budget. This makes the ensemble's added value visible.
    k = max(5, int(len(test) * ALERT_BUDGET))
    baseline_metrics = {
        "isolation_forest_only": _topk_component_metrics(test, "isolation_forest_score", k),
        "rules_only": _topk_component_metrics(test, "rule_score", k),
        "ensemble": _topk_component_metrics(test, "risk_score", k),
    }
    class_labels = sorted(true_anoms["anomaly_type"].dropna().unique())
    class_recall = {}
    if len(type_subset):
        class_recall = {
            label: round(float(recall_score(
                type_subset["anomaly_type"], type_subset["predicted_type"],
                labels=[label], average="macro", zero_division=0)), 4)
            for label in class_labels
        }
        macro_f1 = float(f1_score(
            type_subset["anomaly_type"], type_subset["predicted_type"],
            labels=class_labels, average="macro", zero_division=0
        ))
    else:
        macro_f1 = None
    ts = pd.to_datetime(test["timestamp"])
    span_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1.0)
    model_fp = int(model_alerts["label"].eq("normal").sum())
    cold_normals = test[(test["is_cold_start"] == 1) & (test["label"] == "normal")]
    cold_fp = int(cold_normals["model_is_alert"].sum())
    drift_rows = test[test["anomaly_type"] == "insider_drift"].copy()
    drift_recovery_hours = []
    for eid, g in drift_rows.groupby("entity_id"):
        g = g.sort_values("timestamp")
        shift = pd.to_datetime(g["timestamp"].min())
        threshold = float(g["calibrated_threshold"].iloc[0])
        for pos in range(max(len(g) - 2, 0)):
            window = g.iloc[pos:pos + 3]
            if len(window) == 3 and (window["risk_score"] < threshold).all():
                drift_recovery_hours.append((pd.to_datetime(window["timestamp"].iloc[0]) - shift).total_seconds() / 3600)
                break
    if len(alerts):
        explanation_len = alerts["explanation"].fillna("").astype(str).str.len()
        has_rule = alerts["rule_evidence"].apply(lambda x: isinstance(x, list) and len(x) > 0)
        has_model = alerts["model_evidence"].apply(lambda x: isinstance(x, list) and len(x) > 0)
        has_action = alerts["recommended_action"].fillna("").astype(str).str.len() > 0
        explanation_quality = {
            "alerts_reviewed": int(len(alerts)),
            "rule_evidence_rate": round(float(has_rule.mean()), 4),
            "model_evidence_rate": round(float(has_model.mean()), 4),
            "recommended_action_rate": round(float(has_action.mean()), 4),
            "concise_under_360_chars_rate": round(float((explanation_len <= 360).mean()), 4),
            "rubric_score_4": round(float((has_rule.mean() + has_model.mean() + has_action.mean() + (explanation_len <= 360).mean())), 2),
            "shap_available": bool(SHAP_AVAILABLE),
        }
    else:
        explanation_quality = {"alerts_reviewed": 0, "rubric_score_4": 0.0}

    conf_mat = []
    if len(type_subset) > 0:
        labels = sorted(set(class_labels) | set(type_subset["predicted_type"].dropna().unique()))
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
        model_precision_at_budget=round(model_precision, 4),
        model_recall_at_budget=round(model_recall, 4),
        model_fpr_at_budget=round(model_fpr, 4),
        false_positives_per_1000_events=round(1000 * model_fp / max(len(test), 1), 2),
        analyst_alerts_per_day=round(len(model_alerts) / span_days, 2),
        calibrated_threshold=float(test["calibrated_threshold"].iloc[0]) if len(test) else None,
        cold_start_false_positive_rate=round(cold_fp / max(len(cold_normals), 1), 4),
        cold_start_normal_events=int(len(cold_normals)),
        drift_recovery_time_hours=round(float(sum(drift_recovery_hours) / len(drift_recovery_hours)), 2) if drift_recovery_hours else None,
        drift_entities_evaluated=int(drift_rows["entity_id"].nunique()),
        pr_auc=round(pr_auc, 4) if pr_auc is not None else None,
        roc_auc=round(roc_auc, 4) if roc_auc is not None else None,
        balanced_accuracy_at_budget=round(balanced_acc, 4) if balanced_acc is not None else None,
        per_type_recall=per_type,
        insider_drift_fp_rate=round(insider_fp, 4),
        cold_start_alerts=int(cold_alerts["is_alert"].sum()) if len(cold_alerts) else 0,
        cold_start_precision=round(cold_precision, 4) if cold_precision is not None else None,
        anomaly_type_classification_accuracy=round(type_acc, 4) if type_acc is not None else None,
        anomaly_type_classification_macro_f1=round(macro_f1, 4) if macro_f1 is not None else None,
        anomaly_type_classification_per_class_recall=class_recall,
        anomaly_type_classification_coverage=round(type_coverage, 4) if type_coverage is not None else None,
        incident_recall_at_budget=round(float(incident_recall), 4) if incident_recall is not None else None,
        baseline_comparison=baseline_metrics,
        explanation_quality=explanation_quality,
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
