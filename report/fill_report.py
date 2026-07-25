"""
fill_report.py
Auto-fills report_template.md with the actual numbers from outputs/metrics.json
and data/entities_meta.json, writing report/report.md. Run after src/pipeline.py.
"""
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with open(os.path.join(BASE, "outputs", "metrics.json")) as f:
        m = json.load(f)
    with open(os.path.join(BASE, "data", "entities_meta.json")) as f:
        entities = json.load(f)

    n_users = sum(1 for e in entities if e["entity_type"] == "user")
    n_svc = sum(1 for e in entities if e["entity_type"] == "service_account")
    n_edge = sum(1 for e in entities if e["entity_type"] == "edge_device")

    with open(os.path.join(BASE, "report", "report_template.md")) as f:
        text = f.read()

    replacements = {
        "*[N] users, [N] service accounts, [N] edge devices*":
            f"**{n_users} users, {n_svc} service accounts, {n_edge} edge devices**",
        "*[N] sessions generated over 30 simulated days.*":
            f"**{m['n_sessions']} sessions generated over 30 simulated days.**",
        "*[n_sessions]*": str(m["n_sessions"]),
        "*[n_true_anomalies] ([anomaly_rate_pct]%)*":
            f"{m['n_true_anomalies']} ({m['anomaly_rate_pct']}%)",
        "*[alert_budget_pct]% ([n_alerts] alerts)*":
            f"{m['alert_budget_pct']}% ({m['n_alerts']} alerts)",
        "*[precision_at_budget]*": str(m["precision_at_budget"]),
        "*[recall_at_budget]*": str(m["recall_at_budget"]),
        "*[pr_auc]*": str(m.get("pr_auc")),
        "*[roc_auc]*": str(m.get("roc_auc")),
        "*[balanced_accuracy_at_budget]*": str(m.get("balanced_accuracy_at_budget")),
        "*[incident_recall_at_budget]*": str(m.get("incident_recall_at_budget")),
        "*[anomaly_type_classification_accuracy]*": str(m["anomaly_type_classification_accuracy"]),
        "*[anomaly_type_classification_coverage]*": str(m.get("anomaly_type_classification_coverage")),
        "*[cold_start_alerts]*": str(m["cold_start_alerts"]),
    }
    for k, v in replacements.items():
        text = text.replace(k, v)

    out_path = os.path.join(BASE, "report", "report.md")
    with open(out_path, "w") as f:
        f.write(text)
    print(f"Filled report written to {out_path}")


if __name__ == "__main__":
    main()
