"""
explain.py
Builds a human-readable explanation for every alert, combining:
  - score decomposition (IF + baseline + sequence + rules)
  - rule-based flags from detect.py
  - SHAP feature attributions from the RandomForest classifier
  - recommended analyst actions per attack type
"""
import ast

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from config import CLASSIFIER_FEATURES
from llm_explainer import explain_alert

FEATURES = CLASSIFIER_FEATURES


def _shap_top_features(clf, X, top_n=2):
    if not SHAP_AVAILABLE or len(X) == 0:
        top_global = np.argsort(clf.feature_importances_)[::-1][:top_n]
        names = [FEATURES[i] for i in top_global]
        return [[(n, "high") for n in names] for _ in range(len(X))]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)
    preds = clf.predict(X)
    classes = list(clf.classes_)
    n_samples, n_features = len(X), len(FEATURES)

    results = []
    if isinstance(shap_values, list):
        sv = np.stack(shap_values, axis=0)
        layout = "class_first"
    else:
        sv = np.array(shap_values)
        if sv.shape == (len(classes), n_samples, n_features):
            layout = "class_first"
        else:
            layout = "class_last"

    for i in range(len(X)):
        cls_idx = classes.index(preds[i])
        if layout == "class_first":
            row_vals = sv[cls_idx, i, :]
        else:
            row_vals = sv[i, :, cls_idx]
        order = np.argsort(np.abs(row_vals))[::-1][:top_n]
        results.append([
            (FEATURES[j], "high" if row_vals[j] > 0 else "low")
            for j in order
        ])
    return results


FEATURE_LABELS = {
    "hour_of_day_deviation": "unusual login time for this entity",
    "geo_velocity_kmph": "implausible geographic travel speed",
    "resource_is_new": "first-time access to this resource",
    "novel_resource_ratio_24h": "high rate of novel resource access",
    "device_mismatch": "device fingerprint mismatch",
    "failed_auth_1h": "elevated failed-auth attempts",
    "auth_failed": "authentication failure",
    "session_duration_zscore": "atypical session duration",
    "distinct_entities_per_ip_10min": "many accounts from one source IP",
    "resource_sensitivity": "access to sensitive/high-value resource",
    "cumulative_novel_7d": "unusual expansion of resource footprint",
    "off_hours_ratio_7d": "elevated off-hours activity",
    "command_entropy_24h": "unusual command pattern diversity",
    "baseline_score": "deviation from entity behavioural baseline",
    "sequence_score": "session sequence reconstruction anomaly",
}

RECOMMENDED_ACTIONS = {
    "brute_force": "Lock account temporarily; block source IP; force password reset.",
    "impossible_travel": "Force step-up MFA; verify device; check for credential theft.",
    "credential_stuffing": "Block source IP; alert IAM team; review affected accounts.",
    "lateral_movement": "Isolate entity; audit resource access; check for compromise.",
    "device_spoofing": "Revoke session tokens; re-enroll device; verify certificate.",
    "low_and_slow_exfil": "Review data access logs; restrict sensitive resource access.",
    "unclassified_anomaly": "Escalate to Tier-2 analyst for manual review.",
}


def _parse_rule_flags(row):
    flags = row["rule_flags"]
    if isinstance(flags, list):
        return flags
    if isinstance(flags, str):
        try:
            return ast.literal_eval(flags)
        except (ValueError, SyntaxError):
            return [flags]
    return []


def build_explanations(classified_df: pd.DataFrame, clf) -> pd.DataFrame:
    df = classified_df.copy()
    alerts = df[df["is_alert"]]
    if len(alerts) == 0:
        df["contributing_factors"] = None
        df["rule_evidence"] = None
        df["model_evidence"] = None
        df["explanation"] = None
        df["recommended_action"] = None
        return df

    X = alerts[FEATURES].fillna(0)
    top_feats = _shap_top_features(clf, X)

    explanations, factor_lists, actions = [], [], []
    rule_evidence, model_evidence = [], []
    narrative_explanations = []
    for i, (_, row) in enumerate(alerts.iterrows()):
        score_breakdown = (
            f"Risk {row['risk_score']:.2f} = "
            f"IF({row.get('isolation_forest_score', 0):.2f}) + "
            f"Baseline({row.get('baseline_score', 0):.2f}) + "
            f"Sequence({row.get('sequence_score', 0):.2f}) + "
            f"Rules({row.get('rule_score', 0):.1f})"
        )
        rule_flags = _parse_rule_flags(row)
        model_factors = [FEATURE_LABELS.get(f, f) for f, _ in top_feats[i]]
        combined = list(dict.fromkeys(rule_flags + model_factors))[:4]
        factor_lists.append(combined)
        rule_evidence.append(rule_flags[:2])
        model_evidence.append(model_factors[:2])
        pred = row.get("predicted_type", "unclassified_anomaly")
        conf = row.get("predicted_type_confidence", None)
        conf_str = f" ({conf:.0%} confidence)" if pd.notna(conf) else ""
        action = RECOMMENDED_ACTIONS.get(pred, RECOMMENDED_ACTIONS["unclassified_anomaly"])
        actions.append(action)
        # Keep the triage sentence stable and compact; every factor is either
        # a directly verifiable rule observation or a named model feature.
        compact_rules = "; ".join(rule_flags[:2]) or "none"
        compact_model = "; ".join(model_factors[:2]) or "none"
        # Bound each section so a long rule/action cannot drown out the
        # evidence in an analyst queue or toast notification.
        compact_rules = compact_rules[:90]
        compact_model = compact_model[:90]
        compact_action = action[:95]
        explanations.append(
            f"{score_breakdown}. Type: '{pred}'{conf_str}. "
            f"Rules: {compact_rules}. Model: {compact_model}. "
            f"Action: {compact_action}"
        )
        # Generate LLM narrative explanation
        alert_dict = {
            "predicted_type": pred,
            "predicted_type_confidence": conf,
            "risk_score": row["risk_score"],
            "rule_flags": rule_flags,
            "model_factors": model_factors,
            "entity_type": row.get("entity_type", "unknown"),
            "entity_id": row.get("entity_id", "unknown"),
            "entity_history_length": row.get("entity_history_length", 0),
            "explanation": explanations[-1],
        }
        llm_result = explain_alert(alert_dict, include_technical=False)
        narrative = llm_result.get("narrative", "")
        narrative_explanations.append(narrative)

    df.loc[alerts.index, "contributing_factors"] = pd.Series(factor_lists, index=alerts.index)
    df.loc[alerts.index, "rule_evidence"] = pd.Series(rule_evidence, index=alerts.index)
    df.loc[alerts.index, "model_evidence"] = pd.Series(model_evidence, index=alerts.index)
    df.loc[alerts.index, "explanation"] = pd.Series(explanations, index=alerts.index)
    df.loc[alerts.index, "narrative_explanation"] = pd.Series(narrative_explanations, index=alerts.index)
    df.loc[alerts.index, "recommended_action"] = pd.Series(actions, index=alerts.index)
    return df
