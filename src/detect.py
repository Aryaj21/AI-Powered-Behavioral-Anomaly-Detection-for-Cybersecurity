"""
detect.py
Ensemble detector combining:
  1. IsolationForest (unsupervised)
  2. One-Class SVM baseline profiler
  3. GRU sequence autoencoder reconstruction error
  4. Rule-based signal scorer (explainability)

final_risk_score = W_ISO * iso + W_BASELINE * baseline + W_SEQUENCE * seq + W_RULES * rules

`model_is_alert` is the pure detector output: the top ALERT_BUDGET fraction
of temporally held-out test sessions by risk. `is_alert` is a separate
analyst-queue policy (entity caps/diversity) and is never used as the model
metric.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from baseline import fit_baseline, score_baseline
from config import (
    ALERT_BUDGET, NUMERIC_FEATURES, OUT_DIR, RULE_THRESHOLDS,
    W_BASELINE, W_ISO, W_RULES, W_SEQUENCE,
)
from sequence_model import score_sequences, train_sequence_model
from alert_queue import calibrate_threshold, select_alerts


def rule_score_row(row):
    score, flags = 0.0, []
    if row["geo_velocity_kmph"] > RULE_THRESHOLDS["geo_velocity_kmph"]:
        score += 3
        flags.append(f"impossible travel: {row['geo_velocity_kmph']:.0f} km/h implied speed")
    if row["failed_auth_1h"] > RULE_THRESHOLDS["failed_auth_1h"]:
        score += 3
        flags.append(f"{int(row['failed_auth_1h'])} failed auth attempts in the last hour")
    if row["distinct_entities_per_ip_10min"] > RULE_THRESHOLDS["distinct_entities_per_ip_10min"]:
        score += 2.5
        flags.append(f"{int(row['distinct_entities_per_ip_10min'])} distinct accounts from one source IP in 10 min")
    if row["device_mismatch"]:
        score += 2
        flags.append("device fingerprint does not match entity history")
    if row.get("resource_sensitivity", 0) and row.get("off_hours_ratio_7d", 0) > RULE_THRESHOLDS["off_hours_ratio_7d"]:
        score += 2.0
        flags.append("off-hours access to sensitive resource")
    if row.get("cumulative_novel_7d", 0) >= RULE_THRESHOLDS["cumulative_novel_7d"]:
        score += 1.5
        flags.append(f"{int(row['cumulative_novel_7d'])} novel resources accessed in 7 days")
    if row["resource_is_new"] and row["hour_of_day_deviation"] > RULE_THRESHOLDS["hour_of_day_deviation"]:
        score += 1.5
        flags.append("new resource accessed at an unusual hour for this entity")
    elif row["resource_is_new"]:
        score += 0.5
        flags.append("resource not previously seen for this entity")
    if row["hour_of_day_deviation"] > RULE_THRESHOLDS["hour_of_day_deviation"]:
        score += 1
        flags.append(f"login {row['hour_of_day_deviation']:.1f} std devs from habitual hour")
    if row["auth_failed"]:
        score += 0.5
        flags.append("authentication failed")
    return score, flags


def run_detection(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = feat_df.copy()

    train_mask = df["split"] == "train"
    X_train = df.loc[train_mask, NUMERIC_FEATURES].fillna(0).values

    iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=42, n_jobs=-1)
    iso.fit(X_train)

    ocsvm, scaler = fit_baseline(df)
    seq_model = train_sequence_model(df)

    X_all = df[NUMERIC_FEATURES].fillna(0).values
    raw_iso = -iso.decision_function(X_all)
    iso_lo, iso_hi = raw_iso.min(), raw_iso.max()
    iso_norm = (raw_iso - iso_lo) / (iso_hi - iso_lo + 1e-9)

    baseline_norm = score_baseline(df, ocsvm, scaler)
    seq_norm = score_sequences(df, seq_model).values

    rule_scores, rule_flags = [], []
    for _, row in df.iterrows():
        s, f = rule_score_row(row)
        rule_scores.append(s)
        rule_flags.append(f)
    rule_arr = np.array(rule_scores)
    rule_norm = rule_arr / (rule_arr.max() if rule_arr.max() > 0 else 1)

    df["isolation_forest_score"] = iso_norm
    df["baseline_score"] = baseline_norm
    df["sequence_score"] = seq_norm
    df["rule_score"] = rule_arr
    df["rule_flags"] = rule_flags
    df["risk_score"] = (
        W_ISO * iso_norm + W_BASELINE * baseline_norm +
        W_SEQUENCE * seq_norm + W_RULES * rule_norm
    )

    # Deployment threshold is calibrated without looking at test labels or
    # test scores. Exact top-k is used below only to make the offline analyst
    # budget deterministic; streaming inference uses this training cutoff.
    df["calibrated_threshold"] = calibrate_threshold(
        df.loc[train_mask, "risk_score"], ALERT_BUDGET
    )

    pure_selected, selected = select_alerts(df, ALERT_BUDGET)
    df["is_alert"] = False
    df["model_is_alert"] = False
    df.loc[pure_selected, "model_is_alert"] = True
    df.loc[selected, "is_alert"] = True

    calibrated_thresh = float(df.loc[train_mask, "calibrated_threshold"].iloc[0])
    models = dict(
        iso=iso, ocsvm=ocsvm, scaler=scaler, seq_model=seq_model,
        iso_bounds=(iso_lo, iso_hi), calibrated_threshold=calibrated_thresh,
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(models, os.path.join(OUT_DIR, "models.joblib"))
    return df.sort_values("risk_score", ascending=False), models
