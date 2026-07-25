"""
features.py
Turns raw access-log rows into behavioural features for detection.

Design principle: every feature for a session is computed using ONLY that
entity's (and the population's) history *before* the session timestamp.
This mirrors a real streaming deployment and avoids label/future leakage.

Cold-start handling: entities with < MIN_HISTORY prior sessions get their
individual baseline blended with an entity_type-level population baseline.

Concept drift handling: baselines use a TRAILING WINDOW (default 14 days).
"""
from collections import Counter

import numpy as np
import pandas as pd

from config import MIN_HISTORY, POPULATION_HALFLIFE_DAYS, TRAILING_WINDOW_DAYS, SENSITIVE_RESOURCES

GEO_R_KM = 6371


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * GEO_R_KM * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    # Population fallback is maintained online from events already observed.
    # Do not compute it from the full dataframe: that would leak future/test
    # behaviour into early rows and inflate cold-start scores.
    pop = {}
    default_pop = dict(mean_hour=12.0, std_hour=4.0, mean_duration=300.0, std_duration=120.0)

    feats = []
    hist = {}
    ip_recent_entities = {}

    for _, row in df.iterrows():
        eid, etype = row["entity_id"], row["entity_type"]
        ts = row["timestamp"]
        h = hist.setdefault(eid, dict(
            sessions=[], hours=[], resources=set(), fingerprints=set(),
            failed_auth_ts=[], locations=[],
        ))

        p_hist = pop.setdefault(etype, dict(hours=[], durations=[], weights=[], last_ts=None))
        # Decay population memory before using it. This is causal and lets a
        # legitimate population-wide shift become the new normal over time.
        if p_hist["last_ts"] is not None:
            age_days = max((ts - p_hist["last_ts"]).total_seconds() / 86400.0, 0.0)
            decay = 0.5 ** (age_days / POPULATION_HALFLIFE_DAYS)
            p_hist["weights"] = [w * decay for w in p_hist["weights"]]
        if p_hist["hours"]:
            weights = np.asarray(p_hist["weights"])
            pop_stats = dict(
                mean_hour=float(np.average(p_hist["hours"], weights=weights)),
                std_hour=max(float(np.sqrt(np.average((np.asarray(p_hist["hours"]) - np.average(p_hist["hours"], weights=weights)) ** 2, weights=weights))), 1.0),
                mean_duration=float(np.average(p_hist["durations"], weights=weights)),
                std_duration=max(float(np.sqrt(np.average((np.asarray(p_hist["durations"]) - np.average(p_hist["durations"], weights=weights)) ** 2, weights=weights))), 1.0),
            )
        else:
            pop_stats = default_pop

        n_hist = len(h["sessions"])
        cold_start = n_hist < MIN_HISTORY

        window_hours = [hh for (t, hh) in zip(h["sessions"], h["hours"])
                         if (ts - t).days <= TRAILING_WINDOW_DAYS] or h["hours"]
        if window_hours:
            mean_h, std_h = np.mean(window_hours), max(np.std(window_hours), 1.0)
        else:
            mean_h, std_h = pop_stats["mean_hour"], pop_stats["std_hour"]
        if cold_start and window_hours:
            blend = n_hist / MIN_HISTORY
            mean_h = blend * mean_h + (1 - blend) * pop_stats["mean_hour"]
            std_h = blend * std_h + (1 - blend) * pop_stats["std_hour"]
        hour_dev = min(abs(ts.hour - mean_h), 24 - abs(ts.hour - mean_h)) / std_h

        geo_velocity_kmph = 0.0
        if h["locations"]:
            last_ts, last_lat, last_lon = h["locations"][-1]
            dt_hours = max((ts - last_ts).total_seconds() / 3600, 1e-3)
            dist = haversine_km(last_lat, last_lon, row["geo_lat"], row["geo_lon"])
            geo_velocity_kmph = dist / dt_hours

        resource_is_new = int(row["resource_accessed"] not in h["resources"]) if n_hist else 0
        recent_res_list = h.get("recent_resources", [])
        recent_res_list = [(t, r) for (t, r) in recent_res_list if (ts - t).total_seconds() <= 86400]
        novel_resource_ratio_24h = 0.0
        if recent_res_list:
            novel = sum(1 for (t, r) in recent_res_list if r not in h["resources"])
            novel_resource_ratio_24h = novel / len(recent_res_list)

        device_mismatch = int(bool(h["fingerprints"]) and row["device_fingerprint"] not in h["fingerprints"])

        recent_fails = [t for t in h["failed_auth_ts"] if (ts - t).total_seconds() <= 3600]
        failed_auth_1h = len(recent_fails)

        durations = h.get("durations", [])
        if len(durations) >= 3:
            mu_d, sd_d = np.mean(durations), max(np.std(durations), 1.0)
        else:
            mu_d, sd_d = pop_stats["mean_duration"], pop_stats["std_duration"]
        dur_z = (row["session_duration_sec"] - mu_d) / sd_d

        ip = row["source_ip"]
        ip_hist = ip_recent_entities.setdefault(ip, [])
        ip_hist_recent = [(t, e) for (t, e) in ip_hist if (ts - t).total_seconds() <= 600]
        distinct_entities_per_ip_10min = len(set(e for (t, e) in ip_hist_recent)) + 1
        ip_hist.append((ts, eid))
        ip_recent_entities[ip] = ip_hist_recent + [(ts, eid)]

        resource_sensitivity = int(row["resource_accessed"] in SENSITIVE_RESOURCES)

        recent_7d = [(t, r) for (t, r) in h.get("recent_resources", [])
                     if (ts - t).total_seconds() <= 7 * 86400]
        cumulative_novel_7d = sum(1 for (t, r) in recent_7d if r not in h["resources"])

        recent_sessions_7d = [(t, hh) for (t, hh) in zip(h["sessions"], h["hours"])
                              if (ts - t).days <= 7]
        off_hours_count = sum(1 for (t, hh) in recent_sessions_7d if hh < 6 or hh > 22)
        off_hours_ratio_7d = off_hours_count / max(len(recent_sessions_7d), 1)

        recent_cmds = [c for (t, c) in h.get("recent_commands", [])
                       if (ts - t).total_seconds() <= 86400]
        if recent_cmds:
            counts = Counter(recent_cmds)
            probs = np.array(list(counts.values())) / sum(counts.values())
            command_entropy_24h = float(-np.sum(probs * np.log2(probs + 1e-9)))
        else:
            command_entropy_24h = 0.0

        baseline_confidence = min(n_hist / MIN_HISTORY, 1.0)
        split = row.get("split", "train")

        feats.append(dict(
            session_id=row["session_id"], entity_id=eid, entity_type=etype,
            timestamp=ts, split=split,
            hour_of_day_deviation=hour_dev,
            geo_velocity_kmph=geo_velocity_kmph,
            resource_is_new=resource_is_new,
            novel_resource_ratio_24h=novel_resource_ratio_24h,
            device_mismatch=device_mismatch,
            failed_auth_1h=failed_auth_1h,
            auth_failed=int(not row["auth_success"]),
            session_duration_zscore=dur_z,
            distinct_entities_per_ip_10min=distinct_entities_per_ip_10min,
            resource_sensitivity=resource_sensitivity,
            cumulative_novel_7d=cumulative_novel_7d,
            off_hours_ratio_7d=off_hours_ratio_7d,
            command_entropy_24h=command_entropy_24h,
            is_cold_start=int(cold_start),
            baseline_confidence=baseline_confidence,
            entity_history_length=n_hist,
            command_sequence=row.get("command_sequence", ""),
            label=row.get("label", "normal"),
            anomaly_type=row.get("anomaly_type", "none"),
        ))

        h["sessions"].append(ts)
        h["hours"].append(ts.hour)
        h["resources"].add(row["resource_accessed"])
        h["fingerprints"].add(row["device_fingerprint"])
        h["locations"].append((ts, row["geo_lat"], row["geo_lon"]))
        h["durations"] = durations + [row["session_duration_sec"]]
        h["recent_resources"] = recent_res_list + [(ts, row["resource_accessed"])]
        h["recent_commands"] = h.get("recent_commands", []) + [(ts, row.get("command_sequence", ""))]
        if not row["auth_success"]:
            h["failed_auth_ts"].append(ts)
        p_hist["hours"].append(ts.hour)
        p_hist["durations"].append(float(row["session_duration_sec"]))
        p_hist["weights"].append(1.0)
        p_hist["last_ts"] = ts

    return pd.DataFrame(feats)


if __name__ == "__main__":
    import os
    from config import DATA_DIR
    df = pd.read_csv(os.path.join(DATA_DIR, "access_logs.csv"))
    feat_df = build_features(df)
    feat_df.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    print(feat_df.shape)
    print(feat_df.select_dtypes("number").describe().T[["mean", "std", "max"]])
