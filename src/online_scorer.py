"""Incremental inference path with a persistent SQLite state store.

Training remains in ``pipeline.py``. This module never fits a model: it keeps
only bounded per-entity history and scores one event at a time.
"""
import json
import os
import sqlite3
import threading
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from config import OUT_DIR, RULE_THRESHOLDS, NUMERIC_FEATURES, W_ISO, W_BASELINE, W_SEQUENCE, W_RULES
from detect import rule_score_row
from features import build_features
from baseline import score_baseline
from sequence_model import score_sequences
from stream_migrator import OnlineMigrator
from llm_explainer import explain_alert


class SQLiteStateStore:
    """Small durable state store suitable for a single worker or partition."""

    def __init__(self, path=None, max_events=100):
        self.path = path or os.path.join(OUT_DIR, "online_state.sqlite")
        self.max_events = max_events
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.Lock()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS entity_events (entity_id TEXT, ts TEXT, payload TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_entity_ts ON entity_events(entity_id, ts)")
            db.commit()

    def history(self, entity_id):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT payload FROM entity_events WHERE entity_id=? ORDER BY ts DESC LIMIT ?",
                (entity_id, self.max_events),
            ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def append(self, event):
        eid, ts = event["entity_id"], str(event["timestamp"])
        with self._lock, closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO entity_events VALUES (?, ?, ?)", (eid, ts, json.dumps(event, default=str)))
            db.execute(
                "DELETE FROM entity_events WHERE entity_id=? AND rowid NOT IN "
                "(SELECT rowid FROM entity_events WHERE entity_id=? ORDER BY ts DESC LIMIT ?)",
                (eid, eid, self.max_events),
            )
            db.commit()


class OnlineScorer:
    def __init__(self, store=None, model_path=None, migrator=None):
        self.store = store or SQLiteStateStore()
        self.model_path = model_path or os.path.join(OUT_DIR, "models.joblib")
        self.models = None
        self.migrator = migrator or OnlineMigrator()
        if os.path.exists(self.model_path):
            try:
                self.models = joblib.load(self.model_path)
            except Exception as e:
                print(f"[OnlineScorer] Warning: failed to load models from {self.model_path}: {e}")

    def score(self, event):
        required = {"session_id", "entity_id", "entity_type", "timestamp", "source_ip",
                    "geo_city", "geo_lat", "geo_lon", "resource_accessed", "auth_method",
                    "auth_success", "session_duration_sec", "command_sequence", "device_fingerprint"}
        missing = required - set(event)
        if missing:
            raise ValueError(f"Missing event fields: {sorted(missing)}")

        current = dict(event)
        current["timestamp"] = pd.Timestamp(current["timestamp"]).isoformat()
        current.setdefault("label", "normal")
        current.setdefault("anomaly_type", "none")
        history = self.store.history(current["entity_id"])
        frame = pd.DataFrame(history + [current])
        features = build_features(frame)
        curr_feat = features[features["session_id"] == current["session_id"]].copy()
        row = curr_feat.iloc[-1].copy()
        rule_score, flags = rule_score_row(row)

        if self.models and "iso" in self.models:
            X_curr = curr_feat[NUMERIC_FEATURES].fillna(0).values
            raw_iso = -self.models["iso"].decision_function(X_curr)[0]
            iso_lo, iso_hi = self.models.get("iso_bounds", (raw_iso, raw_iso + 1.0))
            iso_norm = float(np.clip((raw_iso - iso_lo) / (iso_hi - iso_lo + 1e-9), 0.0, 1.0))

            baseline_norm = float(score_baseline(curr_feat, self.models["ocsvm"], self.models["scaler"])[0])
            seq_norm = float(score_sequences(curr_feat, self.models["seq_model"]).iloc[0])
            rule_norm = float(min(rule_score / 10.0, 1.0))

            risk = float(
                W_ISO * iso_norm + W_BASELINE * baseline_norm +
                W_SEQUENCE * seq_norm + W_RULES * rule_norm
            )
            threshold = float(self.models.get("calibrated_threshold", 0.55))
            scoring_mode = "trained_ensemble"
        else:
            deviation = min(float(row["hour_of_day_deviation"]) / 4, 1.0)
            velocity = min(float(row["geo_velocity_kmph"]) / RULE_THRESHOLDS["geo_velocity_kmph"], 1.0)
            risk = min(1.0, 0.55 * min(rule_score / 6.0, 1.0) + 0.25 * deviation + 0.20 * velocity)
            threshold = 0.55
            scoring_mode = "heuristic_fallback"

        migrator_score = self.migrator.consume(
            row,
            len(history),
            risk,
            rule_score,
            threshold,
            bool(risk >= threshold),
        )
        migrator_score = float(np.clip(migrator_score, 0.0, 1.0))
        adaptive_risk = float(np.clip((risk + migrator_score) / 2.0, 0.0, 1.0))
        
        # Generate LLM narrative explanation if this looks like an alert
        llm_narrative = ""
        if adaptive_risk >= threshold:
            alert_dict = {
                "predicted_type": "potential_anomaly",
                "predicted_type_confidence": min(adaptive_risk, 1.0),
                "risk_score": adaptive_risk,
                "rule_flags": flags,
                "model_factors": [],
                "entity_type": current.get("entity_type", "unknown"),
                "entity_id": current.get("entity_id", "unknown"),
                "entity_history_length": len(history),
                "explanation": "",
            }
            llm_result = explain_alert(alert_dict, include_technical=False)
            llm_narrative = llm_result.get("narrative", "")
        
        self.store.append(current)  # update state only after scoring: strictly causal, no leakage
        return {
            "session_id": current["session_id"], "entity_id": current["entity_id"],
            "timestamp": current["timestamp"], "risk_score": round(adaptive_risk, 4),
            "is_alert": bool(adaptive_risk >= threshold), "model_is_alert": bool(adaptive_risk >= threshold),
            "rule_score": rule_score, "contributing_factors": flags,
            "entity_history_length": len(history), "is_cold_start": int(len(history) < 5),
            "calibrated_threshold": round(threshold, 4), "scoring_mode": scoring_mode,
            "migrator_score": round(migrator_score, 4), "migration_status": self.migrator.status,
            "narrative_explanation": llm_narrative,
        }

