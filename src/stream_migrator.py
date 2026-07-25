"""Lightweight online migrator for real-time adaptation.

The migrator keeps a bounded history of recent events and uses a small
incremental classifier to learn from pseudo-labeled stream data. It is meant
for scalability: it avoids full retraining, persists its state to disk, and
uses only a small fixed-size feature vector.
"""
import os
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier

from config import OUT_DIR


class OnlineMigrator:
    """Incremental classifier that adapts to recent stream observations."""

    def __init__(self, path=None, max_history=250, min_samples=12, update_every=3):
        self.path = path or os.path.join(OUT_DIR, "online_migrator.joblib")
        self.max_history = max_history
        self.min_samples = min_samples
        self.update_every = update_every
        self.model = None
        self.training_count = 0
        self.history: List[Tuple[np.ndarray, float]] = []
        self.status = "idle"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            payload = joblib.load(self.path)
            if isinstance(payload, dict):
                self.model = payload.get("model")
                self.history = payload.get("history", [])
                self.training_count = int(payload.get("training_count", len(self.history)))
                self.status = payload.get("status", "ready" if self.training_count >= self.min_samples else "warmup")
            else:
                self.model = payload
        except Exception:
            self.model = None

    def _save(self):
        payload = {
            "model": self.model,
            "history": self.history,
            "training_count": self.training_count,
            "status": self.status,
        }
        joblib.dump(payload, self.path)

    def _feature_vector(self, row, history_len, rule_score, risk_score, threshold):
        return np.array([
            float(row.get("hour_of_day_deviation", 0.0)),
            float(row.get("geo_velocity_kmph", 0.0)),
            float(row.get("resource_is_new", 0.0)),
            float(row.get("novel_resource_ratio_24h", 0.0)),
            float(row.get("device_mismatch", 0.0)),
            float(row.get("failed_auth_1h", 0.0)),
            float(row.get("auth_failed", 0.0)),
            float(row.get("session_duration_zscore", 0.0)),
            float(row.get("distinct_entities_per_ip_10min", 0.0)),
            float(row.get("resource_sensitivity", 0.0)),
            float(row.get("cumulative_novel_7d", 0.0)),
            float(row.get("off_hours_ratio_7d", 0.0)),
            float(row.get("command_entropy_24h", 0.0)),
            float(max(history_len, 0) / 10.0),
            float(min(max(rule_score, 0.0) / 10.0, 1.0)),
            float(min(max(risk_score, 0.0), 1.0)),
            float(max(threshold, 0.0)),
        ], dtype=np.float64)

    def _pseudo_label(self, row, risk_score, rule_score, threshold, is_alert):
        if is_alert or risk_score >= max(threshold, 0.55):
            return 1.0
        if rule_score >= 6.0 or (float(row.get("device_mismatch", 0.0)) and float(row.get("resource_is_new", 0.0))):
            return 0.75
        return 0.0

    def score(self, features):
        if self.model is None:
            if self.history:
                recent = np.mean([label for _, label in self.history[-self.min_samples:]])
                return float(np.clip(recent, 0.0, 1.0))
            return 0.5
        try:
            prob = self.model.predict_proba([features])[0, 1]
        except Exception:
            prob = float(self.model.predict([features])[0])
        return float(np.clip(prob, 0.0, 1.0))

    def consume(self, row, history_len, risk_score, rule_score, threshold, is_alert):
        features = self._feature_vector(row, history_len, rule_score, risk_score, threshold)
        label = self._pseudo_label(row, risk_score, rule_score, threshold, is_alert)

        self.history.append((features, label))
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        if self.model is None:
            self.model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=1000,
                tol=1e-3,
                random_state=42,
            )

        if self.training_count % self.update_every == 0 or self.training_count < self.min_samples:
            X = np.vstack([item[0] for item in self.history[-max(self.min_samples, 4):]])
            y = np.array([item[1] for item in self.history[-max(self.min_samples, 4):]], dtype=float)
            self.model.partial_fit(X, y >= 0.5, classes=[0, 1])

        self.training_count += 1
        self.status = "ready" if self.training_count >= self.min_samples else "warmup"
        self._save()
        return self.score(features)
