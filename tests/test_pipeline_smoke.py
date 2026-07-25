import json
import os
import sys
import unittest
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import ALERT_BUDGET  # noqa: E402
from generate_data import build_dataset  # noqa: E402
from features import build_features  # noqa: E402
from detect import run_detection  # noqa: E402
from online_scorer import OnlineScorer, SQLiteStateStore  # noqa: E402
from stream_migrator import OnlineMigrator  # noqa: E402
from llm_explainer import explain_alert  # noqa: E402


class PipelineSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = build_dataset()
        cls.features = build_features(cls.raw)

    def test_schema_and_temporal_split(self):
        required = {"entity_id", "entity_type", "timestamp", "label", "anomaly_type", "split"}
        self.assertTrue(required.issubset(self.raw.columns))
        self.assertEqual(set(self.raw["split"]), {"train", "test"})
        self.assertGreater(len(self.raw[self.raw["label"] == "anomaly"]), 0)

    def test_no_future_history_for_first_event(self):
        first = self.features.sort_values("timestamp").groupby("entity_id").head(1)
        self.assertTrue((first["entity_history_length"] == 0).all())
        self.assertTrue(first["is_cold_start"].eq(1).all())

    def test_detection_budget_and_temporal_scope(self):
        scored, _ = run_detection(self.features)
        alerts = scored[scored["is_alert"]]
        test = scored[scored["split"] == "test"]
        self.assertTrue((alerts["split"] == "test").all())
        self.assertLessEqual(len(alerts), max(5, int(len(test) * ALERT_BUDGET)))

    def test_all_entity_types_are_generated(self):
        self.assertEqual(
            set(self.raw["entity_type"]),
            {"user", "service_account", "edge_device"},
        )

    def test_online_score_updates_state_after_event(self):
        event = self.raw.iloc[0].to_dict()
        event.pop("label", None)
        event.pop("anomaly_type", None)
        with tempfile.TemporaryDirectory() as tmp:
            scorer = OnlineScorer(SQLiteStateStore(os.path.join(tmp, "state.sqlite")))
            result = scorer.score(event)
            self.assertIn("risk_score", result)
            self.assertEqual(result["entity_history_length"], 0)
            self.assertEqual(len(scorer.store.history(event["entity_id"])), 1)

    def test_online_scorer_uses_saved_models(self):
        event = self.raw.iloc[0].to_dict()
        event.pop("label", None)
        event.pop("anomaly_type", None)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "models.joblib")
            state_path = os.path.join(tmp, "state.sqlite")
            # run_detection saves models
            scored, models = run_detection(self.features)
            import joblib
            joblib.dump(models, model_path)
            scorer = OnlineScorer(SQLiteStateStore(state_path), model_path=model_path)
            result = scorer.score(event)
            self.assertIn("risk_score", result)
            self.assertEqual(result["scoring_mode"], "trained_ensemble")

    def test_online_migrator_exposes_adaptive_output(self):
        event = self.raw.iloc[0].to_dict()
        event.pop("label", None)
        event.pop("anomaly_type", None)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "state.sqlite")
            migrator_path = os.path.join(tmp, "migrator.joblib")
            scorer = OnlineScorer(
                SQLiteStateStore(state_path),
                migrator=OnlineMigrator(migrator_path, max_history=8),
            )
            result = scorer.score(event)
            self.assertIn("migrator_score", result)
            self.assertIn("migration_status", result)
            self.assertIn(result["migration_status"], {"idle", "ready", "warmup"})

    def test_llm_explainer_generates_narratives(self):
        """Test that narrative explanations can be generated without errors."""
        alert_data = {
            "predicted_type": "credential_stuffing",
            "predicted_type_confidence": 0.97,
            "risk_score": 0.75,
            "rule_flags": [
                "10 distinct accounts from one source IP in 10 min",
                "authentication failed",
            ],
            "model_factors": ["failed_auth_1h", "distinct_entities_per_ip_10min"],
            "entity_type": "service_account",
            "entity_id": "sa_payment_api",
            "entity_history_length": 42,
            "explanation": "Risk 0.75 = IF(0.93) + Baseline(1.0) + Sequence(0.0) + Rules(3.0).",
        }
        result = explain_alert(alert_data, include_technical=False)
        self.assertIn("llm_status", result)
        # llm_status can be 'generated' (LLM available), 'fallback' (LLM unavailable), or 'skipped'
        self.assertIn(result["llm_status"], {"generated", "fallback", "skipped"})
        # Check that narrative was generated (either by LLM or fallback)
        if result["llm_status"] in {"generated", "fallback"}:
            self.assertIn("narrative", result)
            self.assertIsInstance(result["narrative"], str)
            self.assertGreater(len(result["narrative"]), 0)

    def test_online_scorer_includes_narrative_in_alerts(self):
        """Test that high-risk events get narrative explanations."""
        event = self.raw.iloc[0].to_dict()
        event.pop("label", None)
        event.pop("anomaly_type", None)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "state.sqlite")
            scorer = OnlineScorer(SQLiteStateStore(state_path))
            result = scorer.score(event)
            self.assertIn("narrative_explanation", result)
            # narrative_explanation may be empty if gpt4all is not available
            self.assertIsInstance(result["narrative_explanation"], str)

    def test_eval_metrics_structure(self):
        from eval import compute_metrics
        scored, _ = run_detection(self.features)
        n = len(scored)
        scored["is_alert"] = False
        scored["model_is_alert"] = False
        scored["predicted_type"] = "brute_force"
        scored["predicted_type_confidence"] = 0.9
        scored["rule_evidence"] = [["flag"] for _ in range(n)]
        scored["model_evidence"] = [["shap"] for _ in range(n)]
        scored["explanation"] = "test explanation"
        scored["recommended_action"] = "lock account"
        metrics = compute_metrics(scored)
        required_keys = {
            "false_positives_per_1000_events", "cold_start_false_positive_rate",
            "drift_recovery_time_hours", "incident_recall_at_budget",
            "anomaly_type_classification_coverage",
        }
        self.assertTrue(required_keys.issubset(metrics.keys()))


if __name__ == "__main__":
    unittest.main()
