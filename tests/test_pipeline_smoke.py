import json
import os
import sys
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import ALERT_BUDGET  # noqa: E402
from generate_data import build_dataset  # noqa: E402
from features import build_features  # noqa: E402
from detect import run_detection  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
