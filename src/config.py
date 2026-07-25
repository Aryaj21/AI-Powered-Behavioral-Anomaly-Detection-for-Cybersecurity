"""Shared constants for train/test split, paths, and model weights."""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "outputs")

SIM_START = "2026-06-01"
TRAIN_DAYS = 24
MIN_HISTORY = 5
TRAILING_WINDOW_DAYS = 14
# Exponential decay used by the population fallback in online scoring.
POPULATION_HALFLIFE_DAYS = 14.0
ALERT_BUDGET = 0.01

SENSITIVE_RESOURCES = {
    "/admin/config", "/finance/reports", "/hr/records",
    "/db/customer_table", "/scada/plc_1", "/scada/plc_2",
}

W_ISO = 0.25
W_BASELINE = 0.20
W_SEQUENCE = 0.25
W_RULES = 0.30

SEQUENCE_LEN = 8

NUMERIC_FEATURES = [
    "hour_of_day_deviation", "geo_velocity_kmph", "resource_is_new",
    "novel_resource_ratio_24h", "device_mismatch", "failed_auth_1h",
    "auth_failed", "session_duration_zscore", "distinct_entities_per_ip_10min",
    "resource_sensitivity", "cumulative_novel_7d", "off_hours_ratio_7d",
    "command_entropy_24h",
]

SESSION_FEATURE_COLS = [
    "hour_of_day_deviation", "resource_is_new", "auth_failed",
    "session_duration_zscore", "resource_sensitivity", "command_entropy_24h",
]

CLASSIFIER_FEATURES = NUMERIC_FEATURES + ["baseline_score", "sequence_score"]

RULE_THRESHOLDS = dict(
    geo_velocity_kmph=900,
    failed_auth_1h=8,
    distinct_entities_per_ip_10min=5,
    hour_of_day_deviation=3.0,
    novel_resource_ratio_24h=0.6,
    cumulative_novel_7d=3,
    off_hours_ratio_7d=0.6,
)
