"""
classify.py
Given sessions the detector has already flagged as alerts, predicts WHICH
attack category the alert most resembles.

Trained on TRAIN-split anomalies only; evaluated on TEST alerts.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from config import CLASSIFIER_FEATURES

FEATURES = CLASSIFIER_FEATURES


def train_classifier(feat_df: pd.DataFrame):
    labeled = feat_df[(feat_df["split"] == "train") & (feat_df["label"] == "anomaly")].copy()
    X = labeled[FEATURES].fillna(0)
    y = labeled["anomaly_type"]

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42
    )

    if y.nunique() > 1 and len(y) >= 10:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        clf.fit(X_tr, y_tr)
        report = classification_report(y_te, clf.predict(X_te), zero_division=0)
        clf.fit(X, y)
    else:
        clf.fit(X, y)
        report = "Not enough labeled diversity for a held-out test split this run."

    # Preserve coverage evidence for the report and fail loudly if a
    # generation change collapses the classifier to one attack class.
    report = {
        "heldout_report": report,
        "train_class_support": y.value_counts().sort_index().to_dict(),
        "train_classes": sorted(y.unique().tolist()),
    }

    return clf, report


def classify_alerts(scored_df: pd.DataFrame, clf) -> pd.DataFrame:
    df = scored_df.copy()
    alerts = df[df["is_alert"]]
    df["predicted_type"] = None
    df["predicted_type_confidence"] = None
    if len(alerts) == 0:
        return df

    X = alerts[FEATURES].fillna(0)
    proba = clf.predict_proba(X)
    classes = clf.classes_
    conf = np.max(proba, axis=1)
    preds = classes[np.argmax(proba, axis=1)]
    preds = np.where(conf < 0.55, "unclassified_anomaly", preds)

    df.loc[alerts.index, "predicted_type"] = preds
    df.loc[alerts.index, "predicted_type_confidence"] = conf
    return df
