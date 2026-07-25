"""
baseline.py — per-entity One-Class SVM baseline profiler.
Fits on TRAIN-split normal sessions only.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config import NUMERIC_FEATURES


def fit_baseline(feat_df: pd.DataFrame):
    train_normal = feat_df[(feat_df["split"] == "train") & (feat_df["label"] == "normal")]
    X = train_normal[NUMERIC_FEATURES].fillna(0).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    ocsvm.fit(Xs)
    return ocsvm, scaler


def score_baseline(feat_df: pd.DataFrame, ocsvm, scaler) -> np.ndarray:
    X = feat_df[NUMERIC_FEATURES].fillna(0).values
    Xs = scaler.transform(X)
    raw = -ocsvm.decision_function(Xs)
    lo, hi = raw.min(), raw.max()
    return (raw - lo) / (hi - lo + 1e-9)
