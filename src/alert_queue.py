"""Analyst queue policy, deliberately separate from detector scoring."""
import pandas as pd
import numpy as np


def calibrate_threshold(train_scores, budget_fraction: float) -> float:
    """Calibrate a risk cutoff from training scores only.

    The finite test queue still uses exact top-k selection to honor the SOC
    budget; this cutoff is retained for deployment/streaming decisions.
    """
    scores = np.asarray(list(train_scores), dtype=float)
    if scores.size == 0:
        return float("inf")
    return float(np.quantile(scores, 1.0 - budget_fraction))


def select_alerts(scored_df: pd.DataFrame, budget_fraction: float) -> tuple[list, list]:
    """Return (pure_model_indices, policy_queue_indices) for the test split."""
    test = scored_df[scored_df["split"] == "test"]
    n = max(5, int(len(test) * budget_fraction))
    pure = list(test.sort_values("risk_score", ascending=False).index[:n])

    # Queue policy: avoid one repeated burst consuming every analyst slot.
    selected, counts = [], {}
    for idx, row in test.sort_values("risk_score", ascending=False).iterrows():
        eid = row["entity_id"]
        if counts.get(eid, 0) >= 3:
            continue
        selected.append(idx)
        counts[eid] = counts.get(eid, 0) + 1
        if len(selected) >= n:
            break

    for etype in sorted(test["entity_type"].dropna().unique()):
        if any(test.loc[i, "entity_type"] == etype for i in selected):
            continue
        candidates = test[test["entity_type"] == etype].sort_values("risk_score", ascending=False)
        removable = [i for i in selected if test.loc[i, "entity_type"] != etype]
        if len(candidates) and removable:
            drop_i = min(removable, key=lambda i: float(test.loc[i, "risk_score"]))
            selected.remove(drop_i)
            selected.append(candidates.index[0])
    return pure, selected
