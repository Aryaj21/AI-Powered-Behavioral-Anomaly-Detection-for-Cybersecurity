# AI-Powered Behavioural Anomaly Detection for Cybersecurity — Report

*Fill in the italic placeholders after running `python3 src/pipeline.py`. Numbers
below are examples from a sample run — copy your own from `outputs/metrics.json`.*

## 1. Problem Recap

Traditional signature-based security fails against novel or slow, low-and-slow
intrusions. This system instead learns what "normal" access looks like per
entity (user, service account, or edge device) and flags deviations —
classifying *what kind* of anomaly it resembles and explaining *why* it was
flagged.

## 2. Assumptions

- Real intrusion/access-log datasets are scarce, privacy-restricted, or
  shaped differently across domains — so we generate synthetic data with a
  documented schema and injected attack taxonomy (see §3).
- The anomaly-type classifier is trained on synthetic ground-truth labels.
  In a production deployment, this would instead be bootstrapped from a
  smaller set of analyst-confirmed historical incidents; we call this out
  as a limitation, not a hidden assumption.
- "Normal" is defined per-entity relative to that entity's own trailing
  history (14-day window), blended with a population-level baseline for
  entities with limited history (cold start).
- An analyst can realistically review a fixed daily alert budget — we use
  the top ~1% of sessions by risk score, per the evaluation brief.

## 3. Synthetic Data

- **Entities:** *[N] users, [N] service accounts, [N] edge devices*, each
  with a habitual login-hour distribution, home geography, typical resource
  set, auth method, and device fingerprint.
- **Volume:** *[N] sessions generated over 30 simulated days.*
- **Injected attack taxonomy:** brute force, impossible travel, credential
  stuffing (many accounts, one source IP), lateral movement (breadth of
  novel resources touched), device spoofing (fingerprint mismatch), and
  low-and-slow exfiltration (small, off-hours access accumulating over
  days). An "insider drift" edge case (legitimate but gradually expanding
  behaviour) is generated implicitly as part of natural session variance,
  used to sanity-check the false-positive rate rather than as a labelled
  attack.
- **Ground truth (`label`, `anomaly_type`) is retained only for training the
  classifier and for evaluation — dropped at inference time.**

## 4. System Design

```
generate_data.py → features.py → detect.py → classify.py → explain.py → outputs/
```

- **Baseline profiling (cold start + concept drift):** per-entity statistics
  (login-hour mean/std, resource set, device fingerprints) are computed over
  a *trailing 14-day window*, not all-time — so legitimate behaviour change
  ages out of the baseline instead of being permanently flagged. Entities
  with fewer than 5 historical sessions have their baseline blended with an
  entity-type-level population baseline, so a brand-new user/device is
  still scored sensibly instead of on an empty history.
- **Detection:** an ensemble combines IsolationForest (25%), One-Class SVM
  baseline deviation (20%), a GRU sequence-autoencoder reconstruction score
  (25%), and interpretable behavioural rules (30%). It scores temporal,
  per-entity features including time-of-day deviation, geo-velocity, resource
  novelty, device mismatch, failed-auth rate, session duration, IP fan-out,
  sensitive-resource access, off-hours activity, and command-pattern entropy.
  Rules retain a human-readable reason independent of model internals.
- **Classification:** a class-balanced RandomForest predicts which attack
  category each *alerted* session most resembles.
- **Explainability:** each alert carries (a) the rule flags that fired and
  (b) the top SHAP-attributed features behind the classifier's prediction,
  merged into one explanation string an analyst can read without ML
  background.

## 5. Results

*(copy from `outputs/metrics.json`)*

| Metric | Value |
|---|---|
| Sessions analyzed | *[n_sessions]* |
| True anomalies (synthetic) | *[n_true_anomalies] ([anomaly_rate_pct]%)* |
| Alert budget | *[alert_budget_pct]% ([n_alerts] alerts)* |
| Precision @ budget | *[precision_at_budget]* |
| Recall @ budget | *[recall_at_budget]* |
| PR-AUC (test risk ranking) | *[pr_auc]* |
| ROC-AUC (test risk ranking) | *[roc_auc]* |
| Balanced accuracy @ budget | *[balanced_accuracy_at_budget]* |
| Incident recall @ budget (burst-deduplicated) | *[incident_recall_at_budget]* |
| Anomaly-type classification accuracy | *[anomaly_type_classification_accuracy]* |
| Classification coverage (caught / all test anomalies) | *[anomaly_type_classification_coverage]* |
| Cold-start alerts correctly surfaced | *[cold_start_alerts]* |

**How to read these results:** precision is measured only on the temporal test
window at a fixed ~1% analyst budget. Recall and classification coverage are
also shown, because perfect precision at a small alert budget does *not* mean
the system catches every attack. Results are on self-generated data and should
be presented as a controlled validation, not as a production-performance claim.

## 6. Handling the Four Hard Requirements

1. **Sequential/behavioural data, not static snapshots** — every feature is
   computed from an entity's rolling history at the time of the session
   (no future leakage), not a one-off snapshot.
2. **Extreme class imbalance** — IsolationForest is unsupervised and
   doesn't need balanced classes for detection; the classifier uses
   `class_weight="balanced"` for the (much smaller) alert-classification
   step.
3. **Concept drift** — trailing-window baselines (see §4) let legitimate
   behaviour change absorb into the "normal" baseline over ~2 weeks instead
   of staying flagged forever.
4. **Cold start** — new entities blend their (sparse) individual baseline
   with a population baseline weighted by how much history they've
   accumulated; `is_cold_start` is surfaced per alert in the dashboard.

## 7. Known Limitations & Future Work

- Classifier is trained on synthetic labels; production use needs a
  bootstrapping strategy from real analyst-confirmed incidents.
- The GRU autoencoder is a compact proof of sequence awareness, not a
  production-grade sequence architecture. It should be compared against
  stronger temporal baselines and trained/evaluated on real incident data.
- Rule thresholds (e.g. geo-velocity > 900 km/h) are hand-set; a
  production system would calibrate these against real traffic
  distributions.
- No live-streaming ingestion is implemented — the pipeline runs in batch
  over a static log file; the same feature/scoring logic could run
  incrementally per event.

## 8. Deliverables Checklist

- [x] Synthetic data generator with documented schema and attack taxonomy
- [x] Baseline profiling model
- [x] Detection model (sequence-aware via rolling-window features)
- [x] Anomaly classification (attack-type prediction)
- [x] Explainability layer (rule flags + SHAP)
- [x] Analyst-facing dashboard
- [x] This report
