# AI-Powered Behavioural Anomaly Detection for Cybersecurity — Prototype Report

> **Prototype & Scope Disclaimer**  
> 1. **Synthetic Benchmark:** The evaluation data is synthetic with controlled ground-truth attack labels.  
> 2. **Batch & Simulation Architecture:** Offline pipeline processes static logs; near-real-time streaming is executed via an incremental simulation and local SQLite/HTTP state server (`OnlineScorer`), not a distributed stream engine.  
> 3. **Conditional Metrics:** Anomaly-type classification metrics (Accuracy, Macro-F1) apply **only to caught alerts**, and are reported separately from end-to-end detection recall and classification coverage.  
> 4. **SOC Analyst Budget:** All precision/alert metrics are tied to the synthetic benchmark budget (~1% test events).  
> 5. **Validation Status:** This system is a controlled validation prototype demonstrating algorithmic design, not empirical proof of real-world operational performance.

---

## 1. Problem Recap

Traditional signature-based security fails against novel or low-and-slow intrusions. This system learns what "normal" access looks like per entity (user, service account, edge device) and flags deviations — classifying *what kind* of anomaly it resembles and explaining *why* it was flagged.

---

## 2. System Architecture & Component Mapping

The pipeline separates offline model training from incremental inference serving:

```
[Offline Batch Training Pipeline]
generate_data.py → features.py → detect.py (saves models.joblib) → classify.py → explain.py → eval.py

[Incremental Inference Serving Path]
Event Bus / HTTP → online_scorer.py (loads models.joblib + SQLiteStateStore) → stream_server.py / Analyst Dashboard
```

### Component 1: Problem Statement Requirement Mapping

| Problem Requirement | Component Implementation File | Design Mechanism & Logic |
|---|---|---|
| **1. Sequential / Behavioural Data** | `src/features.py` | Features computed causally from rolling entity history before event timestamp (no future leakage). |
| **2. Class Imbalance** | `src/detect.py`, `src/classify.py` | Unsupervised detector ensemble (IsolationForest, OCSVM, Sequence GRU); RandomForest classifier with `class_weight="balanced"`. |
| **3. Concept Drift** | `src/features.py`, `src/detect.py` | Trailing 14-day window for entity stats + exponential decay halflife on population stats; legitimate shift absorbs into baseline over ~2 weeks. |
| **4. Cold-Start Handling** | `src/features.py` | Entities with < 5 sessions blend individual baseline with weighted entity-type population baseline; `is_cold_start` flagged on alerts. |
| **5. SOC Analyst Alert Budget** | `src/detect.py`, `src/alert_queue.py` | Deployment cutoff calibrated on training data at ~1% budget; queue policy enforces entity caps & diversity. |
| **6. Explainability & Triage** | `src/explain.py` | Merges human-readable rule flags with SHAP feature attributions into concise 4-point rubric triage summaries. |

---

## 3. Synthetic Benchmark & Experimental Setup

- **Entities:** *[N] users, [N] service accounts, [N] edge devices*, each with habitual login-hour distributions, home geography, typical resource sets, auth methods, and device fingerprints.
- **Volume:** *[N] sessions generated over 30 simulated days.*
- **Attack Taxonomy:** Brute force, impossible travel, credential stuffing, lateral movement, device spoofing, and low-and-slow exfiltration. "Insider drift" is generated as natural variance for FP sanity-checking.
- **Evaluation Integrity:** Baseline statistics and entity histories update strictly sequentially with past events. Pure detector output (`model_is_alert`) is evaluated separately from analyst queue policy (`is_alert`). Ground truth (`label`, `anomaly_type`) is dropped at inference.

---

## 4. Benchmark Evaluation & SOC Metrics

### Summary Results (*outputs/metrics.json*)

| Metric Name | Value | Metric Scope & Interpretation |
|---|---|---|
| Sessions analyzed | *[n_sessions]* | Total benchmark volume across 30 days. |
| True anomalies (synthetic) | *[n_true_anomalies] ([anomaly_rate_pct]%)* | Ground-truth injected attack count. |
| Analyst Alert Budget | *[alert_budget_pct]% ([n_alerts] alerts)* | Operating point for temporal test set evaluation (~1%). |
| Precision @ Budget | *[precision_at_budget]* | Fraction of queued analyst alerts that are true anomalies. |
| Recall @ Budget | *[recall_at_budget]* | Fraction of all test anomalies caught in analyst queue. |
| Pure Model Precision @ Budget | *[model_precision_at_budget]* | Detector precision before queue diversity policy. |
| Pure Model Recall @ Budget | *[model_recall_at_budget]* | Detector recall before queue diversity policy. |
| Pure Model FPR @ Budget | *[model_fpr_at_budget]* | False positive rate of detector before queue policy. |
| False Positives / 1,000 Events | *[false_positives_per_1000_events]* | Standardized SOC workload false positive metric. |
| Analyst Alerts per Day | *[analyst_alerts_per_day]* | Expected daily alert queue volume for SOC analysts. |
| PR-AUC (Test Risk Ranking) | *[pr_auc]* | Area under Precision-Recall curve across all thresholds. |
| ROC-AUC (Test Risk Ranking) | *[roc_auc]* | Area under ROC curve across all thresholds. |
| Balanced Accuracy @ Budget | *[balanced_accuracy_at_budget]* | Average of True Positive Rate and True Negative Rate. |
| Calibrated Deployment Threshold | *[calibrated_threshold]* | Risk cutoff calibrated on training split. |
| Cold-Start False-Positive Rate | *[cold_start_false_positive_rate]* | False positive rate on normal events for entities with history < 5. |
| Drift Recovery Time (Hours) | *[drift_recovery_time_hours]* | Mean time for legitimate behavior shift to re-absorb into baseline. |
| Incident Recall @ Budget | *[incident_recall_at_budget]* | Recall evaluated at deduplicated attack incident level (15-min burst window). |
| **Classification Coverage** | **[anomaly_type_classification_coverage]** | **Fraction of total test anomalies that reached the classifier.** |
| Classification Accuracy (Conditional) | *[anomaly_type_classification_accuracy]* | Attack-type accuracy **conditional on caught alerts only**. |
| Classification Macro-F1 (Conditional) | *[anomaly_type_classification_macro_f1]* | Attack-type Macro-F1 **conditional on caught alerts only**. |
| Cold-Start Alerts Surfaced | *[cold_start_alerts]* | Number of alerts generated during cold-start warm-up. |

### Baseline Comparison at Same Analyst Budget

| Detector Model | Precision | Recall | FPR | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Isolation Forest Only | *[if_precision]* | *[if_recall]* | *[if_fpr]* | *[if_pr_auc]* | *[if_roc_auc]* |
| Behavioural Rules Only | *[rules_precision]* | *[rules_recall]* | *[rules_fpr]* | *[rules_pr_auc]* | *[rules_roc_auc]* |
| **Full Ensemble (IF + OCSVM + Seq + Rules)** | **[ensemble_precision]** | **[ensemble_recall]** | **[ensemble_fpr]** | **[ensemble_pr_auc]** | **[ensemble_roc_auc]** |

---

## 5. Metrics Taxonomy & Interpretation Guide

| Metric Category | Metric Definitions | Operational Context |
|---|---|---|
| **Detection Metrics** | **Precision, Recall, PR-AUC, ROC-AUC** | Measures detector ability to rank anomalous sessions above normal traffic. |
| **SOC Workload Metrics** | **FP / 1,000 events, Alerts/Day** | Quantifies operational analyst fatigue and queue volume. |
| **Conditional Classification** | **Type Accuracy, Macro-F1** | Evaluates attack-type categorization **only on caught alerts**. High conditional accuracy does not imply high overall recall. |
| **Incident Recall** | **Burst-Deduplicated Incident Recall** | Grouping consecutive attacks within 15 minutes into single incidents to avoid overcounting burst attempts. |

---

## 6. Known Limitations & Future Work

| Area | Current Prototype Limitation | Future Production Work Required |
|---|---|---|
| **Dataset & Ground Truth** | Labels generated synthetically; fixed attack taxonomy. | Bootstrap classifier from analyst-confirmed SIEM/EDR historical incident tickets. |
| **Streaming Ingestion** | In-process simulation & SQLite single-worker state store. | Deploy stateful stream processing engine (e.g. Apache Flink, Kafka Streams, Redis state store). |
| **Rule Thresholds** | Static heuristic rule cutoffs (e.g. geo-velocity > 900 km/h). | Dynamic quantiles fit on historical population telemetry per entity segment. |
| **Sequence Model** | Lightweight PyTorch GRU autoencoder on command strings. | Scale to transformer-based sequence model pre-trained on multi-event audit log streams. |

---

## 7. SOC Production Deployment Checklist

- [x] Causal feature computation without future/test leakage.
- [x] Separation of pure detector scoring from analyst queue policy.
- [x] Model persistence (`models.joblib`) for offline training and online serving.
- [x] Calibrated deployment threshold set on training split.
- [ ] Connect ingestion pipeline to Kafka/Kinesis log stream.
- [ ] Deploy distributed state store (Redis/DynamoDB) for per-entity rolling window features.
- [ ] Integrate SOC ticketing API (ServiceNow/Jira) for alert dispatch and feedback capture.
- [ ] Implement automated retraining pipeline triggered by concept drift thresholds.

---

## 8. Deliverables Checklist

- [x] Synthetic data generator with documented schema and attack taxonomy
- [x] Baseline profiling model & causal feature pipeline
- [x] Ensemble detector with persisted artifacts (`models.joblib`)
- [x] Anomaly classification & SHAP explainability layer
- [x] Incremental online scorer & analyst polling server
- [x] Analyst dashboard with real-time alert queue
- [x] Comprehensive prototype report & metric documentation
