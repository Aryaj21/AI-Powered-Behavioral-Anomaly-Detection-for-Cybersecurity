# AI-Powered Behavioural Anomaly Detection for Cybersecurity

An end-to-end hackathon solution that models normal access behaviour for users and devices, detects anomalous activity, classifies likely attack types, and gives analysts explainable risk scores.

📄 **Full Technical Report:** [report/report.md](report/report.md)

---

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate                 # Windows: venv\Scripts\activate
pip install -r requirements.txt

python3 src/pipeline.py                  # generate, score, classify, explain, report
python3 dashboard/build_dashboard.py     # build the analyst console
```

Open `outputs/dashboard/index.html` and read [report/report.md](report/report.md).

PyTorch is optional because the detector has a safe lean-install fallback. To enable the GRU sequence autoencoder, install `requirements-optional.txt` after core requirements.

To exercise the near-real-time polling demo after the pipeline run:

```bash
python3 src/stream_server.py
```

Open <http://localhost:8000>. The browser polls `/api/alerts` and shows a toast as the server releases each scored alert from the replay queue. For true one-event-at-a-time inference, POST a raw access event to `/api/score`; the server updates its SQLite state store only after scoring the event.

Benchmark the online path with:

```bash
python3 src/benchmark_stream.py 100
```

---

## Evaluation & Measured Benchmark Metrics

All metrics below are evaluated on a clean **temporal holdout test split** (1,546 sessions) without future data leakage:

### Primary Detection Performance

| Metric Name | Value | Operational Definition & Scope |
|---|---:|---|
| **PR-AUC (Test Risk Ranking)** | **0.9017** | Area under Precision-Recall curve across all risk cutoffs. |
| **ROC-AUC (Test Risk Ranking)** | **0.9839** | Area under Receiver Operating Characteristic curve. |
| **Analyst Alert Budget** | **0.97%** | Fixed review budget operating point (~15 alerts on test set). |
| **Precision @ Budget** | **0.9333** | Fraction of analyst-queued alerts (`is_alert`) that are true attacks. |
| **Recall @ Budget** | **0.1061** | Fraction of total test anomalies caught in analyst queue. |
| **Pure Model Precision @ Budget** | **1.0000** | Detector precision before queue diversity & entity-cap policies. |
| **Pure Model Recall @ Budget** | **0.1136** | Detector recall before queue diversity & entity-cap policies. |
| **Pure Model FPR @ Budget** | **0.0000** | Pure detector false positive rate on test normals. |
| **Balanced Accuracy @ Budget** | **0.5527** | Unweighted average of True Positive Rate and True Negative Rate. |
| **Calibrated Deployment Cutoff** | **0.5675** | Risk threshold calibrated on training split. |

### SOC Workload & Operational Metrics

| Metric Name | Value | Description |
|---|---:|---|
| **False Positives / 1,000 Events** | **0.00** | Standardized SOC workload false positive rate. |
| **Analyst Alerts / Day** | **2.18** | Expected daily alert queue volume for SOC analysts. |
| **Incident Recall @ Budget** | **0.1449** | Burst-deduplicated recall (15-minute attack incident window). |
| **Cold-Start False Positive Rate** | **0.0000** | FP rate on normal events for entities with < 5 historical sessions. |
| **Drift Recovery Time** | **0.00 hrs** | Mean time for legitimate behavior shift to absorb into baseline. |
| **Explanation Quality Rubric** | **4.0 / 4** | 100% coverage of rule evidence, model evidence, action, & concise text. |

### Classification & Anomaly Type Coverage

> [!NOTE]
> Classification accuracy and macro-F1 are **conditional metrics** evaluated strictly on caught alerts. Classification coverage is reported separately to prevent over-estimating end-to-end performance.

| Metric Name | Value | Description |
|---|---:|---|
| **Classification Coverage** | **0.1061** | Fraction of total test anomalies reaching the classifier. |
| **Classification Accuracy (Conditional)** | **1.0000** | Attack-type accuracy on caught alerts. |
| **Classification Macro-F1 (Conditional)** | **0.5000** | Unweighted macro-F1 across attack classes on caught alerts. |

#### Per-Attack Recall Breakdown (@ Budget)
- **Brute Force Recall:** `0.0923` (65 test anomalies)
- **Credential Stuffing Recall:** `0.1818` (44 test anomalies)
- **Device Spoofing Recall:** `0.0000` (1 test anomaly)
- **Low-and-Slow Exfiltration Recall:** `0.0000` (22 test anomalies)

---

### Same-Budget Baseline Comparison

| Detector Model | Precision @ Budget | Recall @ Budget | FPR @ Budget | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Isolation Forest Only** | 1.0000 | 0.1136 | 0.0000 | 0.8963 | 0.9814 |
| **Behavioural Rules Only** | 1.0000 | 0.1136 | 0.0000 | 0.7923 | 0.9081 |
| **Full Ensemble (IF + OCSVM + Seq + Rules)** | **1.0000** | **0.1136** | **0.0000** | **0.9017** | **0.9839** |

---

## Docker Support

Docker runs the complete workflow and serves the dashboard on port 8000:

```bash
docker build -t behavioural-anomaly .
docker run --rm -p 8000:8000 behavioural-anomaly
```

Open <http://localhost:8000>. Or with Docker Compose:

```bash
docker compose up --build
```

---

## Pipeline Deliverables

| Component | Location |
|---|---|
| Synthetic generator and attack taxonomy | `src/generate_data.py` |
| Temporal behavioural features and baselines | `src/features.py`, `src/baseline.py` |
| Detection ensemble and model persistence | `src/detect.py` (`outputs/models.joblib`) |
| Near-real-time polling API | `src/stream_server.py` (`/api/alerts`, `/api/health`) |
| Incremental scorer and persistent state | `src/online_scorer.py` (SQLite) |
| Online load benchmark | `src/benchmark_stream.py` |
| Attack-type classifier | `src/classify.py` |
| Explanations and recommended actions | `src/explain.py` |
| Analyst dashboard | `dashboard/index.html` and `outputs/dashboard/index.html` |
| Full Methodology & Detailed Prototype Report | [report/report.md](report/report.md) |
| Synthetic schema/taxonomy documentation | `docs/DATA_TAXONOMY.md` |
| Streaming architecture and scaling plan | `docs/STREAMING_ARCHITECTURE.md` |

---

## Core Requirements Addressed

- **Sequential behaviour:** features use only an entity's history before the current event (no future leakage).
- **Class imbalance:** unsupervised detection, class-balanced classification, PR-AUC/ROC-AUC reporting, and a fixed analyst alert budget.
- **Concept drift:** trailing 14-day baselines allow legitimate behaviour to age into normality.
- **Cold start:** sparse entity history is blended with population-level baselines.
- **Explainability:** every alert includes rule evidence, SHAP feature attributions, a risk decomposition, and a recommended analyst action.
- **Coverage:** users, service accounts, and edge devices are represented in the test data and queue-diversity checks.

---

## Smoke Tests

```bash
python -m unittest discover -s tests -v
python3 src/pipeline.py
```
