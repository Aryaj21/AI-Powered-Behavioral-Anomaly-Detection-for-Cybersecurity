# AI-Powered Behavioural Anomaly Detection for Cybersecurity

An end-to-end hackathon solution that models normal access behaviour for users and devices, detects anomalous activity, classifies likely attack types, and gives analysts explainable risk scores.

The project uses documented synthetic access logs, temporal behavioural features, an Isolation Forest + baseline + GRU sequence ensemble, rule evidence, a class-balanced anomaly classifier, and a static analyst dashboard.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate                 # Windows: venv\Scripts\activate
pip install -r requirements.txt

python3 src/pipeline.py                  # generate, score, classify, explain
python3 dashboard/build_dashboard.py     # build the analyst console
python3 report/fill_report.py            # update report with run metrics
```

Open `outputs/dashboard/index.html` and read `report/report.md`.

PyTorch is optional because the detector has a safe lean-install fallback. To
enable the GRU sequence autoencoder, install `requirements-optional.txt` after
the core requirements.

To exercise the near-real-time polling demo after the pipeline run:

```bash
python3 src/stream_server.py
```

Open <http://localhost:8000>. The browser polls `/api/alerts` and shows a toast
as the server releases each scored alert from the replay queue. For true
one-event-at-a-time inference, POST a raw access event to `/api/score`; the
server updates its SQLite state store only after scoring the event.

Benchmark the online path with:

```bash
python3 src/benchmark_stream.py
```

This reports throughput, p50/p95 event latency, and maximum queue lag.

## Docker

Docker runs the complete workflow and serves the dashboard on port 8000:

```bash
docker build -t behavioural-anomaly .
docker run --rm -p 8000:8000 behavioural-anomaly
```

Open <http://localhost:8000>. If Docker Compose is installed, the equivalent is:

```bash
docker compose up --build
```

The first build may take a few minutes because PyTorch and the scientific Python stack are installed.

## What the pipeline produces

| Component | Location |
|---|---|
| Synthetic generator and attack taxonomy | `src/generate_data.py` |
| Temporal behavioural features and baselines | `src/features.py`, `src/baseline.py` |
| Detection ensemble and risk score | `src/detect.py`, `src/sequence_model.py` |
| Near-real-time polling API | `src/stream_server.py` (`/api/alerts`, `/api/health`) |
| Incremental scorer and persistent state | `src/online_scorer.py` (SQLite) |
| Online load benchmark | `src/benchmark_stream.py` |
| Streaming architecture and scaling plan | `docs/STREAMING_ARCHITECTURE.md` |
| Attack-type classifier | `src/classify.py` |
| Explanations and recommended actions | `src/explain.py` |
| Analyst dashboard | `dashboard/index.html` and `outputs/dashboard/index.html` |
| Methodology and measured results | `report/report.md` |
| Synthetic schema/taxonomy documentation | `docs/DATA_TAXONOMY.md` |

## Requirements addressed

- **Sequential behaviour:** features use only an entity's history before the current event.
- **Class imbalance:** unsupervised detection, class-balanced classification, PR-AUC/ROC-AUC reporting, and a fixed analyst alert budget.
- **Concept drift:** trailing 14-day baselines allow legitimate behaviour to age into normality.
- **Cold start:** sparse entity history is blended with population-level baselines.
- **Explainability:** every alert includes rule evidence, contributing features, a risk decomposition, and a recommended analyst action.
- **Coverage:** users, service accounts, and edge devices are represented in the test data and queue-diversity checks.

## Evaluation

Evaluation is performed on a temporal test split, not a random snapshot. The report records:

- precision, recall, FPR, and balanced accuracy at the fixed review budget;
- PR-AUC and ROC-AUC for the complete risk ranking;
- per-attack recall and burst-deduplicated incident recall;
- anomaly-type classification accuracy and coverage;
- stream-simulation throughput and latency.

The labels are synthetic ground truth. Results demonstrate a controlled prototype and are not claims of production performance on real security logs.

## Smoke tests before submission

```bash
python -m unittest discover -s tests -v
python3 src/pipeline.py
python3 dashboard/build_dashboard.py
python3 report/fill_report.py
```

The tests cover schema, temporal splits, cold-start history safety, all entity types, test-only alerting, and the analyst budget. Manually verify the dashboard filters, expandable explanations, edge-device queue entries, and that report values match `outputs/metrics.json`.

## Troubleshooting

**Dashboard is empty:** run `src/pipeline.py` before `dashboard/build_dashboard.py`, then hard-refresh the browser. `dashboard/index.html` is the zero-install demo; `outputs/dashboard/index.html` is the generated run copy.

**SHAP is unavailable:** the explanation layer falls back to Random Forest feature importance.

**Few examples of an attack type:** increase `MIN_INJECTIONS_PER_TYPE` in `src/generate_data.py`, then rerun the pipeline. Keep the resulting anomaly rate documented in the report.
