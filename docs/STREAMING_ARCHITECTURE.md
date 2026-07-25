# Streaming and scalability design

## Online path

`src/stream_server.py` exposes a dependency-free HTTP service:

- `POST /api/score` accepts one access event and returns its risk score;
- `GET /api/alerts` replays queued alerts for the dashboard poller;
- `GET /api/health` reports service health and queue size.

`src/online_scorer.py` scores an event before writing it to state. A SQLite
store keeps a bounded 100-event history per entity, so the online path does
not rebuild the full log or use future events. SQLite is a local reference
state store; production deployment should replace it with a partitioned
key-value store or stream processor state backend.

## Training/inference boundary

`src/pipeline.py` is the offline training and evaluation job. It fits the
Isolation Forest, One-Class SVM, GRU sequence model, and attack classifier.
`src/stream_server.py` never trains models. It performs incremental feature
calculation and explainable online scoring only.

## Scaling strategy

- Partition events by `entity_id` so all stateful events for one entity remain
  ordered on the same worker.
- Shard the state store by the same key; retain a bounded history and expire
  inactive entities with TTL.
- Run multiple stateless HTTP workers behind a load balancer; route each entity
  consistently to its partition.
- Use a durable queue (Kafka, Redpanda, or a cloud equivalent) for retries and
  back-pressure in production.
- Track throughput, p50/p95 latency, and queue lag with
  `python src/benchmark_stream.py [event_count]`.

The included benchmark is a local reference benchmark, not a claim of cluster
capacity. Production capacity must be measured with representative event sizes,
partition counts, persistence settings, and failure/replay scenarios.
