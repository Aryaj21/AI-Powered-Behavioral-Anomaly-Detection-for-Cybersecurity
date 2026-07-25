# Synthetic Access-Log Taxonomy

## Schema

| Field | Description |
|---|---|
| entity_id | user_id, svc_*, or edge_* |
| entity_type | user \| service_account \| edge_device |
| timestamp | session time |
| source_ip / geo_* | origin |
| resource_accessed | target path |
| auth_method | password \| token \| certificate \| biometric |
| session_duration_sec | connection length |
| command_sequence | ordered actions (READ\|WRITE\|...) |
| device_fingerprint | OS\|MAC |
| label | normal \| anomaly (eval only) |
| anomaly_type | attack category (eval only) |
| split | train \| test (temporal) |

## Attack Taxonomy

| Type | Signal |
|---|---|
| brute_force | 15-40 failed auths from one IP in minutes |
| impossible_travel | same entity, distant cities in <40 min |
| credential_stuffing | many entities, one IP, high failure rate |
| lateral_movement | rapid access to unseen resources |
| device_spoofing | fingerprint mismatch |
| low_and_slow_exfil | gradual off-hours reads of sensitive paths |
| insider_drift | legitimate gradual expansion (label=normal, edge case) |

## Behavioral Assumptions

- Each entity has a habitual login hour, home geography, typical resource set, auth method, and device fingerprint.
- Normal sessions sample from these profiles with Gaussian noise.
- Attacks are injected at a controlled rate with documented ground-truth labels.
- Train/test split is temporal: days 1-24 train, days 25-30 test.
