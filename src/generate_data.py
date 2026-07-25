"""
generate_data.py
Generates synthetic access-log data for the behavioural anomaly detection
problem statement. Produces a per-entity habitual behaviour profile, samples
normal sessions with noise, then injects a documented taxonomy of attack
patterns at a controlled rate.

Schema (per row):
    session_id, entity_id, entity_type, timestamp, source_ip, geo_city,
    geo_lat, geo_lon, resource_accessed, auth_method, auth_success,
    session_duration_sec, command_sequence, device_fingerprint, label,
    anomaly_type, split

`label` / `anomaly_type` are ground truth for training + evaluation only.
At inference these columns are dropped (see pipeline.py).
"""
import json
import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from config import DATA_DIR, SIM_START, TRAIN_DAYS, SENSITIVE_RESOURCES

fake = Faker()
RNG = np.random.default_rng(42)
random.seed(42)
Faker.seed(42)

N_USERS = 100
N_SERVICE_ACCOUNTS = 25
N_EDGE_DEVICES = 25
SIM_DAYS = 30
# Keep attacks rare enough to exercise imbalance while retaining support for
# every family in both temporal splits. The demo-only coverage cases below
# guarantee representation without turning the dataset into a balanced toy.
MIN_INJECTIONS_PER_TYPE = 4
N_COLD_START_ENTITIES = 5

SIM_START_DT = datetime.fromisoformat(SIM_START)
SENSITIVE_LIST = list(SENSITIVE_RESOURCES)

RESOURCE_POOL = [f"/api/resource_{i}" for i in range(40)] + [
    "/admin/config", "/finance/reports", "/hr/records", "/db/customer_table",
    "/scada/plc_1", "/scada/plc_2", "/vpn/gateway", "/file_share/engineering",
]
AUTH_METHODS = ["password", "token", "certificate", "biometric"]
DEVICE_OS = ["Windows11", "Ubuntu22.04", "macOS14", "iOS17", "FirmwareV3.2", "FirmwareV4.0"]

ANOMALY_TYPES = [
    "brute_force", "impossible_travel", "credential_stuffing",
    "lateral_movement", "device_spoofing", "low_and_slow_exfil",
]

CITIES = [
    ("Mumbai", 19.076, 72.877), ("Delhi", 28.613, 77.209),
    ("Bengaluru", 12.972, 77.594), ("London", 51.507, -0.128),
    ("New York", 40.713, -74.006), ("Singapore", 1.352, 103.820),
    ("Frankfurt", 50.110, 8.682), ("Sydney", -33.868, 151.209),
    ("Tokyo", 35.689, 139.692), ("Lagos", 6.524, 3.379),
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def make_entities():
    """Build habitual behaviour profile for every entity."""
    entities = []
    for i in range(N_USERS):
        entities.append(dict(
            entity_id=f"user_{i:03d}", entity_type="user",
            home_city=random.choice(CITIES),
            habitual_hour=RNG.normal(10 if i % 3 else 14, 1.2),
            resources=random.sample(RESOURCE_POOL, k=random.randint(3, 8)),
            auth_method=random.choice(AUTH_METHODS),
            device=random.choice(DEVICE_OS),
            mac=fake.mac_address(),
        ))
    for i in range(N_SERVICE_ACCOUNTS):
        entities.append(dict(
            entity_id=f"svc_{i:03d}", entity_type="service_account",
            home_city=random.choice(CITIES),
            habitual_hour=RNG.normal(3, 0.5),
            resources=random.sample(RESOURCE_POOL, k=random.randint(2, 4)),
            auth_method="certificate",
            device=random.choice(DEVICE_OS),
            mac=fake.mac_address(),
        ))
    for i in range(N_EDGE_DEVICES):
        entities.append(dict(
            entity_id=f"edge_{i:03d}", entity_type="edge_device",
            home_city=random.choice(CITIES),
            habitual_hour=RNG.normal(12, 6),
            resources=random.sample(RESOURCE_POOL, k=random.randint(1, 3)),
            auth_method="token",
            device=random.choice(["FirmwareV3.2", "FirmwareV4.0"]),
            mac=fake.mac_address(),
        ))
    return entities


def rand_ip():
    return fake.ipv4_public()


def gen_command_sequence(resource, n=None):
    n = n or random.randint(1, 4)
    verbs = ["READ", "WRITE", "LIST", "DELETE", "EXEC"]
    return "|".join(f"{random.choice(verbs)}:{resource}" for _ in range(n))


def normal_session(entity, ts):
    city_name, lat, lon = entity["home_city"]
    lat_j, lon_j = lat + RNG.normal(0, 0.05), lon + RNG.normal(0, 0.05)
    resource = random.choice(entity["resources"])
    return dict(
        session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
        entity_type=entity["entity_type"], timestamp=ts,
        source_ip=rand_ip(), geo_city=city_name, geo_lat=lat_j, geo_lon=lon_j,
        resource_accessed=resource, auth_method=entity["auth_method"],
        auth_success=True,
        session_duration_sec=max(5, int(RNG.normal(300, 120))),
        command_sequence=gen_command_sequence(resource),
        device_fingerprint=f"{entity['device']}|{entity['mac']}",
        label="normal", anomaly_type="none",
    )


def gen_normal_data(entities):
    rows = []
    for entity in entities:
        n_sessions = random.randint(SIM_DAYS // 2, SIM_DAYS * 2)
        for _ in range(n_sessions):
            day_offset = random.uniform(0, SIM_DAYS)
            hour = (entity["habitual_hour"] + RNG.normal(0, 1.5)) % 24
            ts = SIM_START_DT + timedelta(days=day_offset, hours=hour)
            rows.append(normal_session(entity, ts))
    return rows


def inject_brute_force(entities, rows):
    entity = random.choice(entities)
    ts0 = SIM_START_DT + timedelta(days=random.uniform(2, SIM_DAYS - 2))
    ip = rand_ip()
    city_name, lat, lon = entity["home_city"]
    for k in range(random.randint(15, 40)):
        ts = ts0 + timedelta(seconds=k * random.uniform(1, 8))
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
            entity_type=entity["entity_type"], timestamp=ts,
            source_ip=ip, geo_city=city_name, geo_lat=lat, geo_lon=lon,
            resource_accessed=random.choice(entity["resources"]),
            auth_method=entity["auth_method"], auth_success=False,
            session_duration_sec=2,
            command_sequence="AUTH_ATTEMPT",
            device_fingerprint=f"{entity['device']}|{entity['mac']}",
            label="anomaly", anomaly_type="brute_force",
        ))


def inject_impossible_travel(entities, rows):
    entity = random.choice(entities)
    ts0 = SIM_START_DT + timedelta(days=random.uniform(2, SIM_DAYS - 2))
    city_a = entity["home_city"]
    city_b = random.choice([c for c in CITIES if c != city_a])
    for city, offset_min in [(city_a, 0), (city_b, random.randint(5, 40))]:
        ts = ts0 + timedelta(minutes=offset_min)
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
            entity_type=entity["entity_type"], timestamp=ts,
            source_ip=rand_ip(), geo_city=city[0], geo_lat=city[1], geo_lon=city[2],
            resource_accessed=random.choice(entity["resources"]),
            auth_method=entity["auth_method"], auth_success=True,
            session_duration_sec=int(RNG.normal(300, 100)),
            command_sequence=gen_command_sequence(random.choice(entity["resources"])),
            device_fingerprint=f"{entity['device']}|{entity['mac']}",
            label="anomaly", anomaly_type="impossible_travel",
        ))


def inject_credential_stuffing(entities, rows):
    ts0 = SIM_START_DT + timedelta(days=random.uniform(2, SIM_DAYS - 2))
    ip = rand_ip()
    targets = random.sample([e for e in entities if e["entity_type"] == "user"], k=random.randint(10, 25))
    for k, entity in enumerate(targets):
        ts = ts0 + timedelta(seconds=k * random.uniform(2, 10))
        city_name, lat, lon = entity["home_city"]
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
            entity_type=entity["entity_type"], timestamp=ts,
            source_ip=ip, geo_city=city_name, geo_lat=lat, geo_lon=lon,
            resource_accessed=random.choice(entity["resources"]),
            auth_method=entity["auth_method"], auth_success=(random.random() < 0.05),
            session_duration_sec=2, command_sequence="AUTH_ATTEMPT",
            device_fingerprint=f"{entity['device']}|{entity['mac']}",
            label="anomaly", anomaly_type="credential_stuffing",
        ))


def inject_lateral_movement(entities, rows):
    entity = random.choice(entities)
    ts0 = SIM_START_DT + timedelta(days=random.uniform(2, SIM_DAYS - 2))
    city_name, lat, lon = entity["home_city"]
    unseen_resources = [r for r in RESOURCE_POOL if r not in entity["resources"]]
    path = random.sample(unseen_resources, k=min(6, len(unseen_resources)))
    for k, res in enumerate(path):
        ts = ts0 + timedelta(minutes=k * random.uniform(1, 3))
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
            entity_type=entity["entity_type"], timestamp=ts,
            source_ip=rand_ip(), geo_city=city_name, geo_lat=lat, geo_lon=lon,
            resource_accessed=res, auth_method=entity["auth_method"], auth_success=True,
            session_duration_sec=int(RNG.normal(200, 60)),
            command_sequence=gen_command_sequence(res, n=random.randint(3, 6)),
            device_fingerprint=f"{entity['device']}|{entity['mac']}",
            label="anomaly", anomaly_type="lateral_movement",
        ))


def inject_device_spoofing(entities, rows):
    entity = random.choice(entities)
    ts = SIM_START_DT + timedelta(days=random.uniform(2, SIM_DAYS - 2))
    city_name, lat, lon = entity["home_city"]
    fake_fp = f"{random.choice(DEVICE_OS)}|{fake.mac_address()}"
    rows.append(dict(
        session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
        entity_type=entity["entity_type"], timestamp=ts,
        source_ip=rand_ip(), geo_city=city_name, geo_lat=lat, geo_lon=lon,
        resource_accessed=random.choice(entity["resources"]),
        auth_method=entity["auth_method"], auth_success=True,
        session_duration_sec=int(RNG.normal(300, 100)),
        command_sequence=gen_command_sequence(random.choice(entity["resources"])),
        device_fingerprint=fake_fp,
        label="anomaly", anomaly_type="device_spoofing",
    ))


def inject_low_and_slow(entities, rows):
    entity = random.choice(entities)
    ts0 = SIM_START_DT + timedelta(days=random.uniform(TRAIN_DAYS - 5, SIM_DAYS - 12))
    city_name, lat, lon = entity["home_city"]
    target = random.choice(SENSITIVE_LIST)
    n_days = random.randint(8, 14)
    for d in range(n_days):
        ts = ts0 + timedelta(days=d, hours=float(RNG.uniform(1, 5)))
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
            entity_type=entity["entity_type"], timestamp=ts,
            source_ip=rand_ip(), geo_city=city_name, geo_lat=lat, geo_lon=lon,
            resource_accessed=target,
            auth_method=entity["auth_method"], auth_success=True,
            session_duration_sec=int(RNG.normal(60, 15)),
            command_sequence=f"READ:{target}|READ:{target}",
            device_fingerprint=f"{entity['device']}|{entity['mac']}",
            label="anomaly", anomaly_type="low_and_slow_exfil",
        ))


def inject_insider_drift(entities, rows):
    """Legitimate slow behaviour change — used for false-positive eval only."""
    entity = random.choice([e for e in entities if e["entity_type"] == "user"])
    ts0 = SIM_START_DT + timedelta(days=15)
    city_name, lat, lon = entity["home_city"]
    new_resources = [r for r in RESOURCE_POOL if r not in entity["resources"]][:3]
    for d, res in enumerate(new_resources):
        for _ in range(3):
            ts = ts0 + timedelta(days=d * 2, hours=float(entity["habitual_hour"]))
            rows.append(dict(
                session_id=str(uuid.uuid4()), entity_id=entity["entity_id"],
                entity_type=entity["entity_type"], timestamp=ts,
                source_ip=rand_ip(), geo_city=city_name, geo_lat=lat, geo_lon=lon,
                resource_accessed=res, auth_method=entity["auth_method"],
                auth_success=True,
                session_duration_sec=int(RNG.normal(300, 80)),
                command_sequence=gen_command_sequence(res),
                device_fingerprint=f"{entity['device']}|{entity['mac']}",
                label="normal", anomaly_type="insider_drift",
            ))


def inject_legitimate_drift(entities, rows):
    """Concept-drift demo: shift login hour after day 15."""
    targets = random.sample(entities[:20], k=min(10, len(entities[:20])))
    for entity in targets:
        for day in range(16, SIM_DAYS):
            hour = (entity["habitual_hour"] + 4) % 24
            ts = SIM_START_DT + timedelta(days=day, hours=float(hour))
            drift_row = normal_session(entity, ts)
            # Keep the legitimate-shift marker so recovery can be measured;
            # this remains label=normal and is never treated as an attack.
            drift_row["anomaly_type"] = "insider_drift"
            rows.append(drift_row)


def inject_test_coverage_cases(entities, rows):
    """Guarantee a small, representative test-window slice for the demo.

    Pure random injection can put every edge-device or rare attack in train,
    making a dashboard filter look broken. These labelled cases keep the
    evaluation reproducible and ensure the analyst console exercises all
    entity types and attack families.
    """
    edges = [e for e in entities if e["entity_type"] == "edge_device"]
    if len(edges) < 6:
        return
    ts0 = SIM_START_DT + timedelta(days=27)

    # Edge-device brute-force burst: deliberately strong, but still realistic.
    e = edges[0]
    city, lat, lon = e["home_city"]
    for k in range(12):
        rows.append(dict(
            session_id=str(uuid.uuid4()), entity_id=e["entity_id"], entity_type=e["entity_type"],
            timestamp=ts0 + timedelta(seconds=k * 5), source_ip="198.51.100.27",
            geo_city=city, geo_lat=lat, geo_lon=lon, resource_accessed=random.choice(e["resources"]),
            auth_method=e["auth_method"], auth_success=False, session_duration_sec=2,
            command_sequence="AUTH_ATTEMPT", device_fingerprint=f"{e['device']}|{e['mac']}",
            label="anomaly", anomaly_type="brute_force"))

    # One representative event per remaining attack family on distinct edge devices.
    e = edges[1]; city, lat, lon = e["home_city"]
    rows.append(dict(session_id=str(uuid.uuid4()), entity_id=e["entity_id"], entity_type=e["entity_type"],
        timestamp=ts0 + timedelta(hours=1), source_ip="198.51.100.28", geo_city=city, geo_lat=lat, geo_lon=lon,
        resource_accessed="/admin/config", auth_method=e["auth_method"], auth_success=True,
        session_duration_sec=40, command_sequence="READ:/admin/config|READ:/admin/config",
        device_fingerprint=f"SpoofedOS|{fake.mac_address()}", label="anomaly", anomaly_type="device_spoofing"))

    e = edges[2]; city, lat, lon = e["home_city"]
    rows.append(dict(session_id=str(uuid.uuid4()), entity_id=e["entity_id"], entity_type=e["entity_type"],
        timestamp=ts0 + timedelta(hours=2), source_ip="198.51.100.29", geo_city=city, geo_lat=lat, geo_lon=lon,
        resource_accessed="/db/customer_table", auth_method=e["auth_method"], auth_success=True,
        session_duration_sec=35, command_sequence="READ:/db/customer_table|READ:/db/customer_table",
        device_fingerprint=f"{e['device']}|{e['mac']}", label="anomaly", anomaly_type="low_and_slow_exfil"))

    e = edges[3]; city, lat, lon = e["home_city"]
    rows.append(dict(session_id=str(uuid.uuid4()), entity_id=e["entity_id"], entity_type=e["entity_type"],
        timestamp=ts0 + timedelta(hours=3), source_ip="198.51.100.30", geo_city=city, geo_lat=lat, geo_lon=lon,
        resource_accessed="/api/resource_39", auth_method=e["auth_method"], auth_success=True,
        session_duration_sec=220, command_sequence="LIST:/api/resource_39|EXEC:/api/resource_39",
        device_fingerprint=f"{e['device']}|{e['mac']}", label="anomaly", anomaly_type="lateral_movement"))

    e = edges[4]; city, lat, lon = e["home_city"]
    far = random.choice([c for c in CITIES if c != e["home_city"]])
    rows.append(dict(session_id=str(uuid.uuid4()), entity_id=e["entity_id"], entity_type=e["entity_type"],
        timestamp=ts0 + timedelta(hours=4), source_ip="198.51.100.31", geo_city=far[0], geo_lat=far[1], geo_lon=far[2],
        resource_accessed=random.choice(e["resources"]), auth_method=e["auth_method"], auth_success=True,
        session_duration_sec=180, command_sequence="READ:/api/resource_1", device_fingerprint=f"{e['device']}|{e['mac']}",
        label="anomaly", anomaly_type="impossible_travel"))


def inject_cold_start_entities(entities, rows):
    """Brand-new entities appearing only in test window (days 25-30)."""
    for i in range(N_COLD_START_ENTITIES):
        entity = dict(
            entity_id=f"new_user_{i:03d}", entity_type="user",
            home_city=random.choice(CITIES),
            habitual_hour=float(RNG.normal(9, 1.0)),
            resources=random.sample(RESOURCE_POOL, k=4),
            auth_method="password",
            device=random.choice(DEVICE_OS),
            mac=fake.mac_address(),
        )
        entities.append(entity)
        for _ in range(random.randint(8, 15)):
            day = random.uniform(TRAIN_DAYS, SIM_DAYS)
            ts = SIM_START_DT + timedelta(days=day, hours=float(entity["habitual_hour"]))
            rows.append(normal_session(entity, ts))


INJECTORS = {
    "brute_force": inject_brute_force,
    "impossible_travel": inject_impossible_travel,
    "credential_stuffing": inject_credential_stuffing,
    "lateral_movement": inject_lateral_movement,
    "device_spoofing": inject_device_spoofing,
    "low_and_slow_exfil": inject_low_and_slow,
}


def build_dataset(include_coverage=True):
    entities = make_entities()
    rows = gen_normal_data(entities)

    for atype in ANOMALY_TYPES:
        for _ in range(MIN_INJECTIONS_PER_TYPE):
            INJECTORS[atype](entities, rows)

    inject_insider_drift(entities, rows)
    inject_legitimate_drift(entities, rows)
    inject_cold_start_entities(entities, rows)
    if include_coverage:
        inject_test_coverage_cases(entities, rows)

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df["session_id"] = df["session_id"].astype(str)

    cutoff = SIM_START_DT + timedelta(days=TRAIN_DAYS)
    df["split"] = np.where(df["timestamp"] < cutoff, "train", "test")

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "entities_meta.json"), "w") as f:
        json.dump([{**e, "home_city": e["home_city"][0]} for e in entities], f, indent=2)
    return df


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv(os.path.join(DATA_DIR, "access_logs.csv"), index=False)
    print(f"Generated {len(df)} rows | anomalies: {(df.label=='anomaly').sum()} "
          f"({(df.label=='anomaly').mean()*100:.2f}%)")
    print(df["anomaly_type"].value_counts())
    print(df["split"].value_counts())
