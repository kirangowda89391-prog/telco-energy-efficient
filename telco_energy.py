
"""
ENERGY-EFFICIENT TELCO NETWORK MANAGEMENT
AI/ML + SNMP + Prometheus

Default mode: simulated telecom network.
Optional mode: SNMP v2c monitoring of configured devices.

This is an academic prototype. Sleep scheduling is simulated;
it does not switch off physical telecom equipment.
"""

import os
import time
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from prometheus_client import (
    start_http_server,
    Gauge,
    Counter
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

NUM_STATIONS = 5
HOURS = 24

# simulation or snmp
MODE = os.getenv("TELCO_MODE", "simulation").lower()

# Comma-separated IP addresses for SNMP mode
SNMP_TARGETS = [
    item.strip()
    for item in os.getenv("SNMP_TARGETS", "").split(",")
    if item.strip()
]

SNMP_COMMUNITY = os.getenv("SNMP_COMMUNITY", "public")
SNMP_INTERFACE = os.getenv("SNMP_INTERFACE", "1")

# Demo delay: each sample represents one simulated hour.
SAMPLE_DELAY = float(os.getenv("TELCO_SAMPLE_DELAY", "2"))

# Scheduling thresholds
LOW_TRAFFIC_THRESHOLD = 0.25
SLEEP_POWER_FACTOR = 0.20
MAX_SLEEP_FRACTION = 0.40

np.random.seed(42)

if MODE not in ("simulation", "snmp"):
    raise ValueError("TELCO_MODE must be simulation or snmp")

if MODE == "snmp" and not SNMP_TARGETS:
    raise ValueError(
        "Set SNMP_TARGETS to comma-separated device IP addresses."
    )

if MODE == "snmp":
    NUM_STATIONS = len(SNMP_TARGETS)

station_names = [
    f"BS_{i + 1}" for i in range(NUM_STATIONS)
]

print("\n" + "=" * 60)
print(" ENERGY-EFFICIENT TELCO NETWORK MANAGEMENT")
print(" AI/ML BASE-STATION ENERGY OPTIMIZATION")
print("=" * 60)

# --------------------------------------------------
# 2. PROMETHEUS METRICS
# --------------------------------------------------

station_traffic = Gauge(
    "telco_station_traffic_utilization",
    "Estimated network traffic utilization",
    ["station"]
)

station_power = Gauge(
    "telco_station_power_watts",
    "Estimated base-station power consumption in watts",
    ["station"]
)

station_status = Gauge(
    "telco_station_status",
    "1 means active and 0 means simulated sleep mode",
    ["station"]
)

total_energy = Gauge(
    "telco_total_energy_kwh",
    "Cumulative normal energy consumption"
)

optimized_energy = Gauge(
    "telco_optimized_energy_kwh",
    "Cumulative optimized energy consumption"
)

energy_saving = Gauge(
    "telco_energy_saving_percent",
    "Energy saving percentage"
)

sleep_counter = Counter(
    "telco_sleep_decisions_total",
    "Total simulated base-station sleep decisions"
)

# --------------------------------------------------
# 3. GENERATE TRAINING DATA
# --------------------------------------------------

def generate_training_data():
    rows = []

    for day in range(30):
        for hour in range(24):
            for station in range(NUM_STATIONS):

                daily_pattern = (
                    0.40
                    + 0.35 * np.sin(
                        (hour - 7) * np.pi / 12
                    )
                )

                traffic = np.clip(
                    daily_pattern
                    + np.random.normal(0, 0.10)
                    + station * 0.015,
                    0.02,
                    1.0
                )

                users = int(traffic * 500)
                temperature = 30 + traffic * 15
                power = 120 + traffic * 100

                # Training label: low-traffic condition
                low_traffic = int(
                    traffic < LOW_TRAFFIC_THRESHOLD
                )

                rows.append([
                    hour,
                    station,
                    traffic,
                    users,
                    temperature,
                    power,
                    low_traffic
                ])

    return pd.DataFrame(
        rows,
        columns=[
            "hour",
            "station",
            "traffic",
            "users",
            "temperature",
            "power",
            "low_traffic"
        ]
    )


training_df = generate_training_data()

features = [
    "hour",
    "station",
    "traffic",
    "users",
    "temperature",
    "power"
]

X = training_df[features]
y = training_df["low_traffic"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

print(f"\nAI/ML Model Accuracy: {accuracy * 100:.2f}%")

# --------------------------------------------------
# 4. SIMULATED NETWORK MONITORING
# --------------------------------------------------

def simulate_station(hour, station):

    daily_pattern = (
        0.40
        + 0.35 * np.sin(
            (hour - 7) * np.pi / 12
        )
    )

    traffic = np.clip(
        daily_pattern
        + station * 0.015
        + np.random.normal(0, 0.08),
        0.02,
        1.0
    )

    users = int(traffic * 500)
    temperature = 30 + traffic * 15
    power = 120 + traffic * 100

    return {
        "traffic": float(traffic),
        "users": users,
        "temperature": float(temperature),
        "power": float(power)
    }


# --------------------------------------------------
# 5. SNMP MONITORING
# --------------------------------------------------

def snmp_get(host, oid):

    command = [
        "snmpget",
        "-v2c",
        "-c", SNMP_COMMUNITY,
        "-t", "2",
        "-r", "1",
        "-Oqv",
        host,
        oid
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=5
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip() or "SNMP request failed"
        )

    value = result.stdout.strip().split()[-1]

    return int(value)


def snmp_read_counters(host):

    interface = SNMP_INTERFACE

    # Standard IF-MIB 64-bit interface counters
    in_oid = (
        "1.3.6.1.2.1.31.1.1.1.6."
        + interface
    )

    out_oid = (
        "1.3.6.1.2.1.31.1.1.1.10."
        + interface
    )

    incoming = snmp_get(host, in_oid)
    outgoing = snmp_get(host, out_oid)

    return incoming, outgoing


def read_snmp_station(host, previous, elapsed):

    incoming, outgoing = snmp_read_counters(host)

    if previous is None:
        return {
            "traffic": 0.10,
            "users": 50,
            "temperature": 35.0,
            "power": 140.0
        }, (incoming, outgoing)

    old_in, old_out = previous

    # Counter reset or device restart: avoid negative rates.
    if incoming < old_in or outgoing < old_out:
        delta = 0
    else:
        delta = (
            incoming - old_in
            + outgoing - old_out
        )

    # Convert bytes per second to utilization.
    # Assumed interface capacity: 100 Mbps.
    bits_per_second = (delta * 8) / elapsed

    traffic = np.clip(
        bits_per_second / 100_000_000,
        0.0,
        1.0
    )

    users = int(traffic * 500)

    # Estimated power model; not a physical power reading.
    power = 120 + traffic * 100

    return {
        "traffic": float(traffic),
        "users": users,
        "temperature": 35.0,
        "power": float(power)
    }, (incoming, outgoing)


# --------------------------------------------------
# 6. AI-BASED ENERGY SCHEDULING
# --------------------------------------------------

def schedule_stations(records, hour):

    frame = pd.DataFrame(records)

    probabilities = model.predict_proba(
        frame[features]
    )

    low_class_index = list(
        model.classes_
    ).index(1)

    frame["low_probability"] = probabilities[
        :, low_class_index
    ]

    # Initially all stations are active.
    frame["status"] = "ON"

    # Keep the busiest station active to preserve coverage.
    anchor_index = frame["traffic"].idxmax()

    sleep_candidates = frame[
        (frame["low_probability"] >= 0.75)
        & (frame["traffic"] < LOW_TRAFFIC_THRESHOLD)
    ].sort_values(
        "low_probability",
        ascending=False
    )

    max_sleep = int(
        NUM_STATIONS * MAX_SLEEP_FRACTION
    )

    sleep_count = 0

    for index in sleep_candidates.index:

        if index == anchor_index:
            continue

        if sleep_count >= max_sleep:
            break

        frame.loc[index, "status"] = "SLEEP"
        sleep_count += 1

    return frame


# --------------------------------------------------
# 7. LIVE MONITORING AND OPTIMIZATION
# --------------------------------------------------

def main():

    print("\nStarting Prometheus metrics server...")
    start_http_server(8000)

    print("Metrics endpoint: http://localhost:8000/metrics")
    print(f"Monitoring mode: {MODE.upper()}")

    history = []
    previous_counters = [None] * NUM_STATIONS

    previous_time = time.monotonic()

    for hour in range(HOURS):

        records = []

        # Read data from simulation or SNMP.
        for station in range(NUM_STATIONS):

            if MODE == "simulation":

                data = simulate_station(
                    hour,
                    station
                )

            else:

                current_time = time.monotonic()
                elapsed = max(
                    current_time - previous_time,
                    1
                )

                data, previous_counters[station] = (
                    read_snmp_station(
                        SNMP_TARGETS[station],
                        previous_counters[station],
                        elapsed
                    )
                )

            records.append({
                "hour": hour,
                "station": station,
                "traffic": data["traffic"],
                "users": data["users"],
                "temperature": data["temperature"],
                "power": data["power"]
            })

        previous_time = time.monotonic()

        # AI/ML scheduling
        result = schedule_stations(
            records,
            hour
        )

        # Calculate energy for one represented hour.
        normal_hour_energy = result["power"].sum() / 1000

        result["optimized_power"] = np.where(
            result["status"] == "SLEEP",
            result["power"] * SLEEP_POWER_FACTOR,
            result["power"]
        )

        optimized_hour_energy = (
            result["optimized_power"].sum() / 1000
        )

        # Update Prometheus station metrics.
        for _, row in result.iterrows():

            name = station_names[int(row["station"])]

            station_traffic.labels(
                station=name
            ).set(row["traffic"])

            station_power.labels(
                station=name
            ).set(row["optimized_power"])

            station_status.labels(
                station=name
            ).set(
                1 if row["status"] == "ON" else 0
            )

            if row["status"] == "SLEEP":
                sleep_counter.inc()

        history.append({
            "hour": hour,
            "normal_energy": normal_hour_energy,
            "optimized_energy": optimized_hour_energy,
            "sleep_stations": int(
                (result["status"] == "SLEEP").sum()
            )
        })

        normal_total = sum(
            item["normal_energy"] for item in history
        )

        optimized_total = sum(
            item["optimized_energy"] for item in history
        )

        saved = normal_total - optimized_total

        saving_percent = (
            saved / normal_total * 100
            if normal_total > 0 else 0
        )

        total_energy.set(normal_total)
        optimized_energy.set(optimized_total)
        energy_saving.set(saving_percent)

        print(
            f"Hour {hour:02d} | "
            f"Active: {(result['status'] == 'ON').sum()} | "
            f"Sleep: {(result['status'] == 'SLEEP').sum()} | "
            f"Energy saved: {saving_percent:.2f}%"
        )

        # Save detailed station data.
        result.to_csv(
            "telco_station_results.csv",
            mode="w" if hour == 0 else "a",
            header=(hour == 0),
            index=False
        )

        time.sleep(SAMPLE_DELAY)

    # --------------------------------------------------
    # 8. FINAL RESULTS
    # --------------------------------------------------

    history_df = pd.DataFrame(history)

    normal_total = history_df[
        "normal_energy"
    ].sum()

    optimized_total = history_df[
        "optimized_energy"
    ].sum()

    saved = normal_total - optimized_total

    saving_percent = (
        saved / normal_total * 100
        if normal_total > 0 else 0
    )

    print("\n" + "=" * 55)
    print("FINAL ENERGY OPTIMIZATION RESULTS")
    print("=" * 55)

    print(f"Monitoring hours: {HOURS}")
    print(f"Base stations: {NUM_STATIONS}")
    print(f"AI/ML accuracy: {accuracy * 100:.2f}%")
    print(f"Normal energy: {normal_total:.3f} kWh")
    print(f"Optimized energy: {optimized_total:.3f} kWh")
    print(f"Energy saved: {saved:.3f} kWh")
    print(f"Energy saving: {saving_percent:.2f}%")

    print("\nPrometheus metrics:")
    print("http://localhost:8000/metrics")

    # --------------------------------------------------
    # 9. SAVE FINAL GRAPH
    # --------------------------------------------------

    plt.figure(figsize=(12, 6))

    plt.plot(
        history_df["hour"],
        history_df["normal_energy"],
        marker="o",
        label="Normal Energy"
    )

    plt.plot(
        history_df["hour"],
        history_df["optimized_energy"],
        marker="s",
        label="AI/ML Optimized Energy"
    )

    plt.title(
        "Energy-Efficient Telco Network Management"
    )

    plt.xlabel("Hour of Day")
    plt.ylabel("Energy Consumption (kWh)")

    plt.xticks(range(HOURS))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "telco_energy_optimization.png",
        dpi=300
    )

    plt.show()

    print("\nGenerated files:")
    print("1. telco_station_results.csv")
    print("2. telco_energy_optimization.png")
    print("\nProject execution completed!")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nMonitoring stopped by user.")

    except Exception as error:
        print(f"\nProject error: {error}")
        raise
