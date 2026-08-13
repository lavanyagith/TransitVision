#!/usr/bin/env python3
"""
Realtime predictor that prints predictions to terminal AND logs them to:
  results/realtime_results.csv

Usage:
 - Edit SERIAL_PORT and MODEL_PATH if needed.
 - Run: python realtime_predict.py
"""
import time
import json
import joblib
import numpy as np
import pandas as pd
import serial
import sys
from pprint import pprint
import csv
import os

# ---------------- CONFIG ----------------
SERIAL_PORT = "COM6"                       # change to your COM port
BAUDRATE = 115200
MODEL_PATH = "ml/models/rf_pipeline.joblib"   # change if your model file differs
RESULTS_DIR = "results"                    # folder for CSV results
RESULTS_FILE = "realtime_results.csv"      # CSV filename inside RESULTS_DIR
RESULTS_PATH = os.path.join(RESULTS_DIR, RESULTS_FILE)
CONFIDENCE_MIN = 0.0                       # log only predictions >= this (0.0 logs all)
FORCE_LOG_EVERY = True                     # True = log every prediction, ignore CONFIDENCE_MIN
# ----------------------------------------

# Ensure results folder exists and print absolute path
os.makedirs(RESULTS_DIR, exist_ok=True)
RESULTS_PATH_ABS = os.path.abspath(RESULTS_PATH)
print("Results CSV will be:", RESULTS_PATH_ABS)

def safe_float(x):
    try:
        if x is None:
            return np.nan
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        s = str(x).strip()
        if s == "":
            return np.nan
        return float(s)
    except Exception:
        return np.nan

# Load model
print("Loading model:", MODEL_PATH)
try:
    m = joblib.load(MODEL_PATH)
except Exception as e:
    print("Failed to load model:", e)
    sys.exit(1)

if isinstance(m, dict) and "pipeline" in m:
    pipeline = m["pipeline"]
    FEATURES = list(m.get("features", []))
    LABELS_MAP = m.get("labels_map", {}) or {}
else:
    pipeline = m
    # attempt to infer feature names if available
    FEATURES = list(getattr(pipeline, "feature_names_in_", [])) if hasattr(pipeline, "feature_names_in_") else []
    LABELS_MAP = {}

print("Model FEATURES:", FEATURES)
print("Provided LABELS_MAP (raw):", LABELS_MAP)

if not FEATURES:
    print("ERROR: Model does not expose 'features' metadata and feature_names_in_ missing.")
    print("You must retrain with feature metadata or set FEATURES manually in this script.")
    sys.exit(1)

# Normalize labels_map or build from classifier.classes_ if possible
labels_map_clean = {}
if isinstance(LABELS_MAP, dict) and LABELS_MAP:
    for k, v in LABELS_MAP.items():
        try:
            labels_map_clean[int(k)] = str(v)
        except Exception:
            try:
                labels_map_clean[int(float(k))] = str(v)
            except Exception:
                pass

clf = None
rf_classes = None
try:
    if hasattr(pipeline, "named_steps") and len(pipeline.named_steps) > 0:
        last = list(pipeline.named_steps.items())[-1][1]
        clf = last
    else:
        clf = pipeline
    rf_classes = getattr(clf, "classes_", None)
    if not labels_map_clean and rf_classes is not None:
        for i, lab in enumerate(rf_classes):
            labels_map_clean[int(i)] = str(lab)
except Exception:
    rf_classes = None

LABELS_MAP = labels_map_clean
# The archived model metadata may contain an incomplete label map; use the
# repository label map as a safe fallback.
if not LABELS_MAP or all(str(v).lower() == "nan" for v in LABELS_MAP.values()):
    try:
        with open(os.path.join(os.path.dirname(__file__), "label_map.json"), "r", encoding="utf-8") as f:
            repo_map = json.load(f)
        LABELS_MAP = {int(k): str(v) for k, v in repo_map.items()}
    except Exception:
        pass
print("Final LABELS_MAP (int->label):", LABELS_MAP)
print("Classifier classes_:", rf_classes)

# Map incoming JSON keys to the feature names expected by the model
INCOMING_TO_FEATURE = {
    "dht_t": "dht_t", "bmp_t": "dht_t", "temperature": "dht_t", "t": "dht_t",
    "dht_h": "dht_h", "h": "dht_h",
    "soil": "soil", "soil_moisture": "soil",
    "vib": "vib", "vibration": "vib",
    "bmp_p": "bmp_p", "pressure": "bmp_p",
    "ts": "device_ts", "device_ts": "device_ts"
}

def map_json_to_row(j):
    """Return dict with keys=FEATURES and numeric values (or np.nan)."""
    row = {f: np.nan for f in FEATURES}
    for k, v in j.items():
        if k in FEATURES:
            row[k] = safe_float(v)
            continue
        mapped = INCOMING_TO_FEATURE.get(k)
        if mapped and mapped in FEATURES:
            row[mapped] = safe_float(v)
    return row

def resolve_label(pred_raw):
    """Resolve pipeline.predict output to human label string."""
    try:
        key = int(pred_raw)
        if key in LABELS_MAP:
            return LABELS_MAP[key]
    except Exception:
        pass
    if rf_classes is not None:
        for x in rf_classes:
            if str(x) == str(pred_raw):
                return str(x)
        try:
            idx = int(pred_raw)
            if 0 <= idx < len(rf_classes):
                return str(rf_classes[idx])
        except Exception:
            pass
    return str(pred_raw)

# Prepare CSV header (timestamp + FEATURES + result columns)
CSV_HEADERS = ["timestamp"] + FEATURES + ["prediction", "confidence", "raw_json"]
if not os.path.exists(RESULTS_PATH_ABS):
    try:
        with open(RESULTS_PATH_ABS, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)
            f.flush(); os.fsync(f.fileno())
        print("Created results CSV with header.")
    except Exception as e:
        print("Failed to create results CSV:", e)
        sys.exit(1)
else:
    print("Results CSV exists and will be appended to.")

# Open serial
try:
    ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
    time.sleep(1.2)
    print("Opened serial:", SERIAL_PORT)
except Exception as e:
    print("Failed to open serial port:", e)
    sys.exit(1)

print("\n--- Realtime (terminal + results CSV logging) ---\n")
while True:
    try:
        raw = ser.readline().decode(errors="ignore").strip()
        if not raw:
            continue

        # show boot/log lines but skip them
        if "{" not in raw:
            print("IGNORED:", raw)
            continue

        json_str = raw[raw.index("{"):]
        try:
            j = json.loads(json_str)
        except Exception:
            print("BAD JSON:", raw)
            continue

        # Map incoming JSON to model feature row
        row = map_json_to_row(j)
        if all(pd.isna(v) for v in row.values()):
            print("SKIPPED (no numeric features):", j)
            continue

        Xdf = pd.DataFrame([row], columns=FEATURES)
        print("DEBUG Xdf:")
        pprint(Xdf.to_dict(orient='records')[0])

        # Predict
        try:
            pred_arr = pipeline.predict(Xdf)
            pred_raw = pred_arr[0]
        except Exception as e:
            print("Prediction error:", e)
            continue

        # Probability (if available)
        prob = None
        try:
            proba = pipeline.predict_proba(Xdf)[0]
            prob = float(np.max(proba))
        except Exception:
            prob = None

        label = resolve_label(pred_raw)
        prob_str = f"{prob:.3f}" if prob is not None else "N/A"
        print("Sensor JSON:", j)
        print(f"--> Predicted: {label} (confidence={prob_str})")
        print("-" * 60)

        # Logging decision
        to_log = FORCE_LOG_EVERY or (prob is None or prob >= CONFIDENCE_MIN)
        if to_log:
            csv_row = [int(time.time() * 1000)]
            for f in FEATURES:
                val = Xdf.iloc[0][f]
                csv_row.append("" if pd.isna(val) else val)
            csv_row.append(label)
            csv_row.append(round(prob, 4) if prob is not None else "")
            csv_row.append(json.dumps(j, separators=(",", ":"), ensure_ascii=False))

            # Write and flush
            try:
                with open(RESULTS_PATH_ABS, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(csv_row)
                    f.flush(); os.fsync(f.fileno())
                print("Writing row to results CSV ->", RESULTS_PATH_ABS)
            except Exception as e:
                print("Failed to write row to results CSV:", e)

    except KeyboardInterrupt:
        print("\nStopped by user.")
        break
    except Exception as e:
        print("ERROR (main loop):", e)
        time.sleep(0.2)
