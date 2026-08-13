# serial_realtime_feed_aligned.py
"""
Realtime serial reader that aligns incoming parsed rows to the model's expected features
and **ensures only those columns** are passed to model.predict to avoid unseen-feature errors.
"""
import argparse, serial, time, csv, re, json, os, joblib
import pandas as pd, numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--port", default="COM6")
parser.add_argument("--baud", type=int, default=115200)
parser.add_argument("--pipeline", default="ml/models/rf_pipeline.joblib")
parser.add_argument("--parsed-out", default="parse_existing_raw_csv.csv")
parser.add_argument("--pred-out", default="predictions.csv")
parser.add_argument("--max-rows", type=int, default=0)
args = parser.parse_args()

def extract_json(s):
    m = re.search(r'(\{.*\})', s)
    if not m: return None
    inner = m.group(1).replace('""','"')
    try:
        return json.loads(inner)
    except:
        try:
            return json.loads(inner.replace("'", '"'))
        except:
            return None

# load model
if not os.path.exists(args.pipeline):
    raise SystemExit("Pipeline not found: "+args.pipeline)
model = joblib.load(args.pipeline)
print("✔ Loaded model:", args.pipeline)

# Detect expected feature names (best-effort)
expected = None
if hasattr(model, "feature_names_in_"):
    expected = list(model.feature_names_in_)
    print("Detected expected feature names from estimator.feature_names_in_.")
else:
    try:
        if hasattr(model, "named_steps"):
            from sklearn.compose import ColumnTransformer
            # look for ColumnTransformer among pipeline steps
            for name, step in model.named_steps.items():
                try:
                    if isinstance(step, ColumnTransformer):
                        cols = []
                        for nm, trans, cols_spec in step.transformers_:
                            if nm == "remainder": continue
                            if isinstance(cols_spec, (list,tuple)): cols.extend(list(cols_spec))
                        if cols:
                            expected = cols
                            print(f"Detected expected columns from ColumnTransformer (step '{name}').")
                            break
                except Exception:
                    continue
    except Exception:
        expected = None

if expected is None:
    print("WARNING: Could not infer expected feature names from pipeline. Realtime alignment will use numeric columns only.")
else:
    print("Model expects columns:", expected)

# ensure output files
if not os.path.exists(args.parsed_out):
    with open(args.parsed_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp","node","temperature","humidity","soil_moisture","vibration","device_ts","raw"])
        writer.writeheader()

if not os.path.exists(args.pred_out):
    with open(args.pred_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ts","prediction","prob"])
        writer.writeheader()

# open serial port
try:
    ser = serial.Serial(args.port, args.baud, timeout=1)
    print(f"📡 Listening on {args.port} @ {args.baud}")
except Exception as e:
    raise SystemExit("Could not open serial: "+str(e))

processed = 0
try:
    while True:
        b = ser.readline()
        if not b: continue
        try:
            line = b.decode("utf-8").strip()
        except:
            line = b.decode(errors="ignore").strip()
        if not line: continue

        ts_pref = ""
        if "," in line:
            first, rest = line.split(",",1)
            if first.isdigit(): ts_pref = first

        obj = extract_json(line)
        parsed = {"timestamp": ts_pref, "node": None, "temperature": None, "humidity": None, "soil_moisture": None, "vibration": None, "device_ts": None, "raw": line}
        if obj:
            parsed.update({
                "node": obj.get("node"),
                "temperature": obj.get("t"),
                "humidity": obj.get("h"),
                "soil_moisture": obj.get("soil"),
                "vibration": obj.get("vib"),
                "device_ts": obj.get("ts")
            })

        # append parsed row
        with open(args.parsed_out, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(parsed.keys()))
            writer.writerow(parsed)

        # prepare DataFrame for model
        row_df = pd.DataFrame([parsed]).drop(columns=["timestamp","raw"], errors="ignore")
        # convert numerics where possible
        for c in row_df.columns:
            row_df[c] = pd.to_numeric(row_df[c], errors="coerce")

        # -------------------------
        # ALIGNMENT FIX: Build X that contains ONLY expected columns (in same order).
        # If expected is None, fall back to numeric columns in row_df (excluding 'node').
        # -------------------------
        if expected is not None:
            X = pd.DataFrame(columns=expected, index=[0])
            for c in expected:
                if c in row_df.columns:
                    X.at[0, c] = row_df.at[0, c]
                else:
                    # missing -> set NaN (we'll fill later)
                    X.at[0, c] = np.nan
        else:
            # fallback: use numeric columns from row_df but explicitly drop 'node' if present
            numeric_cols = row_df.select_dtypes(include=[np.number]).columns.tolist()
            if "node" in numeric_cols:
                numeric_cols.remove("node")
            X = row_df[numeric_cols].copy()
            # ensure index 0 exists
            X = X.reset_index(drop=True)

        # convert numeric types and fill NaNs with 0 (safe default)
        for c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X = X.fillna(0)

        # DEBUG: ensure 'node' is NOT in X when expected does not include it
        if "node" in X.columns and (expected is None or "node" not in expected):
            X = X.drop(columns=["node"], errors="ignore")

        # predict
        try:
            pred = model.predict(X)[0]
            prob = None
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X)
                prob = float(p[0,1]) if p.shape[1]==2 else float(p.max())
            out = {"ts": int(time.time()*1000), "prediction": int(pred), "prob": prob}
            with open(args.pred_out, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["ts","prediction","prob"])
                writer.writerow(out)
            print(f"[{out['ts']}] Prediction: {out['prediction']} (prob={out['prob']})")
        except Exception as e:
            print("⚠ Error:", e)

        processed += 1
        if args.max_rows and processed >= args.max_rows:
            break

except KeyboardInterrupt:
    print("Stopped by user")
finally:
    ser.close()
