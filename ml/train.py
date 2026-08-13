#!/usr/bin/env python3
"""
train.py

Features:
 - Train a RandomForest pipeline for calamity prediction with augmentation/resampling support.
 - Save model + metadata: { "pipeline": pipeline, "features": FEATURES, "labels_map": {int: label} }
 - SIMULATION MODE: load existing model and run predictions on a CSV (--simulate --load-model).

Usage examples:
  # Train (auto-detect numeric features)
  python train.py --csv esp32_labeled_custom.csv --label calamity_label --out models/rf_pipeline_esp32.joblib

  # Train (explicit features + augmentation)
  python train.py --csv esp32_labeled_custom.csv --label calamity_label --out models/rf_pipeline_esp32.joblib \
      --features dht_t,dht_h,bmp_p,soil,vib --augment --augment-size 300

  # Simulation: run predictions using saved model, save final_results.csv
  python train.py --csv demo_training.csv --simulate --load-model src/models/rf_pipeline.joblib
"""

import argparse
import os
import sys
import joblib
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------
# CLI
# ----------------------------
parser = argparse.ArgumentParser(description="Train or simulate calamity prediction model")
parser.add_argument("--csv", required=True, help="Input CSV file (for training or simulation)")
parser.add_argument("--label", required=False, help="Label column name (e.g. calamity_label). Required for training.")
parser.add_argument("--out", required=False, help="Output joblib path for trained model (required for training)")
parser.add_argument("--features", help="Comma-separated feature names (optional). If omitted numeric columns will be used.")
parser.add_argument("--augment", action="store_true", help="Auto-synthesize missing classes")
parser.add_argument("--augment-size", type=int, default=300, help="Synthetic samples per missing class when augmenting")
parser.add_argument("--no-resample", action="store_true", help="Don't perform upsampling to reduce extreme imbalance")
parser.add_argument("--random-state", type=int, default=42)
parser.add_argument("--cv", type=int, default=0, help="Run cross-validation with this many folds (0 = skip)")
# Simulation-specific
parser.add_argument("--load-model", help="Path to saved model (.joblib) to load for simulation or inspection")
parser.add_argument("--simulate", action="store_true", help="Run predictions on --csv using a pre-trained model and save final_results.csv")
args = parser.parse_args()

np.random.seed(args.random_state)

# ----------------------------
# SIMULATION MODE: load model and predict CSV -> final_results.csv
# ----------------------------
if args.simulate:
    if not args.load_model:
        sys.exit("ERROR: --simulate requires --load-model <model.joblib>")
    print("📌 Loading pre-trained model:", args.load_model)
    try:
        model_data = joblib.load(args.load_model)
    except Exception as e:
        sys.exit(f"Failed to load model: {e}")

    # support both dict-and-raw-pipeline saved formats
    if isinstance(model_data, dict) and "pipeline" in model_data:
        pipeline = model_data["pipeline"]
        FEATURES = model_data.get("features", [])
        labels_map = model_data.get("labels_map", {})
    else:
        # legacy: assume entire object is pipeline; require user to supply FEATURES via --features
        pipeline = model_data
        FEATURES = []
        labels_map = {}

    # if no FEATURES in model, try to get from CLI --features
    if not FEATURES:
        if args.features:
            FEATURES = [c.strip() for c in args.features.split(",") if c.strip()]
            print("Using --features supplied on CLI for simulation:", FEATURES)
        else:
            sys.exit("Model metadata 'features' missing and --features not provided. Cannot build input matrix.")

    print("Features expected by model:", FEATURES)
    print("Reading CSV for simulation:", args.csv)
    try:
        sim_df = pd.read_csv(args.csv)
    except Exception as e:
        sys.exit(f"Failed to read simulation CSV: {e}")

    # Ensure features exist; coerce to numeric, fill missing columns with NaN
    for f in FEATURES:
        if f not in sim_df.columns:
            sim_df[f] = np.nan
        sim_df[f] = pd.to_numeric(sim_df[f], errors="coerce")

    X_sim = sim_df[FEATURES].copy()

    print("🔍 Generating predictions on", len(X_sim), "rows...")
    try:
        preds_enc = pipeline.predict(X_sim)
    except Exception as e:
        sys.exit(f"Predict failed: {e}")

    # get probabilities if available
    probs = None
    try:
        probs = pipeline.predict_proba(X_sim)
    except Exception:
        # probs remain None
        pass

    # map predictions back to readable labels
    readable_preds = []
    for p in preds_enc:
        # if labels_map provided and numeric keys available
        try:
            # try int index mapping
            if isinstance(labels_map, dict) and str(int(p)) in map(str, labels_map.keys()):
                # prefer int->label mapping
                readable_preds.append(labels_map.get(int(p), str(p)))
            elif isinstance(labels_map, dict) and int(p) in labels_map:
                readable_preds.append(labels_map.get(int(p)))
            else:
                # if labels_map empty, assume pipeline encoded labels are already strings
                readable_preds.append(str(p))
        except Exception:
            readable_preds.append(str(p))

    sim_df["prediction"] = readable_preds
    if probs is not None:
        sim_df["confidence"] = np.max(probs, axis=1)
    else:
        sim_df["confidence"] = np.nan

    out_file = "final_results.csv"
    sim_df.to_csv(out_file, index=False)
    print(f"\n💾 Simulation complete. Results saved to: {out_file}")
    sys.exit(0)

# ----------------------------
# TRAINING MODE
# ----------------------------
# Basic checks
if not args.label or not args.out:
    sys.exit("ERROR: For training you must provide --label and --out (unless you only run --simulate).")

print("📌 Loading CSV:", args.csv)
try:
    df = pd.read_csv(args.csv)
except Exception as e:
    sys.exit(f"Failed to load CSV: {e}")

if args.label not in df.columns:
    sys.exit(f"Label column '{args.label}' not found in CSV.")

# Normalize label column: treat empty / whitespace / NaN as unlabeled
df[args.label] = df[args.label].astype(str).fillna("").apply(lambda s: s.strip())

# Select feature columns
if args.features:
    FEATURES = [c.strip() for c in args.features.split(",") if c.strip()]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"The following features were not found in CSV: {missing}")
else:
    # auto-select numeric columns (exclude the label)
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num:
        # try coercion
        tmp = df.copy()
        for col in df.columns:
            tmp[col] = pd.to_numeric(tmp[col], errors='coerce')
        num = tmp.select_dtypes(include=[np.number]).columns.tolist()
    FEATURES = [c for c in num if c != args.label]
    if not FEATURES:
        sys.exit("No numeric feature columns found and --features not provided.")

print("\n🔍 Feature columns used for training (in this order):")
print(FEATURES)

# Convert feature cols to numeric (coerce errors to NaN)
for f in FEATURES:
    df[f] = pd.to_numeric(df[f], errors='coerce')

# Keep only rows with a non-empty label for supervised training
labeled_df = df[df[args.label].astype(str).str.strip() != ""].copy()
print(f"\nℹ Found {len(labeled_df)} labeled rows out of {len(df)} total rows")

# If no labeled rows and augment is off -> error
if len(labeled_df) == 0 and not args.augment:
    sys.exit("No labeled rows found. Provide labeled data or run with --augment to generate synthetic classes.")

# If there are labeled rows use them as base, otherwise use full df for stats
base_for_stats = labeled_df if len(labeled_df) > 0 else df

# Examine label distribution
label_counts = Counter(labeled_df[args.label].astype(str))
print("\nLabel distribution (only non-empty labels):")
print(label_counts)

# Desired calamity classes (include existing ones + common ones)
DESIRED = sorted(list(set(list(label_counts.keys()) + ["Heatwave", "Flood", "Storm", "Drought", "FireRisk", "Normal"])))

# Synthetic augmentation helpers
def describe_feature_stats(source_df, features):
    stats = {}
    for f in features:
        col = pd.to_numeric(source_df[f], errors='coerce')
        stats[f] = {
            'mean': float(np.nanmean(col)) if not np.all(np.isnan(col)) else 0.0,
            'std': float(np.nanstd(col)) if not np.all(np.isnan(col)) else 1.0,
            'min': float(np.nanmin(col)) if not np.all(np.isnan(col)) else 0.0,
            'max': float(np.nanmax(col)) if not np.all(np.isnan(col)) else 1.0
        }
    return stats

def generate_synthetic(stats, n, label_name):
    rng = np.random.RandomState(abs(hash(label_name)) % (2**32))
    rows = {}
    for f, s in stats.items():
        mu, sd = s['mean'], max(s['std'], 1e-3)
        vals = rng.normal(loc=mu, scale=sd, size=n)
        low = s['min'] - 3 * sd
        high = s['max'] + 3 * sd
        vals = np.clip(vals, low, high)
        rows[f] = vals
    synth = pd.DataFrame(rows)
    synth[args.label] = label_name
    return synth

def modify_for_calamity(df_synth, calamity):
    dfc = df_synth.copy()
    if calamity.lower() in ('heatwave', 'firerisk', 'fire risk', 'fire'):
        if 'dht_t' in dfc.columns:
            dfc['dht_t'] = dfc['dht_t'] * np.random.uniform(1.15, 1.45, size=len(dfc))
        if 'dht_h' in dfc.columns:
            dfc['dht_h'] = dfc['dht_h'] * np.random.uniform(0.35, 0.75, size=len(dfc))
    if calamity.lower() == 'flood':
        if 'dht_h' in dfc.columns:
            dfc['dht_h'] = dfc['dht_h'] * np.random.uniform(1.25, 1.8, size=len(dfc))
        if 'soil' in dfc.columns:
            dfc['soil'] = dfc['soil'] * np.random.uniform(1.3, 2.0, size=len(dfc))
    if calamity.lower() == 'storm':
        if 'vib' in dfc.columns:
            dfc['vib'] = dfc['vib'] * np.random.uniform(2.0, 6.0, size=len(dfc))
    if calamity.lower() == 'drought':
        if 'dht_h' in dfc.columns:
            dfc['dht_h'] = dfc['dht_h'] * np.random.uniform(0.15, 0.45, size=len(dfc))
        if 'soil' in dfc.columns:
            dfc['soil'] = dfc['soil'] * np.random.uniform(0.2, 0.6, size=len(dfc))
    return dfc

# Build training set (start from labeled rows if present)
df_train = labeled_df.copy() if len(labeled_df) > 0 else pd.DataFrame(columns=df.columns)

# Augmentation if requested
if args.augment:
    stats = describe_feature_stats(base_for_stats, FEATURES)
    missing = [c for c in DESIRED if c not in df_train[args.label].unique()]
    print("\n⚠ Augmenting missing classes:", missing)
    added = 0
    for cls in missing:
        synth = generate_synthetic(stats, args.augment_size, cls)
        synth = modify_for_calamity(synth, cls)
        for c in df.columns:
            if c not in synth.columns:
                synth[c] = np.nan
        df_train = pd.concat([df_train, synth[df_train.columns]], ignore_index=True, sort=False)
        added += len(synth)
    print(f"🔧 Added {added} synthetic rows.")
else:
    unique_labels = sorted(list(df_train[args.label].unique()))
    if len(unique_labels) <= 1:
        print("\n❗ WARNING: Your labeled data has <=1 class. Consider using --augment or adding real labeled samples.")

# Drop rows without labels (train only on non-empty labels)
final_train = df_train[df_train[args.label].astype(str).str.strip() != ""].copy()
if final_train.empty:
    sys.exit("No labeled rows available for training after augmentation logic.")

print("\nℹ Final training set size:", len(final_train))
print("Label distribution (final):")
print(Counter(final_train[args.label].astype(str)))

# Encode labels
le = LabelEncoder()
y = le.fit_transform(final_train[args.label].astype(str))
labels_map = {int(i): lbl for i, lbl in enumerate(le.classes_)}
print("\n🏷 Final labels (encoded):")
for k, v in labels_map.items():
    print(f"  {k} -> {v}")

# Prepare X
X = final_train[FEATURES].copy()

# Simple resampling if extreme imbalance and not disabled
counts = Counter(y)
if not args.no_resample and len(counts) > 0:
    most = max(counts.values())
    least = min(counts.values())
    if most > 10 * max(1, least):
        print("\n⚠ Extreme class imbalance detected. Performing simple upsampling of minority classes.")
        frames = []
        df_with_y = final_train.copy()
        df_with_y['__y'] = y
        for cls_idx, cnt in counts.items():
            cls_df = df_with_y[df_with_y['__y'] == cls_idx]
            if len(cls_df) == 0:
                continue
            if len(cls_df) < most:
                ups = cls_df.sample(most, replace=True, random_state=args.random_state)
                frames.append(ups)
            else:
                frames.append(cls_df)
        df_bal = pd.concat(frames, ignore_index=True)
        y = df_bal['__y'].values
        X = df_bal[FEATURES].copy()
        print("Balanced training size:", len(X))

# Train/test split
strat = y if len(np.unique(y)) > 1 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.random_state, stratify=strat)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy='median')),
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=args.random_state, n_jobs=-1))
])

print("\n🛠 Training pipeline...")
pipeline.fit(X_train, y_train)

# Evaluate
print("\n📊 Evaluating model on test set...")
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Feature importances
try:
    rf = pipeline.named_steps['rf']
    fi = rf.feature_importances_
    fi_pairs = sorted(zip(FEATURES, fi), key=lambda x: x[1], reverse=True)
    print("\nFeature importances:")
    for f, i in fi_pairs:
        print(f"  {f}: {i:.4f}")
except Exception:
    pass

# Cross-validation (optional)
if args.cv and args.cv > 1:
    print(f"\n🔁 Running {args.cv}-fold cross-validation (predict)...")
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.random_state)
    y_cv_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict')
    print("CV classification report:\n", classification_report(y, y_cv_pred, target_names=le.classes_))

# Save model + metadata
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
save_obj = {
    'pipeline': pipeline,
    'features': FEATURES,
    'labels_map': labels_map
}
joblib.dump(save_obj, args.out)
print("\n💾 Saved pipeline+metadata to:", args.out)
print("\n✅ Training finished.")
