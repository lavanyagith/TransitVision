# test_model_on_csv.py
"""
Robust tester: loads rf_pipeline.joblib, aligns feature columns from your CSV
to what the model expects, runs predictions, and writes csv_predictions_output.csv.
"""
import joblib, pandas as pd, numpy as np, os, sys

MODEL = "rf_pipeline.joblib"
SRC_CSV = "parse_existing_raw_csv_snapshot.csv"   # change if needed
OUT_CSV = "csv_predictions_output.csv"

if not os.path.exists(MODEL):
    sys.exit(f"Model not found: {MODEL}")
if not os.path.exists(SRC_CSV):
    sys.exit(f"Source CSV not found: {SRC_CSV}")

# load
model = joblib.load(MODEL)
print("Loaded model:", MODEL)

# read data
df = pd.read_csv(SRC_CSV)
print("Source rows:", len(df))
print("Source columns:", list(df.columns))

# Determine expected feature names
expected = None

# 1) scikit-learn estimators often have feature_names_in_
if hasattr(model, "feature_names_in_"):
    expected = list(model.feature_names_in_)
    print("Detected expected feature names from estimator.feature_names_in_.")
else:
    # 2) If model is a Pipeline with a ColumnTransformer step named 'pre' (or similar),
    #    try to extract the original column list used during fit.
    try:
        # if it's a pipeline
        if hasattr(model, "named_steps"):
            # try ColumnTransformer in named steps
            from sklearn.compose import ColumnTransformer
            for name, step in model.named_steps.items():
                if isinstance(step, ColumnTransformer):
                    ct = step
                    # get columns from transformers_
                    cols = []
                    for nm, trans, cols_spec in ct.transformers_:
                        if nm == "remainder": 
                            continue
                        if isinstance(cols_spec, (list, tuple)):
                            cols.extend(list(cols_spec))
                    if cols:
                        expected = cols
                        print(f"Detected expected columns from ColumnTransformer (step '{name}').")
                        break
    except Exception:
        expected = None

# 3) If still not found, ask user to provide or fall back to numeric columns used in df
if expected is None:
    print("Could not detect expected feature names from model. Falling back to using numeric columns from CSV.")
    expected = df.select_dtypes(include=["number"]).columns.tolist()
    # remove label if present
    if "calamity_label" in expected:
        expected.remove("calamity_label")

print("Final feature list to use for prediction ({} cols):".format(len(expected)))
print(expected)

# Build X matrix with expected columns in the correct order
X = pd.DataFrame(index=df.index)

for col in expected:
    if col in df.columns:
        X[col] = df[col]
    else:
        # missing column: fill with NaN (or 0 if numeric is required)
        X[col] = np.nan

# Convert numeric-like columns to numeric dtype where possible
for c in X.columns:
    X[c] = pd.to_numeric(X[c], errors="coerce")

# If model was trained on scaled/imputed data inside a pipeline, it may accept NaNs.
# Otherwise, we fill NaNs with 0 to be safe (you can change this strategy).
X = X.fillna(0)

print("Prepared X for prediction. Shape:", X.shape)

# Predict
try:
    preds = model.predict(X)
except Exception as e:
    print("Error during model.predict:", e)
    print("Try printing model and expected column info to debug.")
    raise

probs = None
if hasattr(model, "predict_proba"):
    try:
        probs = model.predict_proba(X)[:, 1]
    except Exception:
        probs = None

# Attach predictions and save
df["predicted_label"] = preds
df["prediction_probability"] = probs if probs is not None else np.nan

df.to_csv(OUT_CSV, index=False)
print(f"Saved predictions to {OUT_CSV}")
print(df.head(10).to_string(index=False))
