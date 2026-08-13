# app.py
import streamlit as st
import pandas as pd
import json
import time
import os
import requests
import re

st.set_page_config(page_title="TransitVision – Real-Time Hazard Monitor", layout="wide")
st.title("📡 TransitVision – Real-Time Hazard Monitor")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.header("💾 Data Source")
csv_path = st.sidebar.text_input("ESP32 CSV file", "ml/data/esp32_data.csv")

st.sidebar.header("🚨 Webhook")
webhook_url = st.sidebar.text_input("Webhook URL (optional)", "")
auto_send = st.sidebar.checkbox("Auto-send alert to webhook", True)

st.sidebar.header("⏱ Auto Refresh")
refresh_rate = st.sidebar.slider("Refresh interval (seconds)", 1, 10, 2)

st.sidebar.header("⚙️ Options")
try_extract_json = st.sidebar.checkbox("Try extract JSON from text column", True)

# -------------------------
# Helpers
# -------------------------
json_extract_re = re.compile(r'\{.*\}')

def extract_json(val):
    """Extract JSON dict from a string like 'Sending JSON: {...}' or raw JSON string."""
    if not isinstance(val, str):
        return None
    m = json_extract_re.search(val)
    if not m:
        return None
    txt = m.group(0).replace('""', '"')
    try:
        return json.loads(txt)
    except Exception:
        try:
            return json.loads(txt.replace("'", '"'))
        except Exception:
            return None

def make_columns_unique(cols):
    """Return a list of unique column names by appending __1, __2 to duplicates."""
    seen = {}
    out = []
    for c in cols:
        if c not in seen:
            seen[c] = 0
            out.append(c)
        else:
            seen[c] += 1
            new = f"{c}__{seen[c]}"
            # ensure even new isn't already used
            while new in seen:
                seen[c] += 1
                new = f"{c}__{seen[c]}"
            seen[new] = 0
            out.append(new)
    return out

def load_and_fix_csv(path, try_json=True):
    """Load CSV as strings, make column names unique, optionally extract JSON (with js_ prefix)."""
    if not os.path.exists(path):
        return pd.DataFrame()

    # read everything as string (safer for messy logs)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[''])
    except Exception:
        # fallback to simple line parsing
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = [l.rstrip('\n') for l in f if l.strip()]
            rows = [line.split(',', 1) for line in lines]
            df = pd.DataFrame(rows)
            if df.shape[1] == 1:
                df.columns = ['raw']
            elif df.shape[1] >= 2:
                df.columns = ['ts', 'payload']
        except Exception:
            return pd.DataFrame()

    # Make initial column names unique
    df.columns = make_columns_unique(df.columns.tolist())

    # reset index
    df = df.reset_index(drop=True)

    # try detect JSON column and expand it
    json_col = None
    if try_json:
        for col in df.columns:
            sample = df[col].astype(str).tail(30).tolist()
            if any(extract_json(s) is not None for s in sample):
                json_col = col
                break

    if json_col:
        parsed = []
        for v in df[json_col].astype(str):
            p = extract_json(v)
            if p is None:
                # attempt raw parse
                try:
                    p = json.loads(v.replace('""', '"'))
                except Exception:
                    p = {}
            parsed.append(p)
        if any(isinstance(x, dict) and x for x in parsed):
            json_df = pd.DataFrame(parsed).fillna('')
            # prefix json columns to avoid collisions
            json_df = json_df.rename(columns=lambda x: f"js_{x}")
            # ensure json_df columns unique
            json_df.columns = make_columns_unique(json_df.columns.tolist())
            # concat
            df = pd.concat([df.reset_index(drop=True), json_df.reset_index(drop=True)], axis=1)

    # Attempt to coerce numeric-like columns where safe
    for c in df.columns:
        try:
            coerced = pd.to_numeric(df[c], errors='coerce')
            # if at least half values parse as numeric, keep numeric column
            if coerced.notna().sum() >= max(1, int(0.5 * len(coerced))):
                df[c] = coerced
        except Exception:
            pass

    return df

# -------------------------
# Load data
# -------------------------
df = load_and_fix_csv(csv_path, try_json=try_extract_json)
st.write(f"Loaded `{csv_path}` — {len(df)} rows")

# Make a safe display copy with guaranteed-unique columns (pyarrow-friendly)
if df is not None and not df.empty:
    df_display = df.copy()
    df_display.columns = make_columns_unique(df_display.columns.tolist())
else:
    df_display = pd.DataFrame()

with st.expander("🔍 Columns (parsed)"):
    st.write(df_display.columns.tolist())

with st.expander("🔎 Parsed preview (tail 20)"):
    if df_display.empty:
        st.info("No data (file missing or empty).")
    else:
        st.dataframe(df_display.tail(20), use_container_width=True)

# -------------------------
# Choose vib column (prefer js_vib if present)
# -------------------------
def choose_vib_column(cols):
    cols_l = [c.lower() for c in cols]
    # prefer exact matches
    for target in ('vib', 'js_vib', 'vibration'):
        if target in cols_l:
            return cols[cols_l.index(target)]
    # prefer any that contain vib
    for i, c in enumerate(cols_l):
        if 'vib' in c:
            return cols[i]
    # fallback: any numeric column
    for i, c in enumerate(cols):
        try:
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
        except Exception:
            continue
    return None

vib_col = choose_vib_column(df_display.columns.tolist()) if not df_display.empty else None

# -------------------------
# Earthquake rule: vib == 1
# -------------------------
st.markdown("---")
st.header("🚨 Earthquake Detection (vib == 1)")

if vib_col is None:
    st.error("No vibration column detected. Look for 'vib' or 'js_vib' in CSV.")
else:
    try:
        latest_val = df_display[vib_col].iloc[-1]
    except Exception:
        latest_val = None

    st.write(f"Using vibration column: **{vib_col}**")
    st.write(f"Latest vib value (raw): **{latest_val}**")

    is_earthquake = False
    if latest_val is not None and not (isinstance(latest_val, float) and pd.isna(latest_val)):
        try:
            if isinstance(latest_val, (int, float)):
                numeric = latest_val
            else:
                s = str(latest_val).strip().strip('"').strip("'")
                numeric = float(s)
            if int(numeric) == 1:
                is_earthquake = True
        except Exception:
            is_earthquake = False

    if is_earthquake:
        st.error("### 🚨 EARTHQUAKE DETECTED")
        if webhook_url and auto_send:
            payload = {
                "type": "earthquake_alert",
                "vibration_column": vib_col,
                "vibration_value": str(latest_val),
                "timestamp": int(time.time()),
                "latest_row": json.loads(df_display.tail(1).to_json(date_format='iso'))
            }
            try:
                r = requests.post(webhook_url, json=payload, timeout=6)
                st.warning(f"Webhook sent (status {r.status_code})")
            except Exception as e:
                st.error(f"Webhook send failed: {e}")
    else:
        st.success("✔ SAFE — vib != 1 (no earthquake)")

# -------------------------
# Optional simple plot (if numeric)
# -------------------------
st.markdown("---")
st.header("📈 Vibration / Sensor Preview")

if vib_col and vib_col in df_display.columns and pd.api.types.is_numeric_dtype(df_display[vib_col]):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_display.index, y=df_display[vib_col], mode='lines+markers'))
    fig.update_layout(title=f"{vib_col} (index vs value)", height=300)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No numeric vib column available to plot (or vib column not present).")

# -------------------------
# Final: tail & refresh
# -------------------------
st.markdown("---")
st.subheader("Latest rows (tail 20)")
if not df_display.empty:
    st.dataframe(df_display.tail(20), use_container_width=True)
else:
    st.info("No data to show (file empty or missing).")

st.write(f"⏳ Auto-refreshing every {refresh_rate} seconds...")
time.sleep(refresh_rate)
st.experimental_rerun()
