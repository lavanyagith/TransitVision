import pandas as pd
import numpy as np

INPUT = "esp32_parsed.csv"
OUTPUT = "esp32_labeled.csv"

df = pd.read_csv(INPUT)

# Clean bad rows
df = df[df["timestamp"] != "ts"].copy()

# Convert numeric columns
for c in ("temperature", "humidity", "soil_moisture", "vibration"):
    df[c] = pd.to_numeric(df[c], errors="coerce")

def assign_label(r):
    t = r["temperature"]
    h = r["humidity"]
    s = r["soil_moisture"]
    v = r["vibration"]

    # Ignore rows with no sensor data
    if all(pd.isna(x) for x in [t, h, s, v]):
        return ""

    # 🔥 Fire Risk
    if pd.notna(t) and t >= 40:
        return "FireRisk"
    if pd.notna(t) and pd.notna(h) and t >= 35 and h <= 20:
        return "FireRisk"

    # ☀️ Heatwave
    if pd.notna(t) and pd.notna(h) and t >= 35 and h <= 30:
        return "Heatwave"

    # 🌵 Drought
    if pd.notna(h) and pd.notna(t) and h <= 15 and t >= 30:
        return "Drought"

    # 🌧 Flood
    if pd.notna(h) and pd.notna(s) and h >= 80 and s >= 2000:
        return "Flood"

    # 🌪 Storm
    if pd.notna(v) and v >= 5:
        return "Storm"

    # ❌ No calamity detected → leave blank
    return ""

df["calamity_label"] = df.apply(assign_label, axis=1)

# Save labeled file
df.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)
print("\nLabel counts:")
print(df["calamity_label"].value_counts(dropna=False))
