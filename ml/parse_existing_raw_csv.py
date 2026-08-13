# parse_existing_raw_csv.py
"""
Parses CSV with rows like:
1764335680612,"RX: {""node"":""A"",""t"":25.2,""h"":63.9,""soil"":4095,""vib"":0,""ts"":414901}"
Outputs: esp32_parsed.csv
"""

import argparse, csv, json, re, pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Input raw CSV file (ts,raw)")
parser.add_argument("--output", default="esp32_parsed.csv", help="Output parsed CSV")
args = parser.parse_args()

def extract_inner_json(raw_str):
    # find the {...} JSON substring
    m = re.search(r'(\{.*\})', raw_str)
    if not m:
        return None
    inner = m.group(1).replace('""', '"')  # fix doubled quotes
    try:
        return json.loads(inner)
    except:
        try:
            return json.loads(inner.replace("'", '"'))
        except:
            return None

rows = []
failed = 0

with open(args.input, newline='', encoding='utf-8') as f:
    reader = csv.reader(f)
    for r in reader:
        if not r:
            continue
        
        timestamp = r[0] if len(r) >= 1 else ""
        raw = r[1] if len(r) >= 2 else ""

        obj = extract_inner_json(raw)

        if obj is None:
            failed += 1
            rows.append({
                "timestamp": timestamp,
                "node": None,
                "temperature": None,
                "humidity": None,
                "soil_moisture": None,
                "vibration": None,
                "device_ts": None,
                "raw": raw
            })
        else:
            rows.append({
                "timestamp": timestamp,
                "node": obj.get("node"),
                "temperature": obj.get("t"),
                "humidity": obj.get("h"),
                "soil_moisture": obj.get("soil"),
                "vibration": obj.get("vib"),
                "device_ts": obj.get("ts"),
                "raw": raw
            })

df = pd.DataFrame(rows)
df.to_csv(args.output, index=False)

print(f"✔ Parsed rows: {len(df)}")
print(f"❗ Failed JSON parses: {failed}")
print(f"✔ Output saved to {args.output}")
