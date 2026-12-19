import json, datetime
from pathlib import Path
import requests
import pandas as pd

BASE = "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/SDOT_Collisions_All_Years_1/FeatureServer"
LAYER = 0
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def get(url, **params):
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    j = r.json()
    if "error" in j:
        raise RuntimeError(j["error"])
    return j

meta = get(f"{BASE}/{LAYER}", f="json")
print("layer name:", meta.get("name"))
print("geometryType:", meta.get("geometryType"))
print("maxRecordCount:", meta.get("maxRecordCount"))
print("fields:", [f["name"] for f in meta["fields"]])
(OUT / "layer_meta.json").write_text(json.dumps(meta, indent=2))

n = get(f"{BASE}/{LAYER}/query", where="1=1", returnCountOnly="true", f="json")["count"]
print("total rows:", n)

page = min(int(meta.get("maxRecordCount", 1000)), 2000)
rows, offset = [], 0
while offset < n:
    j = get(f"{BASE}/{LAYER}/query", where="1=1", outFields="*", returnGeometry="true",
            outSR=4326, orderByFields="OBJECTID", resultOffset=offset,
            resultRecordCount=page, f="json")
    feats = j.get("features", [])
    if not feats:
        break
    for ft in feats:
        r = dict(ft["attributes"])
        g = ft.get("geometry") or {}
        r["lon"], r["lat"] = g.get("x"), g.get("y")
        rows.append(r)
    offset += len(feats)
    print(offset, "/", n, end="\r")

df = pd.DataFrame(rows)
df.to_csv(OUT / "sdot_collisions_raw.csv", index=False)
(OUT / "pull_date.txt").write_text(str(datetime.date.today()))
print("\nsaved", len(df), "rows")