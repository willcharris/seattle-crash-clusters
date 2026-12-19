import json
import pandas as pd

SRC = "data/raw/sdot_collisions_raw.csv"
OUT = "docs/data/collisions.ndjson"
cols = ["lon", "lat", "INCDATE", "MAXSEVERITYCODE", "PEDCOUNT", "PEDCYLCOUNT", "ADDRTYPE"]

n_read = n_written = n_serious = 0
addr_counts = {}
year_counts = {}

with open(OUT, "w") as f:
    for ch in pd.read_csv(SRC, usecols=cols, chunksize=50000):
        n_read += len(ch)
        for k, v in ch["ADDRTYPE"].value_counts(dropna=False).items():
            addr_counts[k] = addr_counts.get(k, 0) + int(v)
        ch = ch.dropna(subset=["lon", "lat", "INCDATE"]).copy()
        ch["year"] = pd.to_datetime(ch["INCDATE"], unit="ms").dt.year
        ch["sev"] = ch["MAXSEVERITYCODE"].fillna(0).astype(int)  # 0 = no severity code
        ch["ped"] = ((ch["PEDCOUNT"].fillna(0) > 0) | (ch["PEDCYLCOUNT"].fillna(0) > 0)).astype(int)
        ch["isect"] = (ch["ADDRTYPE"] == "I").astype(int)
        n_serious += int(ch["sev"].isin([3, 4]).sum())
        for y, c in ch["year"].value_counts().items():
            year_counts[int(y)] = year_counts.get(int(y), 0) + int(c)
        for r in ch.itertuples(index=False):
            feat = {"type": "Feature",
                    "geometry": {"type": "Point",
                                 "coordinates": [round(r.lon, 6), round(r.lat, 6)]},
                    "properties": {"year": int(r.year), "sev": int(r.sev),
                                   "ped": int(r.ped), "isect": int(r.isect)}}
            f.write(json.dumps(feat) + "\n")
        n_written += len(ch)

print("rows read:", n_read)
print("ADDRTYPE values:", addr_counts)
print("features written (coordinates and date present):", n_written)
ys = sorted(year_counts)
print("first 3 years:", [(y, year_counts[y]) for y in ys[:3]])
print("last 3 years:", [(y, year_counts[y]) for y in ys[-3:]])
print("serious (sev 3 or 4):", n_serious)
