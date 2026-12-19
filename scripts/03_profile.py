import numpy as np, pandas as pd
from pyproj import Transformer

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 100)

df = pd.read_csv("data/raw/sdot_collisions_raw.csv", low_memory=False)
print("rows:", len(df))

# dates: INCDATE is epoch ms at local midnight
d = pd.to_datetime(df.INCDATE, unit="ms", utc=True).dt.tz_convert("America/Los_Angeles")
df["year"] = d.dt.year
ytxt = pd.to_datetime(df.INCDTTM, errors="coerce", format="mixed").dt.year
print("INCDATE missing:", int(df.year.isna().sum()),
      "| year != INCDTTM year:", int((df.year.notna() & ytxt.notna() & (df.year != ytxt)).sum()))
print("date range:", d.min(), "to", d.max())

# definitions
sevc = pd.to_numeric(df.MAXSEVERITYCODE, errors="coerce")
df["sev_missing"] = sevc.isna()
df["injury_any"] = sevc >= 2
df["serious_A"] = sevc >= 3
df["serious_B"] = (df.FATALITIES.fillna(0) > 0) | (df.SERIOUSINJURIES.fillna(0) > 0)
df["serious_F"] = (df.SERIOUSINJURY == "Y") | (df.FATALITY == "Y")
df["vru"] = (df.PEDCOUNT.fillna(0) > 0) | (df.PEDCYLCOUNT.fillna(0) > 0)
df["valid_xy"] = df.lon.between(-122.45, -122.22) & df.lat.between(47.48, 47.75)
df["addr"] = df.ADDRTYPE.map({"B": "Block", "I": "Intersection", "A": "Alley"}).fillna("other")

print("\nmissing-severity rows vs flag F:\n", pd.crosstab(df.sev_missing, df.serious_F))
print("\nA vs B (rows A, cols B):\n", pd.crosstab(df.serious_A, df.serious_B))
print("\nA vs F (rows A, cols F):\n", pd.crosstab(df.serious_A, df.serious_F))

print("\nlon/lat null:", int(df.lon.isna().sum()),
      "| non-null but outside Seattle bbox:", int((df.lon.notna() & ~df.valid_xy).sum()))
print("overall valid share: %.2f%%" % (100 * df.valid_xy.mean()))
print("valid share by NEI flag:\n", df.groupby(df.EXCEPTRSNCODE.notna()).valid_xy.agg(["size", "mean"]).round(3))

df["A_not_B"] = df.serious_A & ~df.serious_B
df["A_valid"] = df.serious_A & df.valid_xy
df["A_no_vru"] = df.serious_A & ~df.vru
g = df.groupby("year")
tab = pd.DataFrame({
    "all": g.size(),
    "pct_valid_xy": (g["valid_xy"].mean() * 100).round(1),
    "sev_missing": g["sev_missing"].sum(),
    "injury_any": g["injury_any"].sum(),
    "A": g["serious_A"].sum(),
    "A_valid_xy": g["A_valid"].sum(),
    "A_no_ped_bike": g["A_no_vru"].sum(),
    "B": g["serious_B"].sum(),
    "F": g["serious_F"].sum(),
    "A_not_B": g["A_not_B"].sum(),
})
print("\nEvents per year:\n", tab)
print("\nA by year and SOURCE:\n", pd.crosstab(df.year[df.serious_A], df.SOURCE[df.serious_A]))
print("\nA by STATUS (valid share):\n", df[df.serious_A].groupby("STATUS").valid_xy.agg(["size", "mean"]).round(3))

# snapping
s = df[df.A_valid].copy()
s["key"] = s.lon.round(6).astype(str) + "," + s.lat.round(6).astype(str)
kc = s.groupby("key").size()
print("\nserious (A, valid xy) events:", len(s), "| unique coordinates:", len(kc))
print("share of events at coordinates with >=3 serious events: %.1f%%" % (100 * kc[kc >= 3].sum() / len(s)))
print("share at coordinates with >=10: %.1f%%" % (100 * kc[kc >= 10].sum() / len(s)))
top = kc.sort_values(ascending=False).head(10)
loc = s.groupby("key")["LOCATION"].agg(lambda x: x.mode().iat[0] if len(x.mode()) else "")
print(pd.DataFrame({"n": top, "location": loc[top.index]}))
print("\naddr share (serious A):\n", s.addr.value_counts(normalize=True).round(3))
ik = s[s.INTKEY.notna()].groupby("INTKEY")["key"].nunique()
print("INTKEY groups:", len(ik), "| with >1 distinct coordinate:", int((ik > 1).sum()))

# grid sensitivity, development years only
def capture(score, nxt, frac=0.10):
    n = len(score)
    k = int(np.ceil(frac * n))
    t = np.sort(score)[::-1][k - 1]
    gt, eq = score > t, score == t
    take = (k - gt.sum()) / eq.sum()
    tot = nxt.sum()
    return np.nan if tot == 0 else (nxt[gt].sum() + take * nxt[eq].sum()) / tot

v = df[df.valid_xy & df.year.notna()].copy()
v["year"] = v.year.astype(int)
tr = Transformer.from_crs(4326, 32610, always_xy=True)
v["x"], v["y"] = tr.transform(v.lon.values, v.lat.values)
x0, y0 = v.x.min(), v.y.min()
masks = {
    "all_serious": v.serious_A,
    "police_only": v.serious_A & (v.SOURCE == "PTCR"),
    "no_ped_bike": v.serious_A & ~v.vru,
    "intersection": v.serious_A & (v.addr == "Intersection"),
    "block": v.serious_A & (v.addr == "Block"),
}
years = list(range(2012, 2020))
print("\nGRID CHECK (exploratory, development years 2012-2019 only, not the backtest)")
print("size_m off mask          cells  mean/cell-yr  zero%  ev/yr  capB0  capB1(3y)  random")
for size in (500, 1000):
    for off in (0.0, 0.5):
        ix = np.floor((v.x - x0 - off * size) / size).astype(int) + 1
        iy = np.floor((v.y - y0 - off * size) / size).astype(int) + 1
        v["cell"] = ix * 100000 + iy
        foot = v.cell.unique()
        for name, m in masks.items():
            ev = v[m]
            c = (ev.groupby(["cell", "year"]).size().unstack(fill_value=0)
                   .reindex(index=foot, columns=range(2009, 2020), fill_value=0))
            cap0, cap1 = [], []
            for y in years:
                nxt = c[y].values.astype(float)
                cap0.append(capture(c[y - 1].values.astype(float), nxt))
                cap1.append(capture(c[[y - 3, y - 2, y - 1]].mean(axis=1).values, nxt))
            blk = c[list(range(2015, 2020))].values
            print(f"{size:6d} {off:3.1f} {name:13s} {len(foot):6d} {blk.mean():11.3f} "
                  f"{100*(blk==0).mean():6.1f} {c[list(years)].sum().mean():6.0f} "
                  f"{np.nanmean(cap0):6.3f} {np.nanmean(cap1):9.3f}  0.100")
