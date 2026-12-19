import json
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

cells = gpd.read_parquet("data/processed/cells_predictions.parquet")
n = len(cells)
print("cells:", n)

# ---- risk classes by predicted rank (1 = bottom half ... 4 = top 10%) ----
def risk_class(pred):
    rank = pred.rank(ascending=False, method="first")  # 1 = highest predicted
    cls = np.where(rank <= np.ceil(0.10 * n), 4,
          np.where(rank <= np.ceil(0.25 * n), 3,
          np.where(rank <= np.ceil(0.50 * n), 2, 1)))
    return pd.Series(cls, index=pred.index)

bt_years = [2021, 2022, 2023, 2024, 2025]
for y in bt_years:
    cells[f"bt_class_{y}"] = risk_class(cells[f"bt_pred_{y}"])
cells["fc_class_2027"] = risk_class(cells["fc_pred_2027"])

print("class sizes (2027 forecast):", cells["fc_class_2027"].value_counts().sort_index().to_dict())

# cross-check against the stored top10 columns
for y in bt_years:
    mine = (cells[f"bt_class_{y}"] == 4)
    theirs = cells[f"bt_top10_{y}"].astype(float) > 0.5
    print(f"top10 check {y}: my class 4 = {int(mine.sum())}, stored top10 = {int(theirs.sum())}, agree on {int((mine == theirs).sum())} of {n}")

# ---- share of observed serious crashes by class (backtested years, 2025 provisional) ----
tot = {k: 0.0 for k in (1, 2, 3, 4)}
for y in [2021, 2022, 2023, 2024]:
    for k in tot:
        tot[k] += cells.loc[cells[f"bt_class_{y}"] == k, f"obs_{y}"].sum()
grand = sum(tot.values())
print("pooled 2021-2024 serious crashes:", int(grand))
for k in (4, 3, 2, 1):
    print(f"  class {k}: {int(tot[k])} crashes = {tot[k]/grand:.3f}")

# ---- street names per cell ----
seg = gpd.read_parquet("data/raw/overture_segments_seattle.parquet", columns=["class", "name", "geometry"])
print("segments:", len(seg))
print("segment class counts:", seg["class"].value_counts(dropna=False).to_dict())
first = seg["name"].dropna().iloc[0] if seg["name"].notna().any() else None
print("name column example:", type(first).__name__, repr(first)[:120])

def nm(v):
    if isinstance(v, dict):
        return v.get("primary")
    if isinstance(v, str):
        return v
    return None

MOTOR = ["motorway", "trunk", "primary", "secondary", "tertiary",
         "residential", "unclassified", "living_street"]
seg = seg[seg["class"].isin(MOTOR)].copy()
seg["street"] = seg["name"].map(nm)
print("motor segments used:", len(seg), "with a name:", int(seg["street"].notna().sum()))
seg = seg[seg["street"].notna()].to_crs(32610)
seg["len_m"] = seg.geometry.length
mid = gpd.GeoDataFrame(seg[["street", "len_m"]], geometry=seg.geometry.interpolate(0.5, normalized=True), crs=32610)

cells_m = cells[["cell_id", "geometry"]].to_crs(32610)
j = gpd.sjoin(mid, cells_m, how="inner", predicate="within")
j = j[~j.index.duplicated(keep="first")]
g = j.groupby(["cell_id", "street"])["len_m"].sum().reset_index()
g = g.sort_values(["cell_id", "len_m"], ascending=[True, False])
top3 = g.groupby("cell_id")["street"].apply(lambda s: "; ".join(list(s)[:3]))
cells["streets"] = cells["cell_id"].map(top3).fillna("")
print("cells with at least one street name:", int((cells["streets"] != "").sum()), "of", n)

# ---- export ----
obs_cols = [f"obs_{y}" for y in range(2015, 2026)]
cells["obs_3yr_2023_2025"] = cells[["obs_2023", "obs_2024", "obs_2025"]].sum(axis=1)  # sum of three years
keep = (["cell_id", "streets"] + obs_cols + ["obs_3yr_2023_2025"]
        + [f"bt_class_{y}" for y in bt_years] + ["fc_class_2027", "geometry"])
out = cells[keep].copy()
for c in out.columns:
    if c.startswith(("obs_", "bt_class_", "fc_class_")):
        out[c] = out[c].astype(int)
out["geometry"] = shapely.set_precision(out.geometry.values, 1e-6)
out.to_file("docs/data/cells.geojson", driver="GeoJSON")
print("wrote docs/data/cells.geojson", len(out), "cells,", len(keep) - 1, "properties")
