import numpy as np, pandas as pd, duckdb, shapely, geopandas as gpd
from pathlib import Path
from pyproj import Transformer

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 80)

CELL = 500
YEARS = list(range(2004, 2027))
raw, proc = Path("data/raw"), Path("data/processed")
proc.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("INSTALL spatial; LOAD spatial;")

def read_geo(path, cols):
    try:
        df = con.execute(
            f"SELECT {cols}, ST_AsWKB(geometry) AS wkb FROM read_parquet('{path}')").df()
    except Exception as e:
        print("ST_AsWKB failed, trying raw geometry column:", e)
        df = con.execute(
            f"SELECT {cols}, geometry AS wkb FROM read_parquet('{path}')").df()
    geom = shapely.from_wkb([bytes(b) for b in df.pop("wkb")])
    return gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")

# boundary
bnd = read_geo((raw / "seattle_boundary.parquet").as_posix(), "id, name").to_crs(32610)
poly = bnd.geometry.union_all()
print("boundary area km2: %.1f" % (poly.area / 1e6))

# segments
GROUPS = {"motorway": "motorway", "trunk": "trunk", "primary": "primary",
          "secondary": "secondary", "tertiary": "tertiary",
          "residential": "local", "unclassified": "local", "living_street": "local",
          "service": "service",
          "footway": "ped", "pedestrian": "ped", "steps": "ped", "path": "ped",
          "cycleway": "cycle"}
MOTOR = ["motorway", "trunk", "primary", "secondary", "tertiary", "local"]
seg = read_geo((raw / "overture_segments_seattle.parquet").as_posix(),
               "id, class AS cls, n_connectors").to_crs(32610)
mid = seg.geometry.interpolate(0.5, normalized=True)
seg["ix"] = np.floor(mid.x / CELL).astype(int)
seg["iy"] = np.floor(mid.y / CELL).astype(int)
seg["len_m"] = seg.geometry.length
seg["grp"] = seg.cls.map(GROUPS)
print("segments:", len(seg), "| class not in a group (dropped):", int(seg.grp.isna().sum()))
sd = pd.DataFrame(seg.drop(columns="geometry"))
sd = sd[sd.grp.notna()]

feat = sd.pivot_table(index=["ix", "iy"], columns="grp", values="len_m",
                      aggfunc="sum", fill_value=0)
feat.columns = [f"len_{c}" for c in feat.columns]
feat["len_motor"] = feat[[f"len_{g}" for g in MOTOR if f"len_{g}" in feat]].sum(axis=1)
nseg = sd[sd.grp.isin(MOTOR)].groupby(["ix", "iy"]).size().rename("n_motor_segs")
feat = feat.join(nseg).fillna(0)

# footprint: cells touching the boundary with at least one motor-vehicle segment
cand = feat[feat.len_motor > 0].reset_index()
cand["geometry"] = [shapely.box(i * CELL, j * CELL, (i + 1) * CELL, (j + 1) * CELL)
                    for i, j in zip(cand.ix, cand.iy)]
cells = gpd.GeoDataFrame(cand, geometry="geometry", crs=32610)
cells = cells[cells.intersects(poly)].copy()
cells["cell_id"] = cells.ix.astype(str) + "_" + cells.iy.astype(str)
print("\nfootprint cells (500 m):", len(cells), "| gate range 200 to 2,000")

# crashes
cr = pd.read_csv(raw / "sdot_collisions_raw.csv", low_memory=False)
d = pd.to_datetime(cr.INCDATE, unit="ms", utc=True).dt.tz_convert("America/Los_Angeles")
cr["year"] = d.dt.year
sev = pd.to_numeric(cr.MAXSEVERITYCODE, errors="coerce")
cr = cr[(sev >= 3) & cr.lon.between(-122.45, -122.22) & cr.lat.between(47.48, 47.75)].copy()
sev = pd.to_numeric(cr.MAXSEVERITYCODE, errors="coerce")
print("serious crashes with valid coordinates, all years:", len(cr), "(profile said 5,005)")
cr["novru"] = ~((cr.PEDCOUNT.fillna(0) > 0) | (cr.PEDCYLCOUNT.fillna(0) > 0))
cr["inter"] = cr.ADDRTYPE == "I"
cr["block"] = cr.ADDRTYPE == "B"
cr["fatal"] = sev == 4
tr = Transformer.from_crs(4326, 32610, always_xy=True)
x, y = tr.transform(cr.lon.values, cr.lat.values)
cr["cell_id"] = (np.floor(x / CELL).astype(int).astype(str) + "_" +
                 np.floor(y / CELL).astype(int).astype(str))
inside = cr.cell_id.isin(cells.cell_id)
print("inside footprint:", int(inside.sum()), "| outside:", int((~inside).sum()))
out = cr[~inside]
if len(out):
    top = out.groupby("cell_id").agg(n=("year", "size"), loc=("LOCATION", "first"))
    print("cells outside footprint with serious crashes (top 8):")
    print(top.sort_values("n", ascending=False).head(8).to_string())

agg = (cr[inside].groupby(["cell_id", "year"])
       .agg(n_serious=("year", "size"), n_novru=("novru", "sum"),
            n_inter=("inter", "sum"), n_block=("block", "sum"),
            n_fatal=("fatal", "sum")))
full = pd.MultiIndex.from_product([cells.cell_id, YEARS], names=["cell_id", "year"])
cy = agg.reindex(full, fill_value=0).reset_index()
cy.to_csv(proc / "cell_year_counts.csv", index=False)

print("\nserious per year in footprint:")
print(cy.groupby("year")[["n_serious", "n_novru", "n_inter", "n_block", "n_fatal"]].sum().to_string())

dev = cy[cy.year.between(2015, 2019)]
print("\ndevelopment years 2015-2019, cell-year counts: mean %.3f | zero share %.1f%% | max %d" %
      (dev.n_serious.mean(), 100 * (dev.n_serious == 0).mean(), dev.n_serious.max()))

fcols = [c for c in cells.columns if c.startswith("len_") or c == "n_motor_segs"]
print("\nroad features per cell (mean, share of cells with any):")
print(pd.DataFrame({"mean": cells[fcols].mean().round(1),
                    "share_any": (cells[fcols] > 0).mean().round(3)}).to_string())

cells.to_crs(4326).to_parquet(proc / "cells_500m.parquet")
pd.DataFrame(cells.drop(columns="geometry")).to_csv(proc / "cell_features.csv", index=False)
print("\nsaved: cells_500m.parquet, cell_features.csv, cell_year_counts.csv")
