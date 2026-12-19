import json
import numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

pd.set_option("display.width", 200)
proc = Path("data/processed")

g = gpd.read_parquet(proc / "cells_500m.parquet").set_index("cell_id")
cy = pd.read_csv(proc / "cell_year_counts.csv")
cnt = (cy.pivot(index="cell_id", columns="year", values="n_serious")
         .reindex(g.index).fillna(0))
RCOLS = [c for c in g.columns if c.startswith("len_") and c != "len_motor"] + ["n_motor_segs"]
XR = np.log1p(g[RCOLS].values)
N = len(g)
K = int(np.ceil(0.10 * N))
print("cells:", N, "| top 10% =", K, "cells | features:", RCOLS)

def make_model():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=2000))

def capture_weights(score, frac=0.10):
    n = len(score)
    k = int(np.ceil(frac * n))
    t = np.sort(score)[::-1][k - 1]
    gt, eq = score > t, score == t
    w = gt.astype(float)
    w[eq] = (k - gt.sum()) / eq.sum()
    return w

def hist(t, lag):
    # mean count over years t-lag-2 .. t-lag
    return cnt[list(range(t - lag - 2, t - lag + 1))].mean(axis=1).values

def fit_b3r(lag, last_target):
    ts = list(range(2004 + lag + 2, last_target + 1))
    X = np.vstack([np.column_stack([np.log1p(hist(t, lag)), XR]) for t in ts])
    y = np.concatenate([cnt[t].values for t in ts])
    return make_model().fit(X, y)

def fit_r(last_target):
    ts = list(range(2004, last_target + 1))
    return make_model().fit(np.vstack([XR] * len(ts)),
                            np.concatenate([cnt[t].values for t in ts]))

def b3r_pred(model, y, lag):
    return model.predict(np.column_stack([np.log1p(hist(y, lag)), XR]))

# 1. one-year-ahead hindcast predictions (the swipe), B3+R
bt = {Y: b3r_pred(fit_b3r(1, Y - 1), Y, 1) for Y in range(2021, 2026)}

print("\nCalibration, one-year-ahead B3+R, pooled 2021-2024")
rows = []
for Y in range(2021, 2025):
    dec = pd.qcut(pd.Series(bt[Y]).rank(method="first"), 10, labels=False).values
    rows.append(pd.DataFrame({"dec": dec, "pred": bt[Y], "obs": cnt[Y].values}))
d = pd.concat(rows)
cal = d.groupby("dec").agg(cells=("obs", "size"), mean_pred=("pred", "mean"),
                           mean_obs=("obs", "mean"), obs_total=("obs", "sum"))
cal["share_of_crashes"] = (cal.obs_total / cal.obs_total.sum()).round(3)
print(cal.round(3).sort_index(ascending=False).to_string())
print("yearly totals, predicted vs observed:")
for Y in range(2021, 2026):
    print(f"  {Y}: pred {bt[Y].sum():.0f} | obs {cnt[Y].sum():.0f}")

# 2. lag check: one-year-ahead vs two-year-ahead, pooled 2021-2024 (exploratory, post hoc)
print("\nPooled top-10% capture, 2021-2024, by forecast lag")
out = []
for lag in (1, 2):
    caps = {"B0": 0.0, "B3": 0.0, "R": 0.0, "B3+R": 0.0}
    tot = 0.0
    for Y in range(2021, 2025):
        nxt = cnt[Y].values.astype(float)
        tot += nxt.sum()
        scores = {
            "B0": cnt[Y - lag].values.astype(float),
            "B3": hist(Y, lag),
            "R": fit_r(Y - lag).predict(XR),
            "B3+R": b3r_pred(fit_b3r(lag, Y - lag), Y, lag),
        }
        for k, s in scores.items():
            caps[k] += (capture_weights(s) * nxt).sum()
    out.append({"lag_years": lag, **{k: round(v / tot, 3) for k, v in caps.items()}})
print(pd.DataFrame(out).to_string(index=False))

# 3. 2027 forecast: lag 2, history 2023-2025
m27 = fit_b3r(2, 2025)
fc = b3r_pred(m27, 2027, 2)
print("\n2027 forecast: citywide expected serious crashes = %.0f (observed 2023: %d, 2024: %d, 2025: %d)" %
      (fc.sum(), cnt[2023].sum(), cnt[2024].sum(), cnt[2025].sum()))

# 4. write GeoParquet
def rank_cols(pred):
    r = pd.Series(pred, index=g.index).rank(ascending=False, method="min")
    return r / N, (r <= K)

data = {}
for c in RCOLS:
    data[c] = g[c].round(0).astype(int)
for y in range(2004, 2026):
    data[f"obs_{y}"] = cnt[y].astype(int)
for Y in range(2021, 2026):
    pct, top = rank_cols(bt[Y])
    data[f"bt_pred_{Y}"] = np.round(bt[Y], 4)
    data[f"bt_rankpct_{Y}"] = np.round(pct.values, 4)
    data[f"bt_top10_{Y}"] = top.values
pct, top = rank_cols(fc)
data["fc_pred_2027"] = np.round(fc, 4)
data["fc_rankpct_2027"] = np.round(pct.values, 4)
data["fc_top10_2027"] = top.values

outg = gpd.GeoDataFrame(pd.DataFrame(data, index=g.index), geometry=g.geometry, crs=4326)
outg = outg.reset_index()
path = proc / "cells_predictions.parquet"
outg.to_parquet(path)

meta = {
    "release_overture": "2026-12-16.0",
    "cells": N, "cell_size_m": 500, "grid_crs": "EPSG:32610",
    "target": "serious crashes, MAXSEVERITYCODE 3 or 4, per cell per year",
    "columns": {
        "obs_YYYY": "observed",
        "bt_pred/rankpct/top10_YYYY": "backtested, one-year-ahead B3+R; 2025 provisional",
        "fc_*_2027": "forecast, two-year-ahead B3+R, history 2023-2025",
    },
    "model": "PoissonRegressor alpha 0.01 on standardized [log1p(3-year mean), log1p road lengths by class, motor segment count]",
}
(proc / "predictions_meta.json").write_text(json.dumps(meta, indent=2))
print("\nsaved", path, "|", round(path.stat().st_size / 1e6, 2), "MB |", len(outg.columns), "columns")
