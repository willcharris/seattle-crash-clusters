import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

pd.set_option("display.width", 200)

cells = pd.read_csv("data/processed/cell_features.csv").set_index("cell_id")
cy = pd.read_csv("data/processed/cell_year_counts.csv")
cnt = (cy.pivot(index="cell_id", columns="year", values="n_serious")
         .reindex(cells.index).fillna(0))

RCOLS = [c for c in cells.columns if c.startswith("len_") and c != "len_motor"] + ["n_motor_segs"]
XR = np.log1p(cells[RCOLS].values)
print("cells:", len(cells), "| road features:", RCOLS)

def capture(score, nxt, frac=0.10):
    n = len(score)
    k = int(np.ceil(frac * n))
    t = np.sort(score)[::-1][k - 1]
    gt, eq = score > t, score == t
    take = (k - gt.sum()) / eq.sum()
    tot = nxt.sum()
    return np.nan if tot == 0 else (nxt[gt].sum() + take * nxt[eq].sum()) / tot

def b_mean(y, k):
    return cnt[list(range(y - k, y))].mean(axis=1).values

def make_model():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=2000))

rows = []
for y in range(2012, 2020):
    nxt = cnt[y].values.astype(float)
    r = {"year": y, "events": int(nxt.sum())}
    r["B0"] = capture(cnt[y - 1].values.astype(float), nxt)
    r["B3"] = capture(b_mean(y, 3), nxt)
    r["B5"] = capture(b_mean(y, 5), nxt)

    tr = list(range(2004, y))
    Xtr = np.vstack([XR] * len(tr))
    ytr = np.concatenate([cnt[t].values for t in tr])
    mR = make_model().fit(Xtr, ytr)
    r["R"] = capture(mR.predict(XR), nxt)

    tr2 = list(range(2007, y))
    X2 = np.vstack([np.column_stack([np.log1p(b_mean(t, 3)), XR]) for t in tr2])
    y2 = np.concatenate([cnt[t].values for t in tr2])
    m2 = make_model().fit(X2, y2)
    r["B3+R"] = capture(m2.predict(np.column_stack([np.log1p(b_mean(y, 3)), XR])), nxt)
    rows.append(r)

res = pd.DataFrame(rows).set_index("year")
print("\nTop-10% capture of next-year serious crashes (random = 0.100):")
print(res.round(3).to_string())
m = res.drop(columns="events").mean()
print("\nmean over 2012-2019:\n", m.round(3).to_string())
print("\nyears each model beats B0 (of 8):")
for c in ["B3", "B5", "R", "B3+R"]:
    print(f"  {c}: {int((res[c] > res['B0']).sum())}")
print("years B3+R beats B3 (of 8):", int((res["B3+R"] > res["B3"]).sum()))
print("years B0 beats R (of 8):", int((res["B0"] > res["R"]).sum()))

# what did R learn (fit on 2004-2019, standardized coefficients)
tr = list(range(2004, 2020))
mR = make_model().fit(np.vstack([XR] * len(tr)), np.concatenate([cnt[t].values for t in tr]))
coef = pd.Series(mR.named_steps["poissonregressor"].coef_, index=RCOLS).round(3)
print("\nR standardized coefficients (fit 2004-2019):\n", coef.to_string())
