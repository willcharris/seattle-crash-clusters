import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

pd.set_option("display.width", 200)
rng = np.random.default_rng(20261218)

cells = pd.read_csv("data/processed/cell_features.csv").set_index("cell_id")
cy = pd.read_csv("data/processed/cell_year_counts.csv")
RCOLS = [c for c in cells.columns if c.startswith("len_") and c != "len_motor"] + ["n_motor_segs"]
XR = np.log1p(cells[RCOLS].values)
N = len(cells)
MODELS = ["B0", "B3", "B5", "R", "B3+R"]
SCORED = [2021, 2022, 2023, 2024]
ALL_YEARS = SCORED + [2025]

def capture_weights(score, frac=0.10):
    n = len(score)
    k = int(np.ceil(frac * n))
    t = np.sort(score)[::-1][k - 1]
    gt, eq = score > t, score == t
    w = gt.astype(float)
    w[eq] = (k - gt.sum()) / eq.sum()
    return w

def make_model():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=2000))

def run(target, label):
    print("\n" + "=" * 70)
    print(f"BACKTESTED holdout | target: {label} | cells: {N}")
    cnt = (cy.pivot(index="cell_id", columns="year", values=target)
             .reindex(cells.index).fillna(0))

    def b_mean(y, k):
        return cnt[list(range(y - k, y))].mean(axis=1).values

    def pred_R(y):
        tr = list(range(2004, y))
        m = make_model().fit(np.vstack([XR] * len(tr)),
                             np.concatenate([cnt[t].values for t in tr]))
        return m.predict(XR)

    def pred_B3R(y):
        tr = list(range(2007, y))
        X = np.vstack([np.column_stack([np.log1p(b_mean(t, 3)), XR]) for t in tr])
        yy = np.concatenate([cnt[t].values for t in tr])
        m = make_model().fit(X, yy)
        return m.predict(np.column_stack([np.log1p(b_mean(y, 3)), XR]))

    W = {}
    for y in ALL_YEARS:
        W[("B0", y)] = capture_weights(cnt[y - 1].values.astype(float))
        W[("B3", y)] = capture_weights(b_mean(y, 3))
        W[("B5", y)] = capture_weights(b_mean(y, 5))
        W[("R", y)] = capture_weights(pred_R(y))
        W[("B3+R", y)] = capture_weights(pred_B3R(y))

    rows = []
    for y in ALL_YEARS:
        nxt = cnt[y].values.astype(float)
        row = {"year": y, "events": int(nxt.sum()),
               "status": "scored" if y in SCORED else "provisional"}
        for m in MODELS:
            row[m] = (W[(m, y)] * nxt).sum() / nxt.sum()
        rows.append(row)
    print("\nTop-10% capture by year (random = 0.100):")
    print(pd.DataFrame(rows).set_index("year").round(3).to_string())

    cap = {m: sum(W[(m, y)] * cnt[y].values for y in SCORED) for m in MODELS}
    tot = sum(cnt[y].values for y in SCORED).astype(float)
    print("\nscored events pooled over", SCORED, ":", int(tot.sum()))
    idx = rng.integers(0, N, size=(2000, N))
    tot_b = tot[idx].sum(axis=1)
    boot = {m: cap[m][idx].sum(axis=1) / tot_b for m in MODELS}
    point = {m: cap[m].sum() / tot.sum() for m in MODELS}

    print("\nPooled capture, 95% interval from resampling cells:")
    for m in MODELS:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        print(f"  {m:5s} {point[m]:.3f}  [{lo:.3f}, {hi:.3f}]")

    print("\nPaired differences (A minus B), 95% interval:")
    for a, b in [("R", "B0"), ("B3", "B0"), ("B5", "B0"), ("B3+R", "B0"),
                 ("B3", "R"), ("B3+R", "B3"), ("B5", "B3")]:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  {a:5s} - {b:3s} {point[a]-point[b]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

run("n_serious", "all serious (primary)")
run("n_novru", "serious without pedestrian or bicycle (secondary)")
