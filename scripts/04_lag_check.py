import pandas as pd

pd.set_option("display.width", 200)
df = pd.read_csv("data/raw/sdot_collisions_raw.csv", low_memory=False)
print("ADDDTTM sample:", df.ADDDTTM.head(3).tolist())
print("MODDTTM sample:", df.MODDTTM.head(3).tolist())

inc = pd.to_datetime(df.INCDATE, unit="ms", utc=True)
a = df.ADDDTTM
if pd.api.types.is_numeric_dtype(a):
    add = pd.to_datetime(a, unit="ms", utc=True)
else:
    add = pd.to_datetime(a, errors="coerce", format="mixed", utc=True)
print("ADDDTTM range:", add.min(), "to", add.max())
print("ADDDTTM distinct dates:", add.dt.date.nunique())

df["year"] = inc.dt.tz_convert("America/Los_Angeles").dt.year
df["lag_days"] = (add - inc).dt.days
df["A"] = pd.to_numeric(df.MAXSEVERITYCODE, errors="coerce") >= 3

s = df[df.A & (df.year >= 2018)]
g = s.groupby("year").lag_days
out = pd.DataFrame({
    "n": g.size(),
    "median": g.median(),
    "p90": g.quantile(0.9),
    "p99": g.quantile(0.99),
    "pct_over_90d": (g.apply(lambda x: (x > 90).mean()) * 100).round(1),
    "pct_over_365d": (g.apply(lambda x: (x > 365).mean()) * 100).round(1),
})
print("\nLag from incident to ADDDTTM, serious (A) rows:\n", out)
