import datetime
from pathlib import Path
import duckdb

REL = "2026-12-16.0"
base = f"s3://overturemaps-us-west-2/release/{REL}"
seg = f"{base}/theme=transportation/type=segment/*"
div = f"{base}/theme=divisions/type=division_area/*"

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
bnd_path = (out / "seattle_boundary.parquet").as_posix()
seg_path = (out / "overture_segments_seattle.parquet").as_posix()

con = duckdb.connect()
con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")

# 1. boundary
con.execute(f"""
COPY (
  SELECT id, names.primary AS name, region, geometry
  FROM read_parquet('{div}', hive_partitioning=1)
  WHERE country = 'US' AND names.primary = 'Seattle'
) TO '{bnd_path}' (FORMAT PARQUET)
""")
n_b = con.execute(f"SELECT COUNT(*) FROM read_parquet('{bnd_path}')").fetchone()[0]
print("boundary rows saved:", n_b)

# 2. segments touching the boundary
con.execute(f"CREATE TABLE b AS SELECT geometry FROM read_parquet('{bnd_path}')")
con.execute(f"""
COPY (
  SELECT s.id, s.subtype, s.class, s.subclass,
         len(s.connectors) AS n_connectors,
         len(s.speed_limits) AS n_speed_entries,
         s.speed_limits[1].max_speed.value AS max_speed_value,
         s.speed_limits[1].max_speed.unit AS max_speed_unit,
         s.names.primary AS name,
         s.geometry
  FROM read_parquet('{seg}', hive_partitioning=1) s
  WHERE s.bbox.xmax > -122.46 AND s.bbox.xmin < -122.22
    AND s.bbox.ymax > 47.48 AND s.bbox.ymin < 47.74
    AND s.subtype = 'road'
    AND ST_Intersects(s.geometry, (SELECT geometry FROM b))
) TO '{seg_path}' (FORMAT PARQUET)
""")

Path(out / "overture_release.txt").write_text(
    f"release={REL}\nextracted={datetime.date.today()}\n")

print("\nsegments saved by class:")
print(con.execute(f"""
  SELECT class, COUNT(*) AS n,
         SUM(CASE WHEN n_speed_entries > 0 THEN 1 ELSE 0 END) AS with_speed
  FROM read_parquet('{seg_path}') GROUP BY class ORDER BY n DESC
""").df().to_string())

print("\ntop speed values per class (value, unit, count):")
print(con.execute(f"""
  SELECT * FROM (
    SELECT class, max_speed_value AS v, max_speed_unit AS u, COUNT(*) AS n,
           ROW_NUMBER() OVER (PARTITION BY class ORDER BY COUNT(*) DESC) AS rk
    FROM read_parquet('{seg_path}')
    WHERE class IN ('motorway','trunk','primary','secondary','tertiary',
                    'unclassified','residential')
    GROUP BY class, v, u
  ) WHERE rk <= 4 ORDER BY class, rk
""").df().to_string())

print("\nfiles:")
for p in out.glob("*.parquet"):
    print(p.name, round(p.stat().st_size / 1e6, 1), "MB")
