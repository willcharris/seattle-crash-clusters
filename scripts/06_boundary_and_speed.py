import duckdb

REL = "2026-12-16.0"
base = f"s3://overturemaps-us-west-2/release/{REL}"
seg = f"{base}/theme=transportation/type=segment/*"
div = f"{base}/theme=divisions/type=division_area/*"

con = duckdb.connect()
con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")

print("release:", REL)
print("\n== Seattle boundary candidates ==")
q1 = f"""
SELECT id, subtype, class, names.primary AS name, country, region,
       ST_XMin(geometry) AS xmin, ST_YMin(geometry) AS ymin,
       ST_XMax(geometry) AS xmax, ST_YMax(geometry) AS ymax
FROM read_parquet('{div}', hive_partitioning=1)
WHERE country = 'US' AND names.primary = 'Seattle'
"""
try:
    print(con.execute(q1).df().to_string())
except Exception as e:
    print("boundary query failed:", e)

print("\n== speed limit coverage, motor-vehicle classes, Seattle bbox ==")
q2 = f"""
SELECT class, COUNT(*) AS n,
       SUM(CASE WHEN speed_limits IS NOT NULL AND len(speed_limits) > 0
                THEN 1 ELSE 0 END) AS with_speed
FROM read_parquet('{seg}', hive_partitioning=1)
WHERE bbox.xmin > -122.45 AND bbox.xmax < -122.22
  AND bbox.ymin > 47.48 AND bbox.ymax < 47.75
  AND subtype = 'road'
  AND class IN ('motorway','trunk','primary','secondary','tertiary',
                'unclassified','residential','living_street','service')
GROUP BY class
ORDER BY n DESC
"""
try:
    print(con.execute(q2).df().to_string())
except Exception as e:
    print("speed query failed:", e)
