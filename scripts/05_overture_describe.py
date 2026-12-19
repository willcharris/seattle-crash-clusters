import duckdb

REL = "2026-12-16.0"
path = f"s3://overturemaps-us-west-2/release/{REL}/theme=transportation/type=segment/*"
print("release:", REL)

con = duckdb.connect()
con.execute("INSTALL spatial; INSTALL httpfs; LOAD spatial; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")

desc = con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{path}', hive_partitioning=1)"
).df()
desc["column_type"] = desc.column_type.str.slice(0, 110)
print(desc[["column_name", "column_type"]].to_string())

q = f"""
SELECT subtype, class, COUNT(*) AS n
FROM read_parquet('{path}', hive_partitioning=1)
WHERE bbox.xmin > -122.45 AND bbox.xmax < -122.22
  AND bbox.ymin > 47.48 AND bbox.ymax < 47.75
GROUP BY ALL
ORDER BY n DESC
LIMIT 30
"""
try:
    print("\nsegments in Seattle bbox by subtype and class:")
    print(con.execute(q).df().to_string())
except Exception as e:
    print("count query failed:", e)
