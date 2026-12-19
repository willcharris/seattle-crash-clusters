import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 60)

df = pd.read_csv("data/raw/sdot_collisions_raw.csv", low_memory=False)
print("shape:", df.shape)

for c in ["MAXSEVERITYCODE", "MAXSEVERITYDESC", "FATALITY", "SERIOUSINJURY",
          "NONSERIOUSINJURY", "PROPERTYDAMAGEONLY", "STATUS", "SOURCE",
          "SOURCEDESC", "ADDRTYPE", "EXCEPTRSNCODE", "EXCEPTRSNDESC"]:
    print("\n==", c)
    print(df[c].value_counts(dropna=False).head(15))

for c in ["INJURIES", "SERIOUSINJURIES", "FATALITIES"]:
    print("\n==", c)
    print(df[c].value_counts(dropna=False).head(8))

print("\nrows:", len(df), "| INCKEY unique:", df.INCKEY.nunique(),
      "| COLDETKEY unique:", df.COLDETKEY.nunique())
print("INCDATE sample:", df.INCDATE.head(3).tolist())
print("INCDTTM sample:", df.INCDTTM.head(3).tolist())
print("lon null:", int(df.lon.isna().sum()))

ser = (df.SERIOUSINJURIES.fillna(0) > 0).astype(int).astype(str) + "_serinj"
fat = (df.FATALITIES.fillna(0) > 0).astype(int).astype(str) + "_fatal"
print("\nMAXSEVERITYCODE vs counts:")
print(pd.crosstab(df.MAXSEVERITYCODE.astype(str), ser + "/" + fat))
