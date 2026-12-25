import pandas as pd, numpy as np, sys

d = pd.read_parquet("work/m100/388.parquet")
print(d.shape)
print(list(d.columns)[:12], list(d.columns)[-8:])
print(d.dtypes.value_counts())
print(d.head(3).T.tail(6))
for c in d.columns:
    if "nagios" in c.lower() or "label" in c.lower() or c == "value":
        print(c, d[c].value_counts(dropna=False).to_dict())
print(d.index[:3])
print(d.isna().mean().describe())
