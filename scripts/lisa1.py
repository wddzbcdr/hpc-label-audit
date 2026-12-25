import pandas as pd, numpy as np, glob, re

d = pd.concat(
    [pd.read_parquet(f) for f in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")], ignore_index=True
)
print(
    d.start_date.min(),
    d.end_date.max(),
    d.nodetypes.value_counts().head(8).to_dict(),
    d.numnodes.value_counts().head(4).to_dict(),
)
f = d[d.state == "NODE_FAIL"].copy()
print(f.head(6).to_string())
f["end"] = pd.to_datetime(f.end_date)
f["b"] = f.end.dt.floor("15min")
print("fail nodes strings", f.node.str.contains(r"\[|,").mean(), f.node.nunique())
g = f.groupby("b").agg(j=("id", "size"), n=("node", "nunique")).sort_values("n", ascending=False)
print(g.head(15))
print(
    "bins",
    len(g),
    "share of failed nodes in bins with >=10 nodes",
    g.n[g.n >= 10].sum() / g.n.sum(),
    ">=34",
    g.n[g.n >= 34].sum() / g.n.sum(),
)
print(f.end.dt.dayofweek.value_counts().to_dict())
