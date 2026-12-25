import pandas as pd, numpy as np, glob

D = pd.concat([pd.read_parquet(p, columns=["ts", "lab", "node"]) for p in glob.glob("work/red/rack_*.parquet")])
D = D[D.lab.notna()]
D["b"] = D.lab > 0
g = D.groupby("ts").b.agg(["mean", "size"])
g = g[g["size"] >= 0.5 * g["size"].max()]
np.save("work/shared.npy", g.index[g["mean"] >= 0.1].values)
g.to_parquet("work/fleet_frac.parquet")
print(D.node.nunique(), (g["mean"] >= 0.1).sum())
