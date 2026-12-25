import numpy as np, glob, json, pandas as pd

A = pd.concat([pd.read_parquet(p, columns=["node", "ts"]) for p in glob.glob("results/months/*.parquet")])
J = json.load(open("work/occ.json"))
gap = np.load("work/gapr5.npy")
t0 = J["t0"]
kept = 0
fs = glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz")
A = A[A.node.isin([int(f.split("/")[-1][:-4]) for f in fs])]
b = A.ts.values.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
k = (b >= 153) & ~gap[A.ts.values // 900 - t0]
tot = int(k.sum())
for f in fs:
    z = np.load(f)
    t = z["ts"]
    kept += int((z["y"] & np.isfinite(z["rf"]) & ~gap[t // 900 - t0]).sum())
r = dict(anomalous=tot, scored=kept, dropped=1 - kept / tot, nodes=len(fs))
print(r)
json.dump(r, open("results/readthrough_c.json", "w"))
