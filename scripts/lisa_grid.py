import glob, numpy as np, pandas as pd, time

s = time.time()
lab = np.load("work/lisa_lab.npz")
t0 = int(lab["t0"])
row = {str(n): i for i, n in enumerate(lab["N"])}
N, T = lab["busy"].shape
fs = sorted(glob.glob("work/lisaf/*.parquet"))
c = [
    x
    for x in pd.read_parquet(fs[0]).columns
    if x not in ("node", "t", "n", "node_boot_time_seconds", "node_context_switches_total", "node_intr_total")
]
A = np.zeros((N, T, len(c)), "f4")
M = np.zeros((N, T, len(c)), "u1")
seen = np.zeros((N, T), bool)
for j, f in enumerate(fs):  # mean over files that hold the same node and slot
    d = pd.read_parquet(f)
    d["i"] = d.node.astype(str).map(row)
    d = d[d.i.notna()]
    k = d.t.values - t0
    g = (k >= 0) & (k < T)
    i = d.i.values[g].astype(int)
    k = k[g]
    v = d[c].values[g].astype("f4")
    o = np.isfinite(v)
    np.add.at(A, (i, k), np.where(o, v, 0))
    np.add.at(M, (i, k), o.astype("u1"))
    seen[i, k] = 1
    if j == 20:
        print(j, time.time() - s, flush=True)
with np.errstate(all="ignore"):
    A /= M
A[M == 0] = np.nan
np.save("work/lisa_X.npy", A)
np.savez("work/lisa_seen.npz", seen=seen, c=np.array(c))
print(len(fs), time.time() - s, A.shape, np.isfinite(A).mean((0, 1)).round(2))
