# isolated onsets with a NODE_FAIL job on the node, all months against weeks with a nearly complete job table; job share of anomalous and normal samples likewise
import numpy as np, pandas as pd, json, glob

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
g5 = np.load("work/gapr5.npy")
g0 = np.load("work/gap0.npy")
o = pd.read_parquet("work/iso_on.parquet")
NF = np.load("work/nodefail.npy")
fk = {(int(n), int(e) // 3600) for n, _, e, _ in NF}
o["nf"] = [any((int(a), int(b) // 3600 + z) in fk for z in (-1, 0, 1)) for a, b in zip(o.n, o.ts)]
k = o.ts.values // 900 - t0
o["ok"] = ~g5[k]
R = dict(
    all=dict(n=len(o), nf=float(o.nf.mean()), busy=float(o.before.mean())),
    clean=dict(n=int(o.ok.sum()), nf=float(o.nf[o.ok].mean()), busy=float(o.before[o.ok].mean())),
)
O = np.load("work/occ.npy", mmap_mode="r")
c = np.zeros((2, 2, 2))
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    d = pd.read_parquet(p, columns=["node", "ts", "lab"])
    d = d[d.lab.notna() & (d.node != "388")]
    for n, x in d.groupby("node", observed=True):
        k = x.ts.values // 900 - t0
        q = (k >= 0) & (k < T)
        k = k[q]
        y = x.lab.values[q] > 0
        b = np.unpackbits(np.asarray(O[int(n)]))[:T].astype(bool)[k]
        for i, g in enumerate((g0, g5)):
            m = ~g[k]
            for yy in (0, 1):
                c[i, yy] += [b[m & (y == yy)].sum(), (m & (y == yy)).sum()]
for i, s in enumerate(("all", "clean")):
    R[s]["busy_normal"] = float(c[i, 0, 0] / c[i, 0, 1])
    R[s]["busy_anom"] = float(c[i, 1, 0] / c[i, 1, 1])
print(R)
json.dump(R, open("work/nfclean.json", "w"))
