import pandas as pd, numpy as np, glob, json

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
o = np.unpackbits(np.asarray(O), axis=1)[:, :T].astype(bool)
fl = o.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
A = pd.concat([pd.read_parquet(p) for p in glob.glob("results/months/*.parquet")])
A["k"] = A.ts // 900 - t0
print(len(A), A.hw.mean())
H = pd.concat([pd.read_parquet(p) for p in glob.glob("work/hwt/*.parquet")])
H = H[H.node != 388]
CT = ["sys::rvitals", "bmc::events"]
H["ct"] = H.description.isin(CT)
q = H.groupby(["node", "ts"]).agg(nt=("description", "size"), nc=("ct", "sum")).reset_index()
q["cls"] = np.where(q.nt >= 4, 1, np.where(q.nc == q.nt, 2, 3))
A = A.merge(q[["node", "ts", "cls"]], on=["node", "ts"], how="left")
A["cls"] = A.cls.fillna(0).astype(int)
print(A[~A.shared].cls.value_counts(normalize=True).round(3).to_dict(), "vs hw flag", ((A.cls > 0) == A.hw).mean())
print(H.merge(A[(A.cls == 3) & ~A.shared][["node", "ts"]], on=["node", "ts"]).description.value_counts().to_dict())
G = {n: g for n, g in A.groupby("node")}


def auc(y, s):
    r = pd.Series(s).rank().values
    p = y.sum()
    return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


R = {}
rng = np.random.default_rng(0)
D = {}


def add(nm, n, k, y, s):
    if n not in G:
        return
    g = G[n]
    hw = np.zeros(T, int)
    sh = np.zeros(T, bool)
    kk = g.k.values
    ok = (kk >= 0) & (kk < T)
    hw[kk[ok]] = g.cls.values[ok]
    sh[kk[ok & g.shared.values]] = 1
    base = ~gap[k] & ~o[n, k]
    neg = base & ~y
    pos = base & y & ~sh[k]
    if neg.sum() < 50:
        return
    for v, p in (
        ("none", pos & (hw[k] == 0)),
        ("off", pos & (hw[k] == 1)),
        ("ctrl", pos & (hw[k] == 2)),
        ("specific", pos & (hw[k] == 3)),
    ):
        if p.sum() >= 5:
            m = neg | p
            R.setdefault(nm + "_" + v, {})[n] = auc(p[m], s[m])
            D.setdefault(nm + "_" + v, []).append(p.sum())


for p in glob.glob("work/red/*.npz"):
    b = p.split("/")[-1][:-4]
    if not b.isdigit() or b == "388":
        continue
    z = np.load(p)
    k = z["ts"] // 900 - t0
    for nm in ("zm", "pca", "rf"):
        if nm in z:
            add(nm + "_test", int(b), k, z["y"] > 0, np.nan_to_num(z[nm]))
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p)
    d = d[np.isfinite(d.lab) & (d.node != "388")]
    for n, g in d.groupby("node"):
        k = g.ts.values // 900 - t0
        q = (k >= 0) & (k < T)
        w = g.pw.values
        f = np.isfinite(w) & q
        add("power_full", int(n), k[f], g.lab.values[f] > 0, -w[f])
        add("missing_full", int(n), k[q], g.lab.values[q] > 0, np.isnan(w[q]).astype(float))
res = {}
for q, r in sorted(R.items()):
    v = np.array(list(r.values()))
    b = np.median(rng.choice(v, (2000, len(v))), 1)
    res[q] = [float(np.median(v)), *map(float, np.quantile(b, [0.025, 0.975])), len(v), int(np.sum(D[q]))]
    print(q, np.round(res[q], 3))
json.dump(res, open("work/hwsplit2.json", "w"), indent=1)
