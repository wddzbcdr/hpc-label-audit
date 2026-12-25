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
    hw = np.zeros(T, bool)
    sh = hw.copy()
    kk = g.k.values
    ok = (kk >= 0) & (kk < T)
    hw[kk[ok & g.hw.values]] = 1
    sh[kk[ok & g.shared.values]] = 1
    base = ~gap[k] & ~o[n, k]
    neg = base & ~y
    pos = base & y & ~sh[k]
    if neg.sum() < 50:
        return
    for v, p in (("hw", pos & hw[k]), ("nohw", pos & ~hw[k])):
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
for nm in ("zm_test", "rf_test", "pca_test", "power_full"):
    c = [n for n in R[nm + "_hw"] if n in R[nm + "_nohw"]]
    x = np.array([R[nm + "_hw"][n] - R[nm + "_nohw"][n] for n in c])
    print(nm, "paired", len(c), np.median(x).round(3) if len(x) else None)
json.dump(res, open("work/hwsplit.json", "w"), indent=1)
