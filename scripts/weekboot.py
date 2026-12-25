# median per-node AUC with whole weeks resampled jointly for all nodes; weighted AUC with ties at half
import numpy as np, json, glob, sys
from multiprocessing import Pool

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
S = np.load("work/shared.npy")
o = np.unpackbits(np.asarray(O), axis=1)[:, :T].astype(bool)
fl = o.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
F = [p for p in sorted(glob.glob("work/red/*.npz")) if p.split("/")[-1][:-4].isdigit() and "/388." not in p]
W0, W1 = 2**31, 0
wk = lambda ts: (ts // 86400 + 3) // 7
B = 1000
rng = np.random.default_rng(0)
allw = np.unique(np.concatenate([np.unique(wk(np.load(p)["ts"])) for p in F]))
C = np.array([np.bincount(rng.integers(0, len(allw), len(allw)), minlength=len(allw)) for _ in range(B)])
C = np.vstack([np.ones(len(allw)), C]).astype(float)


def one(p):
    z = np.load(p)
    n = int(p.split("/")[-1][:-4])
    k = z["ts"] // 900 - t0
    g = ~gap[k]
    idle = ~o[n, k]
    sh = np.isin(z["ts"], S)
    y = z["y"] > 0
    w = np.searchsorted(allw, wk(z["ts"]))
    r = {}
    for nm, s in (("pw", -z["pw"]), ("rf", z["rf"] if "rf" in z else None), ("zm", z["zm"]), ("pca", z["pca"])):
        if s is None:
            continue
        s = np.nan_to_num(s)
        for v, m in (("all", g), ("idle", g & idle), ("iso", g & idle & ~sh)):
            Y = y[m]
            if not 5 <= Y.sum() <= len(Y) - 50:
                continue
            sm = s[m]
            i = np.argsort(sm)
            u = np.unique(sm, return_inverse=True)[1]
            q = w[m]
            L = u.max() + 1
            out = []

            for c in C:
                x = c[q]
                a = np.bincount(u[Y], x[Y], L)
                b = np.bincount(u[~Y], x[~Y], L)
                A, Bn = a.sum(), b.sum()
                out.append((a * (np.cumsum(b) - b / 2)).sum() / (A * Bn) if A > 0 and Bn > 0 else np.nan)
            r[nm + "_" + v] = out
    return r


if __name__ == "__main__":
    k = int(sys.argv[1])
    F2 = F[::k]
    with Pool(1) as po:
        R = po.map(one, F2, chunksize=4)
    res = {"weeks": len(allw), "nodes": len(F2)}
    for q in sorted({a for r in R for a in r}):
        M = np.array([r[q] for r in R if q in r])
        b = np.nanmedian(M[:, 1:], 0)
        res[q] = [float(np.median(M[:, 0])), *map(float, np.nanquantile(b, [0.025, 0.975])), len(M)]
        print(q, np.round(res[q], 3))
    for nm in ("pw", "rf", "zm", "pca"):
        M = [(r[nm + "_all"], r[nm + "_idle"]) for r in R if nm + "_all" in r and nm + "_idle" in r]
        X = np.array([m[0] for m in M])
        Y = np.array([m[1] for m in M])
        b = np.nanmedian(X[:, 1:], 0) - np.nanmedian(Y[:, 1:], 0)
        res[nm + "_diff"] = [
            float(np.median(X[:, 0]) - np.median(Y[:, 0])),
            *map(float, np.nanquantile(b, [0.025, 0.975])),
            float((b <= 0).mean()),
        ]
        print(nm, "diff all-idle", np.round(res[nm + "_diff"], 3))
    json.dump(res, open(f"work/weekboot_{k}.json", "w"), indent=1)
