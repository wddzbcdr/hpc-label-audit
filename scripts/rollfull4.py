import numpy as np, json, glob, pandas as pd

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
S = np.load("work/shared.npy")
o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
fl = o.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
import os, sys

NMS = sys.argv[1].split(",")
gap = np.load(os.environ["GAP"])
PW = {}
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p, columns=["node", "ts", "pw"])
    d = d[d.node != "388"]
    for n, h in d.groupby("node"):
        h = h.sort_values("ts")
        PW[int(n)] = (h.ts.values, h.pw.values)
Fs = sorted(glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz"))
wk = lambda t: (t // 86400 + 3) // 7
Z = []
for p in Fs:
    z = np.load(p)
    n = p.split("/")[-1][:-4]
    k = z["ts"] // 900 - t0
    g = ~gap[k]
    q = {a: z[a][g] for a in ("ts", "y", "rf", "idle")}
    v = np.isfinite(q["rf"])
    U = "work/rollu/" if int(n) % 3 == 0 else "work/rolluall/"
    u = np.load(U + n + ".npz")
    assert (u["ts"] == z["ts"]).all() and (u["y"] == z["y"]).all()
    q["zm"] = np.where(v, u["zm"][g], np.nan)
    q["pc"] = np.where(v, u["pc"][g], np.nan)
    r = PW[int(n)]
    i = np.searchsorted(r[0], q["ts"])
    assert (r[0][i] == q["ts"]).all()
    q["pw"] = np.where(v, -r[1][i], np.nan)
    Z.append(q)
aw = np.unique(np.concatenate([np.unique(wk(z["ts"][np.isfinite(z["rf"])])) for z in Z if np.isfinite(z["rf"]).any()]))
H = len(aw)
B = 300
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(B)]]).astype(float)
print(len(Fs), "nodes; weeks", H)
R = {}
import time

t9 = time.time()
for i, z in enumerate(Z):
    if i % 60 == 0:
        print(i, round(time.time() - t9), flush=True)
    blk = z["ts"].astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    for nm in NMS:
        f = np.isfinite(z[nm])
        sh = np.isin(z["ts"], S)
        for v, m in (("all", f), ("idle", f & z["idle"]), ("iso", f & z["idle"] & ~sh)):
            y = z["y"][m]
            if not 5 <= y.sum() <= len(y) - 50:
                continue
            # each block has its own model: compare only inside a block, pool the pairs
            num = 0
            den = 0
            w = np.searchsorted(aw, wk(z["ts"][m]))
            s = z[nm][m]
            e = np.unique(np.quantile(s, np.linspace(0, 1, 801)))
            s = np.searchsorted(e, s) if len(np.unique(s[:5000])) > 800 else s
            for b in np.unique(blk[m]):
                q = blk[m] == b
                Y = y[q]
                if not Y.any() or Y.all():
                    continue
                u = np.unique(s[q], return_inverse=True)[1]
                K = u.max() + 1
                P = np.zeros((K, H))
                N = np.zeros((K, H))
                np.add.at(P, (u[Y], w[q][Y]), 1)
                np.add.at(N, (u[~Y], w[q][~Y]), 1)
                a = P @ C.T
                bb = N @ C.T
                num = num + (a * (np.cumsum(bb, 0) - bb / 2)).sum(0)
                den = den + a.sum(0) * bb.sum(0)
            with np.errstate(all="ignore"):
                R.setdefault(nm + "_" + v, {})[i] = num / den if np.ndim(num) else np.full(B + 1, np.nan)
res = {"weeks": H, "nodes": len(Fs)}
for q, r in R.items():
    M = np.array(list(r.values()))
    b = np.nanmedian(M[:, 1:], 0)
    res[q] = [float(np.nanmedian(M[:, 0])), *map(float, np.quantile(b, [0.025, 0.975])), len(M)]
    print(q, np.round(res[q], 3))
for nm in NMS:
    a, b = R[nm + "_all"], R[nm + "_idle"]
    c = [n for n in a if n in b]
    z = np.nanmedian(np.array([a[n] for n in c]), 0) - np.nanmedian(np.array([b[n] for n in c]), 0)
    res[nm + "_diff"] = [float(z[0]), *map(float, np.quantile(z[1:], [0.025, 0.975]))]
    print(nm, "diff", np.round(res[nm + "_diff"], 3))
json.dump(res, open("work/rollfull4_" + "_".join(NMS) + "_r" + os.environ["TH"] + ".json", "w"), indent=1)
