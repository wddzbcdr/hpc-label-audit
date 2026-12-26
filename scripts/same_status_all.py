# SR23: median node AUC among pairs with the same recorded job status, for all six scores of Table 3, with weekly intervals
import sys, glob, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

W = "work/"
t0 = json.load(open(W + "occ.json"))["t0"]
gap = np.load(W + "gapr5.npy")
wk = lambda t: (t // 86400 + 3) // 7
NAMES = ("pw", "rf", "gb", "lr", "zm", "pc")
PW = {}


def one(p):
    n = int(p.split("/")[-1][:-4])
    z = np.load(p)
    k = np.isfinite(z["rf"]) & ~gap[z["ts"] // 900 - t0]
    ts, y, idle = z["ts"][k], z["y"][k], z["idle"][k]
    if y.sum() < 5 or (~y).sum() < 50:
        return None
    u = np.load(W + f"roll{'u' if n % 3 == 0 else 'uall'}/{n}.npz")
    o = np.load(W + f"strict/rollother/{n}.npz")
    r = PW[n]
    s = dict(rf=z["rf"][k], zm=u["zm"][k], pc=u["pc"][k], gb=o["gb"], lr=o["lr"], pw=-r[1][np.searchsorted(r[0], ts)])
    w, b = wk(ts), ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    out = []
    for q in np.unique(b):
        for job in (False, True):
            m = (b == q) & (idle == (not job))
            a, e = np.flatnonzero(m & y), np.flatnonzero(m & ~y)
            if not len(a) or not len(e):
                continue
            uw = np.unique(np.r_[w[a], w[e]])
            K = len(uw)
            ia, ie = np.searchsorted(uw, w[a]), np.searchsorted(uw, w[e])
            N = np.outer(np.bincount(ia, minlength=K), np.bincount(ie, minlength=K)).astype(float)
            U = {}
            for nm in NAMES:
                v = s[nm]
                U[nm] = np.zeros((K, K))
                for j in range(K):
                    x = np.sort(v[e[ie == j]])
                    if len(x):
                        U[nm][:, j] = np.bincount(ia, (np.searchsorted(x, v[a], "left") + np.searchsorted(x, v[a], "right")) / 2, minlength=K)
            out.append((uw, N, U))
    return out


if __name__ == "__main__":
    for p in glob.glob(W + "red/rack_*.parquet"):
        d = pd.read_parquet(p, columns=["node", "ts", "pw"])
        for n, h in d.groupby("node"):
            h = h.sort_values("ts")
            PW[int(n)] = (h.ts.values, h.pw.values)
    F = sorted(glob.glob(W + "roll/*.npz") + glob.glob(W + "rollall/*.npz"))
    with ProcessPoolExecutor(2) as ex:  # forks, so PW is shared
        Z = [z for z in ex.map(one, F, chunksize=8) if z]
    aw = np.unique(np.concatenate([u for z in Z for u, _, _ in z]))
    rng = np.random.default_rng(23)
    C = np.vstack([np.ones(len(aw)), [np.bincount(rng.integers(0, len(aw), len(aw)), minlength=len(aw)) for _ in range(1000)]])
    R = dict(weeks=len(aw))
    for nm in NAMES:
        A = []
        for z in Z:
            u = n = 0
            for uw, N, U in z:
                c = C[:, np.searchsorted(aw, uw)]
                u, n = u + ((c @ U[nm]) * c).sum(1), n + ((c @ N) * c).sum(1)
            with np.errstate(all="ignore"):
                A.append(u / n)
        m = np.nanmedian(np.array(A), 0)
        R[nm] = [float(m[0]), *(float(x) for x in np.quantile(m[1:], [0.025, 0.975]))]
        print(nm, R[nm], flush=True)
    R["nodes"] = len(A)
    json.dump(R, open("results/same_status_all.json", "w"), indent=1)
