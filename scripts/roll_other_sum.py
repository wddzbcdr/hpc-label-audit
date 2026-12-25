# SR13: medians with weekly intervals, and the four-cell split of Eq. 1, for the forest (check against Table 3), gradient boosting and logistic regression on the same samples
import numpy as np, json, glob
from concurrent.futures import ProcessPoolExecutor

W = "work/"
t0 = json.load(open(W + "occ.json"))["t0"]
S = np.load(W + "shared.npy")
gap = np.load(W + "gapr5.npy")
wk = lambda t: (t // 86400 + 3) // 7
B = 300
NM = ("rf", "gb", "lr")


def load(p):
    n = int(p.split("/")[-1][:-4])
    z = np.load(p)
    o = np.load(W + f"roll{'' if n % 3 == 0 else 'all'}/{n}.npz")
    k = np.isfinite(o["rf"]) & ~gap[o["ts"] // 900 - t0]
    assert k.sum() == len(z["gb"]) and (
        "ts" not in z or ((z["ts"] == o["ts"][k]).all() and (z["y"] == o["y"][k]).all())
    )
    return (
        dict(n=n, ts=o["ts"][k], y=o["y"][k], idle=o["idle"][k], rf=o["rf"][k], gb=z["gb"], lr=z["lr"])
        if k.any()
        else None
    )


def weeks(p):
    z = load(p)
    return np.unique(wk(z["ts"])) if z else np.array([], int)


def init(a):
    global aw, C, H
    aw = a
    H = len(a)
    rng = np.random.default_rng(0)
    C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(B)]]).astype(float)


def one(p):
    z = load(p)
    R = {}
    CE = {}
    if z is None:
        return None
    blk = z["ts"].astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    w = np.searchsorted(aw, wk(z["ts"]))
    sh = np.isin(z["ts"], S)
    y = z["y"]
    idle = z["idle"]
    for nm in NM:
        s = z[nm]
        assert np.isfinite(s).all()
        e = np.unique(np.quantile(s, np.linspace(0, 1, 801)))
        s = np.searchsorted(e, s)
        for v, m in (("all", np.ones(len(y), bool)), ("idle", idle), ("iso", idle & ~sh)):
            if not 5 <= y[m].sum() <= m.sum() - 50:
                continue
            num = den = 0
            for b in np.unique(blk[m]):
                q = m & (blk == b)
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
                R[nm + "_" + v] = num / den if np.ndim(num) else np.full(B + 1, np.nan)
        if 5 <= y.sum() <= len(y) - 50:
            win = np.zeros((2, 2))
            pr = np.zeros((2, 2))
            for b in np.unique(blk):
                for a in (0, 1):
                    for c in (0, 1):
                        p_ = s[(blk == b) & y & (idle == (a == 0))]
                        q = np.sort(s[(blk == b) & ~y & (idle == (c == 0))])
                        if len(p_) and len(q):
                            win[a, c] += ((np.searchsorted(q, p_, "left") + np.searchsorted(q, p_, "right")) / 2).sum()
                            pr[a, c] += len(p_) * len(q)
            if pr.sum():
                CE[nm] = (win - 0.5 * pr) / pr.sum()
    return R, CE


if __name__ == "__main__":
    F = sorted(glob.glob(W + "strict/rollother/*.npz"))
    with ProcessPoolExecutor(4) as ex:
        a = np.unique(np.concatenate(list(ex.map(weeks, F, chunksize=20))))
    with ProcessPoolExecutor(4, initializer=init, initargs=(a,)) as ex:
        Z = [z for z in ex.map(one, F, chunksize=8) if z]
    res = dict(nodes=len(Z), weeks=len(a))
    for nm in NM:
        Q = {}
        for v in ("all", "idle", "iso"):
            M = np.array([r[f"{nm}_{v}"] for r, _ in Z if f"{nm}_{v}" in r])
            b = np.nanmedian(M, 0)
            Q[v] = b
            res[f"{nm}_{v}"] = [float(b[0]), *map(float, np.quantile(b[1:], [0.025, 0.975])), len(M)]
        d = Q["all"] - Q["idle"]
        res[nm + "_drop"] = [float(d[0]), *map(float, np.quantile(d[1:], [0.025, 0.975]))]
        m = np.mean([c[nm] for _, c in Z if nm in c], 0)
        res[nm + "_share"] = float(m[0, 1] / m.sum())
        res[nm + "_mean"] = float(0.5 + m.sum())
    print(json.dumps(res, indent=0))
    json.dump(res, open(W + "strict/roll_other.json", "w"), indent=1)
