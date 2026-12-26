# SR24: Table S2 again, median rack AUC with intervals that resample the test weeks for all racks at once
import glob, json, numpy as np
from concurrent.futures import ProcessPoolExecutor

DRAWS = 500


def one(p):
    z = np.load(p)
    w = (z["ts"] // 86400 + 3) // 7
    q = ~z["bad"]
    out = {}
    for h in (1, 6, 24):
        y = z[f"y_{h}"]
        for name, s, m in (
            ("all", z[f"all_{h}"], np.ones(len(y), bool)),
            ("last", z["bad"].astype("f4"), np.ones(len(y), bool)),
            ("onset", z[f"normal_{h}"], q),
            ("onset_unshared", z[f"normal_{h}"], q & ~(y & z["shared"])),
        ):
            # counts by score value and week, so that a draw of weeks is a matrix product; scores are cut to 2,000 quantile bins
            v = s[m]
            u = np.unique(np.quantile(v, np.linspace(0, 1, 2001)))
            v = np.searchsorted(u, v)
            uw, k = np.unique(w[m], return_inverse=True)
            P = np.zeros((len(u) + 1, len(uw)))
            N = P.copy()
            t = y[m]
            np.add.at(P, (v[t], k[t]), 1)
            np.add.at(N, (v[~t], k[~t]), 1)
            out[name, h] = (uw, P, N)
    return p.split("/")[-1][:-4], out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        Z = dict(ex.map(one, sorted(glob.glob("work/antic_scores/*.npz"))))
    W = np.unique(np.concatenate([o["all", 1][0] for o in Z.values()]))
    rng = np.random.default_rng(24)
    C = np.vstack([np.ones(len(W)), [np.bincount(rng.integers(0, len(W), len(W)), minlength=len(W)) for _ in range(DRAWS)]])
    R = dict(racks=len(Z), weeks=len(W))
    for key in next(iter(Z.values())):
        A = []
        for o in Z.values():
            uw, P, N = o[key]
            c = C[:, np.searchsorted(W, uw)].T
            a, b = P @ c, N @ c
            with np.errstate(all="ignore"):
                A.append((a * (np.cumsum(b, 0) - b / 2)).sum(0) / (a.sum(0) * b.sum(0)))
        m = np.nanmedian(np.array(A), 0)
        R["%s_%d" % key] = [float(m[0]), *(float(x) for x in np.nanquantile(m[1:], [0.025, 0.975]))]
    json.dump(R, open("results/antic_week_ci.json", "w"), indent=1)
    print(json.dumps(R, indent=1))
