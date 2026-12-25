# SR17, stage 4: the main replay with the trend inputs. B: sensors with trends, C: the same with job history. Column A is the stored job-history model.
import sys

sys.path.insert(0, "scripts")
from replay_core import *

S = Replay("main", "s3", follow=True)
Z = [np.load(f) for f in sorted(glob.glob("work/rep/tr3/*.npz"))]
k = np.concatenate([z["n"].astype("i8") * T + z["t"] for z in Z])
P = np.concatenate([z["P"] for z in Z])
o = np.argsort(k)
k, P = k[o], P[o]
i = np.minimum(np.searchsorted(k, S.key), len(k) - 1)
hit = k[i] == S.key
old = S.P.copy()
S.P = S.P.copy()
need = np.isfinite(old[:, 0]) | np.isfinite(old[:, 3])
assert hit[need].all(), (need.sum(), (hit & need).sum())
for a, b in ((1, 0), (2, 1), (4, 2), (5, 3)):
    S.P[:, a] = np.where(hit, P[i, b], np.nan)
    assert (np.isfinite(S.P[:, a]) == np.isfinite(old[:, a])).all()
P, b, t, n = S.P, S.b, S.t, S.n
tb = np.isin(b, list(FOLDS)) & np.isfinite(P[:, 0])
uw = np.unique(WK[t[tb]])
H = len(uw)
nd = tb.sum() / 96
el = S.el[np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS))]
ew = np.searchsorted(uw, WK[el[:, 1] - S.lo - 1]).clip(0, H - 1)
shm = {(int(a), int(x)): bool(s) for a, x, s in el[:, :3]}
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
R = dict(events=len(el), node_days=float(nd))
REC = {}
for j, s in enumerate("ABC"):
    for B in (5, 50):
        A = []
        for q in FOLDS:
            v = S.val(q, P[:, 3 + j])
            w = (b == q) & np.isfinite(P[:, j])
            if v.sum() < 1e5 or w.sum() < 1e4:
                continue
            th, _, _ = S.pick(P[:, 3 + j], v, B)
            A.append((*S.run(w & (P[:, j] > th)), q))
        ix, d, e = (np.concatenate([a[x] for a in A]) for x in range(3))
        h = d == 1
        hs = np.array([shm[int(n[a]), int(x)] for a, x in zip(ix[h], e[h])], bool)
        x = np.zeros(300)
        REC[s, B] = (np.bincount(np.searchsorted(uw, WK[e[h] - S.lo - 1]).clip(0, H - 1), minlength=H) @ C.T) / (
            np.bincount(ew, minlength=H) @ C.T
        )
        for jx, _, _, q in A:
            W = np.flatnonzero((b == q) & np.isfinite(P[:, 0]))
            for y in range(300):
                x[y] += S.random(W, len(jx), rng)[0]
        R[f"{s}_{B}"] = dict(
            alerts=len(ix),
            timely=int(h.sum()),
            isolated=int((~hs).sum()),
            days=int(len(np.unique((e[h] + t0) // 96))),
            false=float(np.isin(d, (0, 3)).sum() / nd * 1000),
            chance=float(x.mean()),
            chance95=[float(v) for v in np.quantile(x, [0.025, 0.975])],
        )
for B in (5, 50):
    y = REC["C", B] - REC["A", B]
    R[f"diff_{B}"] = [float(100 * y[0]), *map(float, 100 * np.quantile(y[1:], [0.025, 0.975]))]
json.dump(R, open("work/rep/v3/trend.json", "w"), indent=1)
for k, v in R.items():
    print(k, v)
