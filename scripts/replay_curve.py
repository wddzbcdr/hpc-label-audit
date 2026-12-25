# SR6: measured false-alert rate against recall, thresholds frozen on the validation block (main) or taken on the test block (diagnosis only). Weekly bootstrap for all nodes at once.
import sys

sys.path.insert(0, "scripts")
from replay_core import *

win = sys.argv[1] if len(sys.argv) > 1 else "main"
S = Replay(win, follow=True)
P, b = S.P, S.b
TG = (1, 2, 5, 10, 20, 50, 100)
tb = np.isin(b, list(FOLDS)) & np.isfinite(P[:, 0])
uw = np.unique(WK[S.t[tb]])
H = len(uw)
nd = np.bincount(np.searchsorted(uw, WK[S.t[tb]]), minlength=H) / 96
el = S.el
fb = BLK[el[:, 1] - S.lo - 1]
el = el[np.isin(fb, list(FOLDS))]
we = np.searchsorted(uw, WK[el[:, 1] - S.lo - 1]).clip(0, H - 1)
ne = np.bincount(we, minlength=H).astype(float)
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
cnt = lambda x: np.bincount(np.searchsorted(uw, WK[x]).clip(0, H - 1), minlength=H).astype(float)
R = dict(win=win, weeks=H, events=len(el), nd=float(nd.sum()))
V = {}
q = lambda x: [float(x[0]), *[float(v) for v in np.nanquantile(x[1:], [0.025, 0.975])]]
for i, s in enumerate("ABC"):
    for B in TG:
        for how_ in ("frozen", "same"):
            f = np.zeros(H)
            h = np.zeros(H)
            dy = set()
            sm = 0
            ht = 0
            for k in FOLDS:
                w = (b == k) & np.isfinite(P[:, i])
                v = S.val(k, P[:, 3 + i]) if how_ == "frozen" else w
                sv = P[:, 3 + i] if how_ == "frozen" else P[:, i]
                if v.sum() < 1e5 or w.sum() < 1e4:
                    continue
                th = S.pick(sv, v, B)[0]
                ix, d, e = S.run(w & (P[:, i] > th))
                f += cnt(S.t[ix][np.isin(d, (0, 3))])
                g = d == 1
                h += cnt(S.t[ix][g])
                ht += int(g.sum())
                sm += int(sh[e[g]].sum())
                dy |= set(((e[g] + t0) // 96).tolist())
            V[s, B, how_] = (f, h)
            R[f"{s}_{B}_{how_}"] = dict(
                false=q((C @ f) / (C @ nd) * 1000),
                recall=q((C @ h) / (C @ ne) * 100),
                timely=ht,
                days=len(dy),
                shared=sm,
            )
for B in TG:
    for x, y in (("C", "A"), ("B", "A")):
        R[f"diff_{x}_{y}_{B}"] = dict(
            recall=q((C @ (V[x, B, "frozen"][1] - V[y, B, "frozen"][1])) / (C @ ne) * 100),
            false=q((C @ (V[x, B, "frozen"][0] - V[y, B, "frozen"][0])) / (C @ nd) * 1000),
        )
json.dump(R, open(f"work/rep/v3/curve_{win}.json", "w"), indent=1)
for k, v in R.items():
    print(
        k,
        v
        if not isinstance(v, dict)
        else {a: ([round(z, 2) for z in c] if isinstance(c, list) else c) for a, c in v.items()},
    )
