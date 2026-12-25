# SR15: the main replay with the week rule of the paper ('kept', a check), with every week ('all'), and with weeks whose previous week passed the rule ('prev')
import sys

sys.path.insert(0, "scripts")
from replay_core import *
import replay_core as RC
from concurrent.futures import ProcessPoolExecutor


def build(mode):
    S = Replay("main", "s3", follow=True)
    Z = [np.load(f) for f in sorted(glob.glob("work/rep/wk/*.npz"))]
    n = np.concatenate([z["n"] for z in Z]).astype("i8")
    t = np.concatenate([z["t"] for z in Z]).astype("i8")
    P = np.concatenate([z["P"] for z in Z])
    op = np.empty(len(n), bool)
    o = np.argsort(n * T + t, kind="stable")
    n, t, P = n[o], t[o], P[o]
    st = np.searchsorted(n, np.unique(n), "left")
    en = np.r_[st[1:], len(n)]
    for a, b in zip(st, en):
        ob = S.ob[int(n[a])][0]
        c = np.r_[0, np.cumsum(ob, dtype="i4")]
        x = t[a:b]
        op[a:b] = c[np.minimum(x + 2 + S.hi, T)] - c[np.minimum(x + 1, T)] != S.hi + 1
    N = np.concatenate([S.n, n])
    X = np.concatenate([S.t, t])
    P = np.concatenate([S.P[:, :6], P])
    op = np.concatenate([S.op, op])
    ex = np.r_[np.zeros(len(S.n), bool), np.ones(len(n), bool)]
    g5 = np.load("work/gapr5.npy")
    g0 = np.load("work/gap0.npy")
    wk = np.unique(WK)
    ok = {w: bool((~g5[WK == w]).any()) for w in wk}
    prev = np.array([ok.get(w - 1, False) for w in wk])[np.searchsorted(wk, WK)]
    k = {"kept": ~ex, "all": np.ones(len(N), bool), "prev": prev[X]}[mode]
    N, X, P, op = N[k], X[k], P[k], op[k]
    o = np.argsort(N * T + X, kind="stable")
    S.n, S.t, S.P, S.op = N[o], X[o], P[o], op[o]
    S.b = BLK[S.t]
    S.key = S.n * T + S.t
    assert (np.diff(S.key) > 0).all()
    q = S.E[S.E[:, 1] > 8]
    S.el = q[S.can(q[:, 0], q[:, 1])]
    return S


def one(mode):
    S = build(mode)
    P, b, t, n = S.P, S.b, S.t, S.n
    tb = np.isin(b, list(FOLDS)) & np.isfinite(P[:, 0])
    uw = np.unique(WK[t[tb]])
    H = len(uw)
    el = S.el[np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS))]
    ew = np.searchsorted(uw, WK[el[:, 1] - S.lo - 1]).clip(0, H - 1)
    shm = {(int(a), int(k)): bool(s) for a, k, s in el[:, :3]}
    rng = np.random.default_rng(0)
    C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
    nd = tb.sum() / 96
    R = dict(weeks=H, node_days=float(nd), events=len(el), shared=int(el[:, 2].sum()))
    REC = {}
    for i, s in enumerate("ABC"):
        for B in (5, 50):
            A = []
            for q in FOLDS:
                v = S.val(q, P[:, 3 + i])
                w = (b == q) & np.isfinite(P[:, i])
                if v.sum() < 1e5 or w.sum() < 1e4:
                    R.setdefault("blocks_skipped", []).append(int(q))
                    continue
                th, f, _ = S.pick(P[:, 3 + i], v, B)
                ix, d, e = S.run(w & (P[:, i] > th))
                A.append((ix, d, e, q))
            ix = np.concatenate([a[0] for a in A])
            d = np.concatenate([a[1] for a in A])
            e = np.concatenate([a[2] for a in A])
            h = d == 1
            hs = np.array([shm[int(n[j]), int(k)] for j, k in zip(ix[h], e[h])], bool)
            day = (e[h] + t0) // 96
            hw = np.bincount(np.searchsorted(uw, WK[e[h] - S.lo - 1]).clip(0, H - 1), minlength=H)
            REC[s, B] = (hw @ C.T) / (np.bincount(ew, minlength=H) @ C.T)
            x = np.zeros(300)
            for jx, _, _, q in A:
                W = np.flatnonzero((b == q) & np.isfinite(P[:, i]))
                for j in range(300):
                    x[j] += S.random(W, len(jx), rng)[0]
            R[f"{s}_{B}"] = dict(
                alerts=len(ix),
                timely=int(h.sum()),
                isolated=int((~hs).sum()),
                days=int(len(np.unique(day))),
                false=float(np.isin(d, (0, 3)).sum() / nd * 1000),
                chance=float(x.mean()),
                chance95=[float(v) for v in np.quantile(x, [0.025, 0.975])],
            )
    for B in (5, 50):
        y = REC["C", B] - REC["A", B]
        R[f"diff_{B}"] = [float(100 * y[0]), *map(float, 100 * np.quantile(y[1:], [0.025, 0.975]))]
    return mode, R


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        O = dict(ex.map(one, ("kept", "all", "prev")))
    json.dump(O, open("work/rep/v3/weeks.json", "w"), indent=1)
    for m, r in O.items():
        print(m, {k: v for k, v in r.items() if k[1] != "_"})
        for k, v in r.items():
            if k[1] == "_":
                print("  ", k, v)
