# SR12: for each block, input set and target, use the model setting that catches most events in time on the validation block.
# select_model.py run <setting>   replays one setting on all validation and test blocks
# select_model.py sum             picks the settings and adds random alerts and intervals
import sys

sys.path.insert(0, "scripts")
from replay_core import *
import os, pickle

OUT = "work/rep/sel"
os.makedirs(OUT, exist_ok=True)
if sys.argv[1] == "run":
    K = sys.argv[2]
    S = Replay("main", "s3" if K == "main" else "alt" + K, follow=True)
    P, b, t, n = S.P, S.b, S.t, S.n
    R = []
    for i, s in enumerate("ABC"):
        for q in FOLDS:
            v = S.val(q, P[:, 3 + i])
            w = (b == q) & np.isfinite(P[:, i])
            for B in (5, 10, 50):
                th, f, _ = S.pick(P[:, 3 + i], v, B)
                d = S.run(v & (P[:, 3 + i] > th))[1]
                ix, k, e = S.run(w & (P[:, i] > th))
                R.append(
                    dict(
                        setting=K,
                        set=s,
                        fold=q,
                        bud=B,
                        th=th,
                        val_timely=int((d == 1).sum()),
                        val_false=f,
                        nd=w.sum() / 96,
                        node=n[ix],
                        t=t[ix],
                        kind=k,
                        ev=e,
                    )
                )
        print(K, s, flush=True)
    pickle.dump(R, open(f"{OUT}/{K}.pkl", "wb"))
else:
    S = Replay("main", follow=True)
    b, t = S.b, S.t
    D = pd.DataFrame([r for K in ("main", "L", "S", "R", "F", "Q") for r in pickle.load(open(f"{OUT}/{K}.pkl", "rb"))])
    tb = np.isin(b, list(FOLDS))
    uw = np.unique(WK[t[tb]])
    H = len(uw)
    rng = np.random.default_rng(0)
    C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
    E = S.el[np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS))]
    ne = np.bincount(np.searchsorted(uw, WK[E[:, 1] - S.lo - 1]).clip(0, H - 1), minlength=H) @ C.T
    W = {q: np.flatnonzero(b == q) for q in FOLDS}
    O = {"events": len(E)}
    REC = {}
    for (s, B), g in D.groupby(["set", "bud"]):
        c = [
            x.sort_values(["val_timely", "val_false"], ascending=[False, True], kind="stable").iloc[0]
            for _, x in g.groupby("fold")
        ]
        k = np.concatenate([x.kind for x in c])
        ev = np.concatenate([x.ev for x in c])[k == 1]
        tt = np.concatenate([x.t for x in c])[k == 1]
        nd = sum(x.nd for x in c)
        r = np.bincount(np.searchsorted(uw, WK[tt]), minlength=H) @ C.T / ne
        REC[s, B] = r
        ch = np.zeros(1000)
        for x in c:
            for z in range(1000):
                ch[z] += S.random(W[x.fold], len(x.t), rng)[0]
        O[f"{s}_{B}"] = dict(
            chosen=[x.setting for x in c],
            val_timely=[int(x.val_timely) for x in c],
            alerts=len(k),
            timely=int((k == 1).sum()),
            by_block=[int((x.kind == 1).sum()) for x in c],
            isolated=int((~sh[ev]).sum()),
            days=len({(int(e) + t0) // 96 for e in ev}),
            false=float(((k == 0) | (k == 3)).sum() / nd * 1000),
            recall95=[float(v) for v in np.quantile(r[1:], [0.025, 0.975])],
            chance=float(ch.mean()),
            chance95=[float(v) for v in np.quantile(ch, [0.025, 0.975])],
        )
        print(s, B, O[f"{s}_{B}"], flush=True)
    for B in (5, 10, 50):
        x = REC["C", B] - REC["A", B]
        O[f"diff_C_A_{B}"] = [float(x[0]), *[float(v) for v in np.quantile(x[1:], [0.025, 0.975])]]
        x = REC["B", B] - REC["A", B]
        O[f"diff_B_A_{B}"] = [float(x[0]), *[float(v) for v in np.quantile(x[1:], [0.025, 0.975])]]
    print({k: v for k, v in O.items() if "diff" in k})
    json.dump(O, open("work/rep/v3/select.json", "w"), indent=1)
