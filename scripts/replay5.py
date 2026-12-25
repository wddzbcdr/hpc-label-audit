# Stage 4 with the fixed candidate grid and the closed validation block (plan SR2, SR3). Usage: replay5.py window [s3|x3] [follow|strict]
# holefirst, holelast: outages that begin behind up to eight missing labels count as events too.
# follow: slots are scorable on what is known at the time (plan SR4). strict: the same, and undetermined alerts count as false.
import sys

sys.path.insert(0, "scripts")
from replay_core import *

win = sys.argv[1]
src = sys.argv[2] if len(sys.argv) > 2 else "s3"
tag = ("x" if src == "x3" else "") + win
SETS = "B" if src == "x3" else "ABC"
ref = 1 if src == "x3" else 0
MODE = sys.argv[3] if len(sys.argv) > 3 else ""
DIR = "work/rep/" + {"": "v2", "follow": "v3", "strict": "v3s", "holefirst": "v3f", "holelast": "v3l"}[MODE]
import os

os.makedirs(DIR, exist_ok=True)
S = Replay(win, src, follow=MODE != "", strict=MODE == "strict", holes=MODE[4:] if MODE[:4] == "hole" else None)
BAD = (0, 3, 4) if MODE == "strict" else (0, 3)
FK = ["late", "unmatched"] + (["open"] if MODE == "strict" else [])
P, b, t, n = S.P, S.b, S.t, S.n
RAW = []
FO = []
SAME = {}
LO = S.lo
for s in SETS:
    si = "ABC".index(s)
    for q in FOLDS:
        v = S.val(q, P[:, 3 + si])
        w = (b == q) & np.isfinite(P[:, si])
        if v.sum() < 1e5 or w.sum() < 1e4:
            continue
        for B in BUD:
            th, f, i = S.pick(P[:, 3 + si], v, B)
            ix, d, e = S.run(w & (P[:, si] > th))
            RAW.append(
                pd.DataFrame(
                    dict(
                        set=s,
                        fold=q,
                        bud=B,
                        node=n[ix],
                        t=t[ix],
                        kind=KIND[d],
                        ev=np.where(e < 0, np.nan, e),
                        lead=np.where(e < 0, np.nan, e - t[ix] - 1),
                    )
                )
            )
            FO.append(
                dict(
                    set=s,
                    fold=q,
                    bud=B,
                    th=th,
                    val_nd=v.sum() / 96,
                    val_false=f / (v.sum() / 96) * 1000,
                    nd=w.sum() / 96,
                    test_false=float(np.isin(d, BAD).sum() / (w.sum() / 96) * 1000),
                    timely=int((d == 1).sum()),
                    open=int((d == 4).sum()),
                    **i,
                )
            )
            # the same rule on the test block itself, for a comparison at equal cost
            th, f, i = S.pick(P[:, si], w, B)
            d = S.run(w & (P[:, si] > th))[1]
            x = SAME.setdefault(f"{s}_{B}", dict(timely=0, false=0, nd=0))
            x["timely"] += int((d == 1).sum())
            x["false"] += f
            x["nd"] += w.sum() / 96
    print(s, "done", flush=True)
D = pd.concat(RAW, ignore_index=True)
D.to_parquet(f"{DIR}/alerts_{tag}.parquet")
tb = np.isin(b, list(FOLDS)) & np.isfinite(P[:, ref])
uw = np.unique(WK[t[tb]])
H = len(uw)
nd = np.bincount(np.searchsorted(uw, WK[t[tb]]), minlength=H) / 96
el = pd.DataFrame(S.el[:, :3], columns=["node", "ev", "sh"])
el["sh"] = el.sh.astype(bool)
el["fold"] = BLK[el.ev - LO - 1]
el = el[el.fold.isin(list(FOLDS))].copy()
el["w"] = np.searchsorted(uw, WK[el.ev - LO - 1]).clip(0, H - 1)
D["w"] = np.searchsorted(uw, WK[D.t]).clip(0, H - 1)
hit = D[D.kind == "timely"]
ke = set(zip(el.node, el.ev))
out = sum((a, int(k)) not in ke for a, k in zip(hit.node, hit.ev))
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
cnt = lambda d: np.bincount(d.w, minlength=H).astype(float) @ C.T
shm = {(a, k): s for a, k, s in el[["node", "ev", "sh"]].values}
OPEN = S.op & tb
R = dict(
    win=win,
    mode=MODE,
    open_slots=float(OPEN.sum() / tb.sum()),
    weeks=H,
    node_days=float(nd.sum()),
    events=len(el),
    shared=int(el.sh.sum()),
    nodes=int(len(np.unique(n))),
    hits_outside_event_list=out,
)
Q = lambda x: [round(float(x[0]), 4), *[round(float(v), 4) for v in np.nanquantile(x[1:], [0.025, 0.975])]]
REC = {}
CH = {"win": win}
for (s, B), d in D.groupby(["set", "bud"]):
    h = d[d.kind == "timely"].copy()
    h["sh"] = np.array([bool(shm.get((a, int(k)), False)) for a, k in zip(h.node, h.ev)], bool)
    fa = d[d.kind.isin(FK)]
    r = cnt(h) / cnt(el)
    REC[s, B] = r
    u = d[d.kind == "open"]
    nl = dict(normal=0, anomalous=0, none=0)
    for a, k in zip(u.node, u.t):
        x, y = S.ob[int(a)]
        j = np.flatnonzero(x[k + 1 :])
        nl["none" if not len(j) else "anomalous" if y[k + 1 + j[0]] else "normal"] += 1
    R[f"{s}_{B}"] = dict(
        alerts=len(d),
        next_label=nl,
        **d.kind.value_counts().to_dict(),
        false_per_1000nd=Q(cnt(fa) / (nd @ C.T) * 1000),
        recall=Q(r),
        recall_iso=Q(cnt(h[~h.sh]) / cnt(el[~el.sh])),
        recall_shared=Q(cnt(h[h.sh]) / cnt(el[el.sh])),
        precision=Q(cnt(h) / np.maximum(cnt(d[~d.kind.isin(["repeat", "open"])]), 1)),
        lead_min=float(h.lead.median() * 15) if len(h) else None,
        racks=int((h.node // 20).nunique()),
        top2_racks=float((h.node // 20).value_counts().head(2).sum() / max(len(h), 1)),
    )
    c = d.groupby("fold").size()
    W = {q: np.flatnonzero((b == q) & np.isfinite(P[:, ref])) for q in c.index}
    x = np.zeros(1000)
    a = 0
    for q, m in c.items():
        for i in range(1000):
            u = S.random(W[q], int(m), rng)
            x[i] += u[0]
            a += u[1] / 1000
    CH[f"{s}_{B}"] = dict(
        alerts=len(d),
        random_alerts=a,
        timely=len(h),
        chance=float(x.mean()),
        lo=float(np.quantile(x, 0.025)),
        hi=float(np.quantile(x, 0.975)),
        p_ge=float((x >= len(h)).mean()),
    )
for B in BUD:
    if ("A", B) in REC and ("C", B) in REC:
        R[f"diff_C_A_{B}"] = Q(REC["C", B] - REC["A", B])
        R[f"diff_B_A_{B}"] = Q(REC["B", B] - REC["A", B])
json.dump(R, open(f"{DIR}/replay_{tag}.json", "w"), indent=1)
json.dump(CH, open(f"{DIR}/replay_chance_{tag}.json", "w"), indent=1)
json.dump(
    dict(folds=FO, same={k: dict(v, rate=v["false"] / v["nd"] * 1000) for k, v in SAME.items()}),
    open(f"{DIR}/folds_{tag}.json", "w"),
    indent=1,
)
for k, v in R.items():
    if k[1:2] == "_":
        print(
            tag,
            k,
            "timely",
            v.get("timely", 0),
            "late",
            v.get("late", 0),
            "false",
            v["false_per_1000nd"][0],
            "chance",
            round(CH[k]["chance"], 1),
            "same-block",
            SAME[k]["timely"],
        )
print({k: v for k, v in R.items() if k[1:2] != "_"})
