# Stage 4: replay. Limits from the validation block, frozen on the test block; 60 min silence; each alert claims one event, each event counts once.
import sys, glob, json, collections

sys.path.insert(0, "scripts")
from replay_lib import *

win = sys.argv[1]
lo, hi = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}[win]
BUD = (1, 5, 10, 50)
Z = [np.load(f) for f in sorted(glob.glob(f"work/rep/s3/{win}_*.npz"))]
n = np.concatenate([z["n"] for z in Z]).astype(int)
t = np.concatenate([z["t"] for z in Z]).astype(int)
P = np.concatenate([z["P"] for z in Z])
del Z
E = np.concatenate([np.load(f)["E"] for f in sorted(glob.glob("work/rep/s1/*.npz"))])
EV = collections.defaultdict(list)
for a, k, s in E[:, :3]:
    EV[int(a)].append((int(k), bool(s)))
b = BLK[t]
key = n.astype("i8") * T + t
skey = np.sort(key)


def can(a, k):  # event has a scorable slot in its lead window
    c = a * T + np.arange(k - 1 - hi, k - lo)
    i = np.searchsorted(skey, c)
    return bool((skey[np.minimum(i, len(skey) - 1)] == c).any())


ELIG = {(a, k): s for a, v in EV.items() for k, s in v if k > 8 and can(a, k)}
print(
    "scorable slots", len(t), "nodes", len(np.unique(n)), "events", len(E), "with a timely slot", len(ELIG), flush=True
)


def replay(N, Tm):
    # N,Tm sorted by node and time; returns list of (node,t,kind,event,lead)
    o = []
    pn = -1
    last = -99
    cl = set()
    for a, x in zip(N, Tm):
        if a != pn:
            pn = a
            last = -99
            ks = EV.get(a, [])
        if x - last < 4:
            continue
        last = x
        kind = "unmatched"
        e = None
        ld = None
        for k, s in ks:
            L = k - x - 1
            if lo <= L <= hi:
                if (a, k) in cl:
                    kind = "repeat"
                else:
                    cl.add((a, k))
                    kind = "timely"
                e = k
                ld = L
                break
            if 0 <= L < lo:
                kind = "late"
                e = k
                ld = L
                break
        o.append((a, x, kind, e, ld))
    return o


def top(sc, m, th):
    i = np.flatnonzero(m & (sc > th))
    i = i[np.argsort(key[i])]
    return replay(n[i], t[i])


R = {}
RAW = []
for si, s in enumerate("ABC"):
    for q in range(153, 159):
        v = (b == q - 1) & np.isfinite(P[:, 3 + si])
        w = (b == q) & np.isfinite(P[:, si])
        if v.sum() < 1e5 or w.sum() < 1e4:
            continue
        ND = v.sum() / 96
        sv = P[:, 3 + si]
        o = np.sort(sv[v])[::-1]
        for B in BUD:
            a, c = (
                0,
                min(len(o) - 1, int(B * ND / 1000 * 60)),
            )  # largest alert set whose false alerts stay within the budget
            while c - a > max(1, c // 200):
                mid = (a + c) // 2
                f = sum(x[2] in ("late", "unmatched") for x in top(sv, v, o[mid]))
                if f <= B * ND / 1000:
                    a = mid
                else:
                    c = mid
            th = o[a]
            A_ = top(P[:, si], w, th)
            RAW += [(s, q, B, *x) for x in A_]
    print(s, "done", flush=True)
D = pd.DataFrame(RAW, columns=["set", "fold", "bud", "node", "t", "kind", "ev", "lead"])
D.to_parquet(f"work/rep/alerts_{win}.parquet")
tb = np.isin(b, range(153, 159)) & np.isfinite(P[:, 0])
uw = np.unique(WK[t[tb]])
H = len(uw)
nd = np.bincount(np.searchsorted(uw, WK[t[tb]]), minlength=H) / 96
el = pd.DataFrame([(a, k, s) for (a, k), s in ELIG.items()], columns=["node", "ev", "sh"])
el["fold"] = BLK[el.ev - lo - 1]
el = el[el.fold.isin(range(153, 159))]
el["w"] = np.searchsorted(uw, WK[el.ev - lo - 1]).clip(0, H - 1)
D["w"] = np.searchsorted(uw, WK[D.t]).clip(0, H - 1)
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
cnt = lambda d: np.bincount(d.w, minlength=H).astype(float) @ C.T
shm = {(a, k): s for a, k, s in el[["node", "ev", "sh"]].values}
R = dict(
    win=win, weeks=H, node_days=float(nd.sum()), events=len(el), shared=int(el.sh.sum()), nodes=int(len(np.unique(n)))
)
Q = lambda x: [round(float(x[0]), 4), *[round(float(v), 4) for v in np.nanquantile(x[1:], [0.025, 0.975])]]
REC = {}
for (s, B), d in D.groupby(["set", "bud"]):
    h = d[d.kind == "timely"].copy()
    h["sh"] = np.array([bool(shm.get((a, int(k)), False)) for a, k in zip(h.node, h.ev)], bool)
    fa = d[d.kind.isin(["late", "unmatched"])]
    r = cnt(h) / cnt(el)
    REC[s, B] = r
    R[f"{s}_{B}"] = dict(
        alerts=len(d),
        **d.kind.value_counts().to_dict(),
        false_per_1000nd=Q(cnt(fa) / (nd @ C.T) * 1000),
        recall=Q(r),
        recall_iso=Q(cnt(h[~h.sh]) / cnt(el[~el.sh])),
        recall_shared=Q(cnt(h[h.sh]) / cnt(el[el.sh])),
        precision=Q(cnt(h) / np.maximum(cnt(d[d.kind != "repeat"]), 1)),
        lead_min=float(h.lead.median() * 15) if len(h) else None,
        racks=int((h.node // 20).nunique()),
        top2_racks=float((h.node // 20).value_counts().head(2).sum() / max(len(h), 1)),
    )
for B in BUD:
    if ("A", B) in REC and ("C", B) in REC:
        R[f"diff_C_A_{B}"] = Q(REC["C", B] - REC["A", B])
        R[f"diff_B_A_{B}"] = Q(REC["B", B] - REC["A", B])
json.dump(R, open(f"work/rep/replay_{win}.json", "w"), indent=1)
print(json.dumps(R))
