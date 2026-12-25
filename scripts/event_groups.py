# SR16: the events of the main replay by type, length and hardware alarm; hits and chance per group. Also the detectors' AUC on pairs with equal job status.
import sys

sys.path.insert(0, "scripts")
from replay_core import *
from replay_core import _run

M = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("work/months/*.parquet"))])
mk = np.unique(M.node.values.astype("i8") * T + (M.ts.values.astype("i8") // 900 - t0)[:])
hk = np.unique((M.node.values.astype("i8") * T + (M.ts.values.astype("i8") // 900 - t0))[M.hw.values])
S = Replay("main", "s3", follow=True)
el = S.el[np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS))]
K = el[:, 0] * T + el[:, 1]
cnt = lambda k: np.searchsorted(k, K + 24) - np.searchsorted(k, K)  # slots t0..t0+23, the six hours from the start
assert (np.searchsorted(mk, K, "right") - np.searchsorted(mk, K) == 1).all()
nb = cnt(mk)
G = dict(all=np.ones(len(K), bool), shared=el[:, 2] == 1, isolated=el[:, 2] == 0)
br = nb == 1
hw = cnt(hk) > 0
print(
    "hardware alarm at the first slot",
    int((np.searchsorted(hk, K, "right") - np.searchsorted(hk, K))[el[:, 2] == 0].sum()),
    "within six hours",
    int(hw[el[:, 2] == 0].sum()),
)
G.update(
    shared_brief=G["shared"] & br,
    shared_longer=G["shared"] & ~br,
    isolated_brief=G["isolated"] & br,
    isolated_longer=G["isolated"] & ~br,
    isolated_alarm=G["isolated"] & hw,
    isolated_longer_alarm=G["isolated"] & ~br & hw,
    isolated_longer_no_alarm=G["isolated"] & ~br & ~hw,
)
o = np.argsort(K)
Ks = K[o]
gm = np.stack([g[o] for g in G.values()], 1).astype(int)
R = dict(groups={k: int(g.sum()) for k, g in G.items()}, brief=float(br.mean()), alarm=float(hw.mean()))
D = pd.read_parquet("work/rep/v3/alerts_main.parquet")
rng = np.random.default_rng(0)


def by(n, e):
    i = np.searchsorted(Ks, n * T + e)
    assert (Ks[np.minimum(i, len(Ks) - 1)] == n * T + e).all()
    return gm[i].sum(0)


def rnd(i, m):
    o = rng.choice(len(i), min(len(i), int(m * 1.5) + 20), False)
    c = min(m, len(o))
    for _ in range(6):
        j = np.sort(i[o[:c]])
        k, d, e = _run(S.n[j], S.t[j], S.op[j], S.es, S.ee, S.ek, S.lo, S.hi)
        g = m - int(k.sum())
        if g == 0 or c >= len(o) and g > 0:
            break
        c = max(0, min(len(o), c + g))
    h = k & (d == 1)
    return by(S.n[j][h], e[h])


W = {q: np.flatnonzero((S.b == q) & np.isfinite(S.P[:, 0])) for q in FOLDS}
for (s, B), d in D.groupby(["set", "bud"]):
    h = d[d.kind == "timely"]
    a = by(h.node.values.astype("i8"), h.ev.values.astype("i8"))
    c = d.groupby("fold").size()
    X = np.stack([sum(rnd(W[q], int(m)) for q, m in c.items()) for _ in range(500)])
    R[f"{s}_{B}"] = {
        k: dict(
            hits=int(a[i]),
            chance=float(X[:, i].mean()),
            lo=float(np.quantile(X[:, i], 0.025)),
            hi=float(np.quantile(X[:, i], 0.975)),
        )
        for i, k in enumerate(G)
    }
json.dump(R, open("work/rep/v3/event_groups.json", "w"), indent=1)
print(R["groups"], R["brief"], R["alarm"])
for k, v in R.items():
    if k[1] == "_":
        print(k, {g: (x["hits"], round(x["chance"], 1), x["lo"], x["hi"]) for g, x in v.items()})
