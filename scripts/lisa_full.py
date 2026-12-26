import numpy as np, pandas as pd, glob, json, sys, warnings

warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score as auc

split = sys.argv[1]
# what to do with a failed node that gets no job for more than seven days: "first" leaves it in the normal class (an error of the
# first version, kept for comparison), "unknown" leaves it out of both classes, "down" counts it as unavailable
rule = sys.argv[2] if len(sys.argv) > 2 else "unknown"
tag = split if rule == "first" else f"{split}_{rule}"
L = np.load("work/lisa_lab.npz")
busy, bad, ev, t0, N = L["busy"], L["bad"], L["ev"], int(L["t0"]), list(L["N"])
T = busy.shape[1]
unk = L["unk"] if rule == "unknown" else np.zeros_like(bad)
if rule == "down":
    bad = bad | L["unk"]
ix = {n: i for i, n in enumerate(N)}
D = pd.concat([pd.read_parquet(f) for f in glob.glob("work/lisaf/*.parquet")], ignore_index=True)
D = D.groupby(["node", "t"], as_index=False).mean()
D = D[D.node.isin(ix)]
D["k"] = D.t - t0
D = D[(D.k >= 0) & (D.k < T)]
F = [c for c in D if c not in ("node", "t", "k", "node_boot_time_seconds", "n")]
for c in ("node_context_switches_total", "node_intr_total"):
    F.remove(c)  # counters without a rate column
X = np.full((len(N), T, len(F)), np.nan, "f4")
i = D.node.map(ix).values
X[i, D.k.values] = D[F].values
seen = np.zeros((len(N), T), bool)
seen[i, D.k.values] = 1
has = seen.any(1)
first = np.where(has, seen.argmax(1), T)
last = np.where(has, T - 1 - seen[:, ::-1].argmax(1), -1)
ar = np.arange(T)
life = (ar >= first[:, None]) & (ar <= last[:, None])
pw, up = F.index("node_power_usage"), F.index("up")
miss = ~seen | (np.nan_to_num(X[..., up]) < 0.5) | np.isnan(X[..., pw])
gap = (miss & life).sum(0) / life.sum(0).clip(1) > 0.5
life &= ~gap
for j, c in enumerate(F):
    if "bytes_total" in c or "Dirty" in c or "load" in c:
        X[..., j] = np.log1p(np.clip(X[..., j], 0, None))
use = life.sum(1) > 96
U = bad & life & ~busy
norm = life & ~bad & ~unk
# failures shared with at least 10% of nodes: drop the slots in which a tenth of nodes is unavailable
shs = (U.sum(0) / life.sum(0).clip(1)) >= 0.1
on = np.zeros((len(N), T), bool)
osh = np.zeros((len(N), T), bool)
for n, k, _, s in ev:
    on[int(n), int(k)] = 1
    osh[int(n), int(k)] = s


def ahead(a, h=4):
    o = np.zeros_like(a)
    for q in range(1, h + 1):
        o[:, :-q] |= a[:, q:]
    return o


Y1 = ahead(bad)
open1 = unk | (ahead(unk) & ~Y1)  # no answer for the hour ahead
YS = ahead(on & osh)
day = (ar + t0) // 96
wk = (ar + t0 - 3 * 0) // 672
oct1 = int(pd.Timestamp("2022-10-01").timestamp()) // 900 - t0
folds = (
    [(ar < oct1 - 96, ar >= oct1)]
    if split == "oct"
    else [
        (~np.isin(ar, np.arange(max(0, np.nonzero(wk == w)[0][0] - 96), np.nonzero(wk == w)[0][-1] + 97)), wk == w)
        for w in np.unique(wk)
        if bad[:, wk == w].any()
    ]
)
S = {k: np.full((len(N), T), np.nan, "f4") for k in ("power", "z", "pca", "forest", "ahead")}
FO = np.full(T, -1)
rng = np.random.default_rng(0)
imp = np.zeros(len(F) + 1)
fb = []
for q, (tr, te) in enumerate(folds):
    trn = norm & tr[None]
    few = np.zeros(len(N), bool)
    Z = np.zeros_like(X)
    for n in np.nonzero(use)[0]:
        g = X[n][trn[n]]
        if len(g) < 96:
            few[n] = 1
            g = X[n][life[n] & tr] if (life[n] & tr).sum() >= 96 else X[n]
        m = np.nanmedian(g, 0)
        s = np.nanstd(g, 0)
        m = np.nan_to_num(m)
        s = np.where(np.isfinite(s) & (s > 1e-6), s, 1)
        Z[n] = np.clip(np.where(np.isnan(X[n]), 0, (X[n] - m) / s), -10, 10)
    ms = (miss & life)[..., None].astype("f4")
    G = np.concatenate([Z, ms], -1)
    print("nodes with fewer than 96 normal training slots", int(few.sum()), flush=True)
    fb.append(int(few.sum()))
    ok = use if rule == "first" else use & ~few
    A = life & te[None] & ok[:, None]
    FO[te] = q
    TR = life & tr[None] & ok[:, None] & ~unk
    S["power"][A] = np.where(miss[A], 1e3, -Z[A][:, pw])
    S["z"][A] = np.where(miss[A], 1e3, np.abs(Z[A]).mean(1))
    a, b = np.nonzero(norm & TR & ~miss)
    k = rng.choice(len(a), min(len(a), 200000), False)
    p = PCA(5).fit(Z[a[k], b[k]])
    e = Z[A]
    S["pca"][A] = np.where(miss[A], 1e3, ((e - p.inverse_transform(p.transform(e))) ** 2).mean(1))

    def fit(Y, M):
        a, b = np.nonzero(M & Y)
        c, d = np.nonzero(M & ~Y)
        k = rng.choice(len(c), min(len(c), 60000), False)
        r = RF(
            120,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            max_samples=0.5,
            n_jobs=1 if split != "oct" else 2,
            random_state=0,
        ).fit(np.r_[G[a, b], G[c[k], d[k]]], np.r_[np.ones(len(a)), np.zeros(len(k))])
        return r

    r = fit(U, TR & (U | norm))
    S["forest"][A] = r.predict_proba(G[A])[:, 1]
    imp += r.feature_importances_ / len(folds)
    r = fit(Y1, TR & ~open1)
    S["ahead"][A] = r.predict_proba(G[A])[:, 1]
    print(q, int(U[:, te].sum()), flush=True)
np.savez_compressed(f"work/lisa_full_{tag}.npz", **S)
R = {
    "split": split,
    "folds": len(folds),
    "nodes": int(use.sum()),
    "features": len(F),
    "rule": rule,
    "few_training_slots": fb,
    "top": [((F + ["missing"])[j], round(float(imp[j]), 3)) for j in np.argsort(-imp)[:6]],
}
ud = np.unique(day)
H = len(ud)
di = np.searchsorted(ud, day)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(300)]]).astype(float)


def ev_(s, Y, M):
    M = M & np.isfinite(s)
    n, k = np.nonzero(M)
    y = Y[n, k]
    v = s[n, k]
    v = np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, 1001))), v)
    fo = FO[k]
    d = di[k]

    def ab(sel):
        num = den = 0
        for f in np.unique(fo[sel]):
            z = sel & (fo == f)
            yy = y[z]
            if not yy.any() or yy.all():
                continue
            u = np.unique(v[z], return_inverse=True)[1]
            K = u.max() + 1
            P = np.zeros((K, H))
            Q = np.zeros((K, H))
            np.add.at(P, (u[yy], d[z][yy]), 1)
            np.add.at(Q, (u[~yy], d[z][~yy]), 1)
            a = P @ C.T
            b = Q @ C.T
            num = num + (a * (np.cumsum(b, 0) - b / 2)).sum(0)
            den = den + a.sum(0) * b.sum(0)
        return num / den if np.ndim(den) else None

    pl = ab(np.ones(len(y), bool))
    o = np.argsort(n, kind="stable")
    per = []
    for j in np.unique(n[y]):
        z = n == j
        if y[z].sum() >= 3 and (~y[z]).sum() >= 50:
            r = ab(z)
            per.append(r) if r is not None else None
    per = np.array(per)
    f = lambda a: [round(float(a[0]), 3), *[round(float(q), 3) for q in np.nanquantile(a[1:], [0.025, 0.975])]]
    return dict(
        node=f(np.nanmedian(per, 0)) if len(per) else None,
        nn=len(per),
        pooled=f(pl) if pl is not None else None,
        pos=int(y.sum()),
    )


with np.errstate(all="ignore"):
    for k in ("power", "z", "pca", "forest"):
        for v, M in (
            ("all", U | norm),
            ("jobless", U | (norm & ~busy)),
            ("jobless_unshared", (U | (norm & ~busy)) & ~shs),
        ):
            R[k + "_" + v] = ev_(S[k], U, M)
            print(k, v, R[k + "_" + v], flush=True)
    life &= ~open1
    cur = life & ~bad
    for v, M in (("all", life), ("normal_now", cur), ("busy", cur & busy), ("busy_unshared", cur & busy & ~YS)):
        R["ahead_" + v] = ev_(S["ahead"], Y1, M)
        print("ahead", v, R["ahead_" + v], flush=True)
json.dump(R, open(f"work/lisa_full_{tag}.json", "w"), indent=1)
print(R["top"])
