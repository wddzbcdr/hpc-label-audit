import numpy as np, json, glob, pandas as pd

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
S = np.load("work/shared.npy")
o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
fl = o.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
import os

gap = np.load(os.environ["GAP"])
R = {}
rng = np.random.default_rng(0)
cnt = [0, 0]
EV = []
for p in sorted(glob.glob("work/roll/*.npz") + glob.glob("work/rollall/*.npz")):
    z = np.load(p)
    ts, y, s = z["ts"], z["y"], z["rf"]
    bl = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
    k = ts // 900 - t0
    w = np.flatnonzero(y)
    ep = np.full(len(y), -1)
    if len(w):
        ep[w] = np.cumsum(np.r_[0, np.diff(ts[w]) > 6 * 3600])
    eb = {e: bl[w[ep[w] == e][0]] for e in np.unique(ep[w])}
    old = np.array([e >= 0 and eb[e] < b for e, b in zip(ep, bl)])
    f = np.isfinite(s) & ~gap[k]
    sh = np.isin(ts, S)
    cnt[0] += (f & y & z["idle"]).sum()
    cnt[1] += (f & y & z["idle"] & old).sum()
    for v, m in (("all", f), ("idle", f & z["idle"]), ("iso", f & z["idle"] & ~sh)):
        for nm, mm in ((v, m), (v + "_new", m & ~old)):
            num = den = 0
            for b in np.unique(bl[mm]):
                q = mm & (bl == b)
                Y = y[q]
                n1 = Y.sum()
                n0 = len(Y) - n1
                if n1 == 0 or n0 == 0:
                    continue
                r = pd.Series(s[q]).rank().values
                num += r[Y].sum() - n1 * (n1 + 1) / 2
                den += n1 * n0
                if nm in ("idle_new", "iso_new"):
                    neg = np.sort(s[q][~Y])
                    for e in np.unique(ep[q][Y]):
                        x = s[q][ep[q] == e]
                        pr = (np.searchsorted(neg, x, "left") + np.searchsorted(neg, x, "right")) / 2 / len(neg)
                        EV.append((nm, int(p.split("/")[-1][:-4]), int(ts[q][ep[q] == e][0]), pr.mean(), len(x)))
            if mm.sum() and 5 <= y[mm].sum() <= mm.sum() - 50:
                R.setdefault(nm, []).append(num / den if den else np.nan)
print("share of jobless positives from outages already seen", cnt[1] / cnt[0])
res = {"seen": float(cnt[1] / cnt[0])}
for q, v in R.items():
    v = np.array(v)
    v = v[np.isfinite(v)]
    b = np.median(rng.choice(v, (2000, len(v))), 1)
    res[q] = [float(np.median(v)), *map(float, np.quantile(b, [0.025, 0.975])), len(v)]
    print(q, np.round(res[q], 3))
E = pd.DataFrame(EV, columns=["v", "n", "t", "auc", "len"])
E["w"] = (E.t // 86400 + 3) // 7
for v, g in E.groupby("v"):
    W = g.w.unique()
    gg = {w: x.auc.values for w, x in g.groupby("w")}
    b = [np.mean(np.concatenate([gg[w] for w in rng.choice(W, len(W))])) for _ in range(1000)]
    res["ev_" + v] = [float(g.auc.mean()), *map(float, np.quantile(b, [0.025, 0.975])), len(g)]
    print(
        "per outage",
        v,
        np.round(res["ev_" + v], 3),
        "by length",
        g.groupby(pd.cut(g.len, [0, 4, 24, 96, 1e6])).auc.agg(["mean", "size"]).round(2).to_dict(),
    )
json.dump(res, open("work/rollstr_r5" + "" + ".json", "w"), indent=1)
