import pandas as pd, numpy as np, glob, json, pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier as H

fs = sorted(glob.glob("work/longx/*.parquet"))
sets = [set(pq.ParquetFile(f).schema_arrow.names) for f in fs]
from collections import Counter

C = Counter(c for s in sets for c in s)
cols = sorted(c for c in C if c[0] != "_" and C[c] >= 0.9 * len(fs))
print(len(fs), "racks", len(cols), "features")
M = pd.concat(
    [pq.read_table(f, columns=["_node", "_ts", "_nx", "_h", "_on"]).to_pandas() for f in fs], ignore_index=True
)
X = np.full((len(M), len(cols)), np.nan, "f4")
i = 0
for f in fs:
    d = pq.read_table(f, columns=[c for c in cols if c in set(pq.ParquetFile(f).schema_arrow.names)]).to_pandas()
    X[i : i + len(d)] = d.reindex(columns=cols).values
    i += len(d)
print(X.shape, X.nbytes / 1e9)
g = lambda s: pd.Timestamp(s).timestamp()
_r = np.random.default_rng(1)
_k = (M._nx.values < 1e8) | (_r.random(len(M)) < 0.35)
_k &= (M._nx.values > 1e8) | (M._ts.values // 900 % 2 == 0)
X = X[_k]
M = M[_k].reset_index(drop=True)
print("kept", X.shape, flush=True)
import time

t9 = time.time()
ts = M._ts.values
nx = M._nx.values
h = M._h.values
on = M._on.values
neg = nx > 1e8
wk = (ts // 86400 + 3) // 7
wo = (np.where(neg, ts, on) // 86400 + 3) // 7


def auc(y, s, w):
    i = np.argsort(s, kind="stable")
    s, y, w = s[i], y[i], w[i]
    u = np.r_[0, np.cumsum(np.diff(s) != 0)]
    a = np.bincount(u, w * y)
    b = np.bincount(u, w * (~y))
    return (a * (np.cumsum(b) - b / 2)).sum() / (a.sum() * b.sum())


F = [("2021-08-01", "2022-04-01"), ("2022-04-01", "2022-11-01")]
rng = np.random.default_rng(0)
R = {}
sets = {"raw": [j for j, c in enumerate(cols) if not c.endswith(("_d", "_t"))], "all": list(range(len(cols)))}
for tgt in ("long", "any", "short"):
    for L in (1, 6, 24):
        base = (nx <= L * 3600) & ((h >= 24) if tgt == "long" else (h < 24) if tgt == "short" else np.isfinite(h))
        use = neg | base
        for sn, js in sets.items():
            if sn == "raw" and L != 24:
                continue
            S = []
            Y = []
            W = []
            O = []
            N = []
            for a, b in F:
                a, b = g(a), g(b)
                tr = use & (np.where(neg, ts, on) < a - 2 * 86400)
                te = use & (ts >= a) & (ts < b)
                m = H(
                    max_iter=80,
                    learning_rate=0.1,
                    max_bins=63,
                    max_features=0.3,
                    early_stopping=False,
                    min_samples_leaf=60,
                    l2_regularization=1,
                    class_weight="balanced",
                    random_state=0,
                ).fit(X[np.ix_(tr, js)], base[tr])
                print("fit", int(tr.sum()), round(time.time() - t9), flush=True)
                p = m.predict_proba(X[np.ix_(te, js)])[:, 1]
                # rank within fold so the folds can be pooled
                S.append(pd.Series(p).rank(pct=True).values)
                Y.append(base[te])
                W.append(wo[te])
                O.append(on[te])
                N.append(M._node.values[te])
            fa = [auc(y, s, np.ones(len(y))) for y, s in zip(Y, S)]
            s = np.concatenate(S)
            y = np.concatenate(Y)
            w = np.concatenate(W)
            uw, wi = np.unique(w, return_inverse=True)
            bs = []
            for _ in range(300):
                c = np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw)).astype(float)[wi]
                if (c * y).sum() > 0:
                    bs.append(auc(y, s, c))
            ev = pd.DataFrame(dict(n=np.concatenate(N)[y], o=np.concatenate(O)[y], s=s[y]))
            mx = ev.groupby(["n", "o"]).s.max()
            nev = len(mx)
            th = np.quantile(s[~y], 1 - 1 / 2880)
            R[f"{tgt}_{L}h_{sn}"] = [
                round(auc(y, s, np.ones(len(y))), 3),
                *np.quantile(bs, [0.025, 0.975]).round(3).tolist(),
                *[round(z, 3) for z in fa],
                nev,
                round(float((mx > th).mean()), 3),
                round(float((mx > np.quantile(s[~y], 0.99)).mean()), 3),
            ]
            print(tgt, L, sn, R[f"{tgt}_{L}h_{sn}"], flush=True)
json.dump(R, open("work/longm.json", "w"), indent=1)
