# SR24: the models of antic_full.py again, with the test scores kept, so that weeks can be resampled for all racks together (antic_week_ci.py)
import os, sys, tarfile, io, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H

S = np.load("work/shared.npy")
CUT = pd.Timestamp("2022-03-27", tz="UTC").timestamp()
for k in sys.argv[1:]:
    if os.path.exists(f"work/antic_scores/{k}.npz"):
        continue
    keep_scores = {}
    t0 = time.time()
    P = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        for m in tf:
            if m.name.endswith(".parquet") and os.path.basename(m.name) != "388.parquet":
                d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
                f = [c for c in d if c not in ("timestamp", "value")]
                d[f] = d[f].astype("f4")
                d = d[d.value.notna()].sort_values("timestamp")
                ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
                b = (d.value.astype(float) > 0).values
                w = np.where(b)[0]
                j = np.searchsorted(w, np.arange(len(d)), "right")
                nx = np.full(len(d), np.inf)
                sh = np.zeros(len(d), bool)
                o = j < len(w)
                if len(w):
                    nx[o] = ts[w[j[o]]] - ts[o]
                    sh[o] = np.isin(ts[w[j[o]]], S)
                te = ts >= CUT
                keep = te | (np.arange(len(d)) % 8 == 0) | (nx <= 6 * 3600) & (np.arange(len(d)) % 2 == 0)
                d = d.loc[keep, f]
                d["_ts"] = ts[keep]
                d["_b"] = b[keep]
                d["_nx"] = nx[keep]
                d["_sh"] = sh[keep]
                d["_n"] = m.name
                P.append(d)
    b = np.concatenate([p._b.values for p in P])
    D = pd.concat([p[["_ts", "_nx", "_sh", "_n"]] for p in P])
    cols = [c for c in P[0] if c[0] != "_"]
    Z = np.empty((len(b), len(cols) + 1), "f4")
    i = 0
    while P:
        p = P.pop(0)
        Z[i : i + len(p), :-1] = p.reindex(columns=cols).values
        i += len(p)
        del p
    Z[:, -1] = b
    X = Z[:, :-1]
    te = D._ts.values >= CUT
    for h in (1, 6, 24):
        y = D._nx.values <= h * 3600
        tr = D._ts.values < CUT - h * 3600

        def fit(mask, X):
            return H(max_iter=120, learning_rate=0.08, random_state=0).fit(X[mask], y[mask])

        s = fit(tr, Z).predict_proba(Z[te])[:, 1]
        yt = y[te]
        q = ~b[te]
        s2 = fit(tr & ~b, X).predict_proba(X[te])[:, 1]
        keep_scores[f"all_{h}"] = s.astype("f4")
        keep_scores[f"normal_{h}"] = s2.astype("f4")
        keep_scores[f"y_{h}"] = yt
        print(k, h, round(time.time() - t0), flush=True)
    np.savez_compressed(f"work/antic_scores/{k}.npz", ts=D._ts.values[te], bad=b[te], shared=D._sh.values[te], **keep_scores)
