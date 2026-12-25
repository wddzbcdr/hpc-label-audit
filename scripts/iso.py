# Does removing machine-wide events from TRAINING help on isolated onsets? Same loader, split and model as antic_full.py; currently normal samples only.
import sys, tarfile, io, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H

S = np.load("work/shared.npy")
CUT = pd.Timestamp("2022-03-27", tz="UTC").timestamp()
for k in sys.argv[1:]:
    t0 = time.time()
    P = []
    with tarfile.open(f"work/all/{k}.tar") as tf:
        for m in tf:
            if m.name.endswith(".parquet"):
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
    for h in (1, 6):
        y = D._nx.values <= h * 3600
        sh = y & D._sh.values
        tr = (D._ts.values < CUT - h * 3600) & ~b
        q = te & ~b
        un = q & ~sh
        fit = lambda m: H(max_iter=120, learning_rate=0.08, random_state=0).fit(X[m], y[m])
        a = lambda y, s: float(A(y, s)) if 0 < y.sum() < len(y) else None
        if (y & tr & ~sh).sum() < 20:
            continue
        s1 = fit(tr).predict_proba(X[un])[:, 1]
        s2 = fit(tr & ~sh).predict_proba(X[un])[:, 1]
        r = dict(
            rack=k,
            h=h,
            mixed=a(y[un], s1),
            clean=a(y[un], s2),
            npos=int(y[un].sum()),
            ntr_iso=int((y & tr & ~sh).sum()),
            ntr_sh=int((sh & tr).sum()),
            sec=round(time.time() - t0),
        )
        open("work/iso.jsonl", "a").write(json.dumps(r) + "\n")
        print(r, flush=True)
