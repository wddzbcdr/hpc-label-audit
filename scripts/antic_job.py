# ALL IPMI features (352 cols), per-rack model, chronological split at one common date; standard vs onset-only vs unshared
import sys, tarfile, io, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H

J = json.load(open("work/occ.json"))
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, : J["T"]].astype(bool)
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
                d["_o"] = O[int(m.name.split("/")[-1][:-8]), np.clip(ts[keep] // 900 - J["t0"], 0, J["T"] - 1)]
                P.append(d)
    for i in range(len(P)):
        P[i] = P[i][P[i]._o.values & ~P[i]._b.values]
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
    ts = D._ts.values
    sh = D._sh.values
    for h in (1, 6):
        y = D._nx.values <= h * 3600
        tr = ts < CUT - h * 3600
        if y[tr].sum() < 5 or y[te].sum() < 5:
            continue
        p = H(max_iter=120, learning_rate=0.08, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        yt = y[te]
        un = ~(yt & sh[te])
        th = np.quantile(p[~yt], 0.99)
        a = lambda y, s: float(A(y, s)) if y.sum() >= 5 else None
        r = dict(
            rack=k,
            h=h,
            auc=a(yt, p),
            auc_un=a(yt[un], p[un]),
            pos=int(yt.sum()),
            pos_un=int(yt[un].sum()),
            rec=float((p[yt] > th).mean()),
            rec_un=float((p[un & yt] > th).mean()) if (un & yt).any() else None,
            neg=int((~yt).sum()),
            tr_pos=int(y[tr].sum()),
            sec=round(time.time() - t0),
        )
        open("work/antic_job.jsonl", "a").write(json.dumps(r) + "\n")
        print(r, flush=True)
