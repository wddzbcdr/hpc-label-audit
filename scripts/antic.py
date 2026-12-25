# Anticipation: standard protocol vs onset-only (sample currently healthy) and shared-event-free
import pandas as pd, numpy as np, glob, json
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H

D = pd.concat([pd.read_parquet(p) for p in glob.glob("work/red/rack_*.parquet")], ignore_index=True)
D["node"] = D.node.astype(str)
D = D[(D.node != "388") & D.lab.notna()].sort_values(["node", "ts"]).reset_index(drop=True)
D["bad"] = (D.lab > 0).astype("int8")
g = D.groupby("ts").bad.agg(["mean", "size"])
D["fl"] = D.ts.map(g["mean"]).astype("f4")
sh = set(g.index[(g["mean"] >= 0.1) & (g["size"] >= 0.5 * g["size"].max())])
D["shared"] = D.ts.isin(sh)
cut = D.ts.min() + 0.8 * (D.ts.max() - D.ts.min())
dt = pd.to_datetime(D.ts, unit="s", utc=True).dt.tz_convert("Europe/Rome")
D["how"] = dt.dt.dayofweek * 24 + dt.dt.hour
gb = D.groupby("node")
for k in (1, 4, 24):
    D[f"pw{k}"] = gb.pw.shift(k)
D["pm"] = gb.pw.transform(lambda s: s.rolling(24, min_periods=1).mean())
med = gb.pw.transform("median")
D["rel"] = D.pw / med
NX = np.full(len(D), np.inf)
NS = np.zeros(len(D), bool)
for n, ix in D.groupby("node").indices.items():
    t = D.ts.values[ix]
    bb = np.where(D.bad.values[ix] == 1)[0]
    if len(bb):
        j = np.searchsorted(bb, np.arange(len(ix)), "right")
        o = j < len(bb)
        NX[ix[o]] = t[bb[j[o]]] - t[o]
        NS[ix[o]] = D.shared.values[ix][bb[j[o]]]
F = ["pw", "rel", "pw1", "pw4", "pw24", "pm", "amb"]
out = []
for h in (4, 24, 96):
    # label by real time: any anomaly in (t, t+h*15min]
    nxt, ns = NX, NS
    ts = D.ts.values
    b = D.bad.values
    y = (nxt <= h * 900).astype(int)
    tr = (D.ts < cut - h * 900).values
    te = (D.ts >= cut).values
    t2 = np.where(tr)[0][::20]
    m = H(max_iter=100, random_state=0).fit(D.loc[t2, F + ["bad"]], y[t2])
    s = np.zeros(len(D))
    s[te] = m.predict_proba(D.loc[te, F + ["bad"]])[:, 1]
    q = te & (b == 0)
    t3 = t2[b[t2] == 0]
    mo = H(max_iter=100, random_state=0).fit(D.loc[t3, F], y[t3])
    so = np.zeros(len(D))
    so[q] = mo.predict_proba(D.loc[q, F])[:, 1]
    r = dict(
        h=h / 4,
        all_model=A(y[te], s[te]),
        all_last=A(y[te], b[te]),
        onset_model=A(y[q], s[q]),
        onset_trained=A(y[q], so[q]),
        onset_power=A(y[q], -D.pw.fillna(0).values[q]),
        share_pos_already_bad=b[te][y[te] == 1].mean(),
        onset_pos_shared=ns[q][y[q] == 1].mean(),
    )
    q2 = q & ~((y == 1) & ns)
    r["onset_unshared"] = A(y[q2], so[q2]) if y[q2].sum() else None
    r["n_onset_pos"] = int(y[q].sum())
    out.append(r)
print(D.node.nunique(), "nodes")
print(pd.DataFrame(out).round(3).T.to_string())
