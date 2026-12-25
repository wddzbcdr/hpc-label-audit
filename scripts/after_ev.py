# fleet, 31 months: how many isolated label onsets fall within 48 h after a machine-wide idle window or labelled machine-wide event?
import pandas as pd, numpy as np, glob, json

r = json.load(open("results/results.json"))
T = sorted({int(pd.Timestamp(e["start"]).timestamp()) for e in r["events"] + r["windows"]})
S = np.load("work/shared.npy")


def near(ts, h):
    i = np.searchsorted(T, ts, "right") - 1
    return (i >= 0) & (ts - np.array(T)[np.maximum(i, 0)] <= h * 3600)


tot = 0
c = {24: 0, 48: 0, 72: 0}
b = dict.fromkeys(c, 0)
nr = 0
sm = 0
sn = dict.fromkeys(c, 0)
D = []
for p in glob.glob("work/red/rack_*.parquet"):
    x = pd.read_parquet(p, columns=["ts", "lab", "node"])
    x = x[x.lab.notna() & (x.node.astype(str) != "388")].sort_values(["node", "ts"])
    nr += len(x)
    for h in c:
        b[h] += near(x.ts.values, h).sum()
    q = x[x.lab > 0]
    q = q[~q.ts.isin(S)]
    sm += len(q)
    for h in c:
        sn[h] += near(q.ts.values, h).sum()
    a = x[x.lab > 0]
    st = a[(a.groupby("node", observed=True).ts.diff().fillna(1e9) > 6 * 3600)]
    st = st[~st.ts.isin(S)]
    tot += len(st)
    D.append(st.ts.values)
    for h in c:
        c[h] += near(st.ts.values, h).sum()
D = np.concatenate(D)
o = dict(
    isolated_onsets=int(tot),
    **{f"on_{h}": float(c[h] / tot) for h in c},
    **{f"time_{h}": float(b[h] / nr) for h in c},
    **{f"samples_{h}": float(sn[h] / sm) for h in c},
)
d = pd.Series(D // 86400).value_counts()
o["top10days"] = float(d.head(10).sum() / len(D))
o["days"] = len(d)
print(json.dumps(o, indent=0))
json.dump(o, open("results/after_events.json", "w"))
