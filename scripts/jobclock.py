# do the job table and the telemetry share a clock? power change around job starts on nodes that were empty for 2 h; and lag of the best correlation
import pandas as pd, numpy as np, glob, json

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T]
L = range(-12, 13)
acc = {l: [] for l in L}
ev = []
for p in sorted(glob.glob("work/red/rack_*.parquet"))[::6]:
    D = pd.read_parquet(p, columns=["ts", "node", "pw"]).dropna()
    for n, x in D.groupby("node", observed=True):
        x = x.sort_values("ts")
        k = x.ts.values // 900 - t0
        ok = (k > 20) & (k < T - 20)
        k = k[ok]
        w = x.pw.values[ok]
        n = int(n)
        g = np.full(T, np.nan)
        g[k] = w
        for l in L:
            acc[l].append(np.corrcoef(w, O[n, k - l])[0, 1])
        o = O[n].astype(int)
        s = np.nonzero(np.diff(o) == 1)[0] + 1
        s = s[(s > 8) & (s < T - 16)]
        s = [i for i in s if o[i - 8 : i].sum() == 0 and o[i : i + 8].all()]
        if s:
            ev.append(np.nanmean(np.stack([g[i - 6 : i + 8] for i in s]), 0))
m = {l * 15: round(float(np.nanmean(v)), 3) for l, v in acc.items()}
print("best lag (min, telemetry later than jobs)", max(m, key=m.get), m)
print("power around job start, slots -6..+7:", np.round(np.nanmean(ev, 0), 0), len(ev), "nodes")
