import pandas as pd, numpy as np, glob

o = []
for p in glob.glob("work/red/rack_*.parquet"):
    d = pd.read_parquet(p)
    d = d[d.lab.notna() & ~d.miss & d.pw.notna()]
    T = []
    for n, a in d.groupby("node"):
        t = a.ts.values
        T.append(t[int(len(t) * 0.8) :])
    m = min(map(len, T))
    S = np.stack([t[:m] for t in T])
    sp = (S.max(0) - S.min(0)) / 3600
    o.append((p[-8 : -8 + 5], len(T), np.median(sp), sp.max(), (sp == 0).mean()))
o = pd.DataFrame(o, columns=["f", "nodes", "median_spread_h", "max_h", "aligned_frac"])
print(o.describe().round(3).to_string())
