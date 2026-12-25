import pandas as pd, numpy as np, glob

t = 0
mn = 9e18
mx = 0
c = np.zeros(1000, int)
for p in glob.glob("work/red/rack_*.parquet"):
    x = pd.read_parquet(p, columns=["ts", "lab"])
    v = x.ts.values[x.lab.notna().values]
    c += np.bincount((v - 1580515200) // (7 * 86400), minlength=1000)
w = np.where(c > 0)[0]
f = lambda i: pd.Timestamp(1580515200 + i * 604800, unit="s").strftime("%Y-%m-%d")
print(c.sum(), f(w[0]), f(w[-1]), "empty weeks", [f(i) for i in range(w[0], w[-1]) if c[i] == 0])
