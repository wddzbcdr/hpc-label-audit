# block bootstrap over events: how wide is the pooled low-power AUC when whole machine-wide events are resampled? weekly blocks on the test period
import pandas as pd, numpy as np, glob, json
from sklearn.metrics import roc_auc_score as A

H = {}
rng = np.random.default_rng(0)
B = np.linspace(-6, 6, 241)
T = []
for p in sorted(glob.glob("work/red/rack_*.parquet")):
    x = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
    x = x[(x.node.astype(str) != "388") & x.lab.notna()]
    g = x.groupby("node", observed=True)
    md = g.pw.transform("median")
    mad = g.pw.transform(lambda v: (v - v.median()).abs().median()) + 1
    r = x.groupby("node", observed=True).cumcount() / g.ts.transform("size")
    s = np.where(x.pw.isna(), 6, -(x.pw - md) / mad).clip(-6, 6)
    k = r.values >= 0.8
    T.append(
        pd.DataFrame(
            dict(
                w=(x.ts.values[k] // 604800).astype("i4"), s=np.digitize(s[k], B).astype("i2"), y=(x.lab.values[k] > 0)
            )
        )
    )
T = pd.concat(T)
W = np.unique(T.w)
n = len(B) + 1
C = np.zeros((len(W), 2, n))
np.add.at(C, (np.searchsorted(W, T.w.values), T.y.values.astype(int), T.s.values), 1)


def auc(c):
    P = c[1] / c[1].sum()
    N = c[0] / c[0].sum()
    return float((P * (np.cumsum(N) - N / 2)).sum())


o = [auc(C[rng.integers(0, len(W), len(W))].sum(0)) for _ in range(2000)]
r = dict(
    weeks=len(W),
    pooled_auc=auc(C.sum(0)),
    ci=list(np.quantile(o, [0.025, 0.975])),
    weeks_with_anom=int((C[:, 1].sum(1) > 0).sum()),
    top_week_share=float(C[:, 1].sum(1).max() / C[:, 1].sum()),
)
print(r)
json.dump(r, open("results/block.json", "w"))
