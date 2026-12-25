# Idle confound on node 388 + block bootstrap over episodes + pre-onset signal
import pandas as pd, numpy as np, json
from sklearn.metrics import roc_auc_score as A

d = pd.read_parquet("work/m100/388.parquet").sort_values("timestamp").reset_index(drop=True)
f = [c for c in d.columns if c not in ("timestamp", "value")]
d = d[d.value.notna() & ~d[f].isna().any(axis=1)].reset_index(drop=True)
y = (d.value.astype(float) > 0).values
pw = d.total_power_avg.values
t = d.timestamp
c = int(len(d) * 0.8)
print("power AUC train-part %.3f test-part %.3f all %.3f" % (A(y[:c], -pw[:c]), A(y[c:], -pw[c:]), A(y, -pw)))
idle = pw < 350
print(
    "idle share: normal %.3f anomalous %.3f" % (idle[~y].mean(), idle[y].mean()), "; P(anom|idle)=%.4f" % y[idle].mean()
)
ix = np.where(y)[0]
e = np.full(len(y), -1)
k = 0
e[ix[0]] = 0
for a, b in zip(ix[:-1], ix[1:]):
    k += (t[b] - t[a]) > pd.Timedelta("6h")
    e[b] = k
n = k + 1
print("episodes", n, "sizes", np.bincount(e[e >= 0]).tolist())
rng = np.random.default_rng(0)


def boot(s, mask=None, B=300):
    m = np.ones(len(y), bool) if mask is None else mask
    neg = rng.choice(s[m & ~y], min(5000, (m & ~y).sum()), replace=False)
    E = [s[m & (e == i)] for i in range(n)]
    E = [x for x in E if len(x)]
    r = []
    for _ in range(B):
        P = np.concatenate([E[i] for i in rng.integers(0, len(E), len(E))])
        r.append(A(np.r_[np.ones(len(P)), np.zeros(len(neg))], np.r_[P, neg]))
    eq = np.mean([A(np.r_[np.ones(len(x)), np.zeros(len(neg))], np.r_[x, neg]) for x in E])
    return "AUC %.3f [%.3f,%.3f] episode-averaged %.3f (n_ep=%d)" % (
        A(y[m], s[m]),
        *np.quantile(r, [0.025, 0.975]),
        eq,
        len(E),
    )


print("low power, all      ", boot(-pw))
print("low power, idle only", boot(-pw, idle))
for s in ["ambient_avg", "p0_core0_temp_avg", "gpu0_core_temp_avg", "fan0_0_avg", "p0_vdd_temp_avg", "pcie_avg"]:
    if s in d:
        print("idle only", s, boot(d[s].values, idle))
# pre-onset: is power already low before the first flagged sample?
on = [np.where(e == i)[0][0] for i in range(n)]
for h in (0, 1, 2, 4, 8, 24):
    v = [pw[o - h] for o in on if o - h >= 0 and (t[o] - t[o - h]) == pd.Timedelta(minutes=15 * h)]
    print(
        "lag %d samples: idle fraction %.2f of %d (base %.2f)"
        % (h, np.mean(np.array(v) < 350), len(v), idle[~y].mean())
    )
