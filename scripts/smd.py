import glob, os, numpy as np, json
from sklearn.metrics import roc_auc_score as A

R = glob.glob("work/smd/*/ServerMachineDataset")[0]
o = []
for p in sorted(glob.glob(R + "/test/*.txt")):
    m = os.path.basename(p)
    x = np.loadtxt(p, delimiter=",")
    tr = np.loadtxt(R + "/train/" + m, delimiter=",")
    y = np.loadtxt(R + "/test_label/" + m).astype(int)
    b = np.diff(np.r_[0, y, 0])
    st = np.where(b == 1)[0]
    en = np.where(b == -1)[0]
    mu, sd = tr.mean(0), tr.std(0) + 1e-3
    z = np.clip(np.abs((x - mu) / sd), 0, 10).mean(1)
    single = [A(y, x[:, j]) if x[:, j].std() > 0 else 0.5 for j in range(x.shape[1])]
    lev = x.mean(1)
    thr = np.quantile(z[y == 0], 0.99)
    al = z > thr
    o.append(
        (
            m,
            len(st),
            y.mean(),
            A(y, z),
            A(y, lev),
            max(max(single), 1 - min(single)),
            np.mean([al[a:b].any() for a, b in zip(st, en)]),
            np.mean([al[a] for a in st]),
        )
    )
a = np.array([r[1:] for r in o], float)
print("machines", len(o), "events", int(a[:, 0].sum()))
print(
    "mean: anomaly rate %.3f | |z|-mean AUC %.3f | mean-level AUC %.3f | best single metric (oracle pick) %.3f | event hit@1%%FPR %.3f | onset hit %.3f"
    % tuple(a[:, 1:].mean(0))
)
