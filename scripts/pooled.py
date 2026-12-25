import glob, numpy as np, sys
from sklearn.metrics import roc_auc_score as A

for t in sys.argv[1:]:
    q = [np.load(p) for p in glob.glob(f"work/red/ruad_{t}_*.npz")]
    if not q:
        continue
    y = np.concatenate([a["y"] for a in q])
    s = np.concatenate([a["s"] for a in q])
    p = np.concatenate([a["p"] for a in q])
    m = [A(a["y"], a["s"]) for a in q if 0 < a["y"].sum() < len(a["y"])]
    print(
        t,
        "nodes",
        len(q),
        "pooled",
        round(A(y, s), 3),
        "flipped median",
        round(np.median(m), 3),
        "power pooled",
        round(A(y, -p), 3),
        "frac nodes>.5",
        np.mean(np.array(m) > 0.5),
    )
