# Models trained again with sensors chosen from past rows only, against the scores used in the paper, sample by sample
import numpy as np, glob, os, json

W = "work/"
n = s = bad = 0
for p in glob.glob(W + "strict/roll/*.npz") + glob.glob(W + "strict/rollall/*.npz"):
    q = p.replace("strict/", "")
    if not os.path.exists(q):
        continue  # node without labels
    a = np.load(p)
    o = np.load(q)
    x = a["rf"][np.searchsorted(a["ts"], o["ts"])]
    bad += not (np.array_equal(x, o["rf"], equal_nan=True) and np.isfinite(a["rf"]).sum() == np.isfinite(o["rf"]).sum())
    n += 1
    s += int(np.isfinite(x).sum())
R = dict(nodes=n, scores=s, nodes_that_differ=int(bad))
print(R)
json.dump(R, open(W + "strict/strict_rerun.json", "w"))
