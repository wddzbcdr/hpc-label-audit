# SR17, stage 3: score every slot that can raise an alert, in the validation and test block of each fold
import sys, pickle

sys.path.insert(0, "scripts")
from trend1 import *

M = {(q, s): pickle.load(open(f"work/rep/mt_{q}_{s}.pkl", "rb")) for q in range(153, 159) for s in "BC"}
for m in M.values():
    m._n_threads = 1
os.makedirs("work/rep/tr3", exist_ok=True)
for r in sys.argv[1:]:
    o_ = f"work/rep/tr3/{r}.npz"
    if os.path.exists(o_):
        continue
    O = []
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & (BLK >= 152) & (BLK <= 158))
        if not len(w):
            continue
        A, B = feats(X, o, bad, w)
        Q = np.concatenate([A, B, trend(X, w)], 1)
        b = BLK[w]
        P = np.full((len(w), 4), np.nan, "f4")
        for i, s in enumerate("BC"):
            G = Q[:, NA:] if s == "B" else Q
            for q in np.unique(b):
                k = b == q
                if q >= 153:
                    P[k, i] = M[q, s].predict_proba(G[k])[:, 1]
                if q + 1 <= 158:
                    P[k, 2 + i] = M[q + 1, s].predict_proba(G[k])[:, 1]
        O.append((np.full(len(w), n, "i2"), w.astype("i4"), P))
    if O:
        np.savez(
            o_,
            n=np.concatenate([a[0] for a in O]),
            t=np.concatenate([a[1] for a in O]),
            P=np.concatenate([a[2] for a in O]),
        )
        print(r, flush=True)
