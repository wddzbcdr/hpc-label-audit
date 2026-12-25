# SR8: scores of the main window with other seeds, all slots that can raise an alert (plan SR4), in the format of replay3.py
import sys, pickle

sys.path.insert(0, "scripts")
from replay_lib import *

SD = (1, 2)
M = {
    (z, q, s): pickle.load(open(f"work/rep/seed/m{z}_main_{q}_{s}.pkl", "rb"))
    for z in SD
    for q in range(153, 159)
    for s in "ABC"
}
for m in M.values():
    m._n_threads = 1
for r in sys.argv[1:]:
    if os.path.exists(f"work/rep/seed/2/main_{r}.npz"):
        continue
    O = {z: [] for z in SD}
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & (BLK >= 152))
        A, B = feats(X, o, bad, w)
        b = BLK[w]
        C = np.concatenate([A, B], 1)
        for z in SD:
            P = np.full((len(w), 6), np.nan, "f4")
            for i, Q in enumerate((A, B, C)):
                for q in np.unique(b):
                    k = b == q
                    if q >= 153:
                        P[k, i] = M[z, q, "ABC"[i]].predict_proba(Q[k])[:, 1]
                    if q + 1 <= 158:
                        P[k, 3 + i] = M[z, q + 1, "ABC"[i]].predict_proba(Q[k])[:, 1]
            O[z].append((np.full(len(w), n, "i2"), w.astype("i4"), fo[w], P))
    for z in SD:
        os.makedirs(f"work/rep/seed/{z}", exist_ok=True)
        np.savez(
            f"work/rep/seed/{z}/main_{r}.npz",
            n=np.concatenate([a[0] for a in O[z]]),
            t=np.concatenate([a[1] for a in O[z]]),
            fo=np.concatenate([a[2] for a in O[z]]),
            P=np.concatenate([a[3] for a in O[z]]),
        )
    print(r, flush=True)
