# SR11: scores of the main window with other models, all slots that can raise an alert, in the two file formats of replay_core.py. replay_alt_score.py <settings, e.g. SR> <rack> ...
import sys, pickle

sys.path.insert(0, "scripts")
from replay_lib import *

KS = sys.argv[1]
M = {
    (z, q, s): pickle.load(open(f"work/rep/alt/{z}_{q}_{s}.pkl", "rb"))
    for z in KS
    for q in range(153, 159)
    for s in "ABC"
}
for m in M.values():
    if hasattr(m, "_n_threads"):
        m._n_threads = 1
for z in KS:
    os.makedirs(f"work/rep/alt{z}", exist_ok=True)
    os.makedirs(f"work/rep/alt{z}_fu", exist_ok=True)
for r in sys.argv[2:]:
    if all(os.path.exists(f"work/rep/alt{z}_fu/{r}.npz") for z in KS):
        continue
    O = {z: [] for z in KS}
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & (BLK >= 152))
        A, B = feats(X, o, bad, w)
        b = BLK[w]
        C = np.concatenate([A, B], 1)
        for z in KS:
            P = np.full((len(w), 6), np.nan, "f4")
            for i, Q in enumerate((A, B, C)):
                for q in np.unique(b):
                    k = b == q
                    if q >= 153:
                        P[k, i] = M[z, q, "ABC"[i]].predict_proba(Q[k])[:, 1]
                    if q + 1 <= 158:
                        P[k, 3 + i] = M[z, q + 1, "ABC"[i]].predict_proba(Q[k])[:, 1]
            O[z].append((np.full(len(w), n, "i2"), w.astype("i4"), fo[w], P))
    u = np.load(f"work/rep/fu/{r}.npz")
    for z in KS:
        n, t, fo, P = (np.concatenate([a[j] for a in O[z]]) for j in range(4))
        assert (~fo).sum() == len(u["n"]) and (t[~fo] == u["t"]).all()
        np.savez(f"work/rep/alt{z}/main_{r}.npz", n=n[fo], t=t[fo], P=P[fo])
        F = np.full((len(u["n"]), 3, 6), np.nan, "f4")
        F[:, 0] = P[~fo]
        np.savez(f"work/rep/alt{z}_fu/{r}.npz", n=u["n"], t=u["t"], P=F, nodes=u["nodes"], ob=u["ob"], bad=u["bad"])
    print(r, flush=True)
