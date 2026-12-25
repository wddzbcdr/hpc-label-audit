# Stage 3: score every scorable slot of the validation and test block of each fold
import sys, pickle

sys.path.insert(0, "scripts")
from replay_lib import *

win = sys.argv[1]
M = {(q, s): pickle.load(open(f"work/rep/m_{win}_{q}_{s}.pkl", "rb")) for q in range(153, 159) for s in "ABC"}
for m in M.values():
    m._n_threads = 1
for r in sys.argv[2:]:
    o_ = f"work/rep/s3/{win}_{r}.npz"
    if os.path.exists(o_):
        continue
    O = []
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & fo & (BLK >= 152))
        A, B = feats(X, o, bad, w)
        b = BLK[w]
        P = np.full((len(w), 6), np.nan, "f4")  # A,B,C as test; A,B,C as validation
        for i, s in enumerate("ABC"):
            Q = A if s == "A" else B if s == "B" else np.concatenate([A, B], 1)
            for q in np.unique(b):
                k = b == q
                if q >= 153:
                    P[k, i] = M[q, s].predict_proba(Q[k])[:, 1]
                if q + 1 <= 158:
                    P[k, 3 + i] = M[q + 1, s].predict_proba(Q[k])[:, 1]
        O.append((np.full(len(w), n, "i2"), w.astype("i4"), P))
    np.savez(
        o_,
        n=np.concatenate([a[0] for a in O]),
        t=np.concatenate([a[1] for a in O]),
        P=np.concatenate([a[2] for a in O]),
    )
    print(r, flush=True)
