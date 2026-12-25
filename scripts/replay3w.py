# SR15: main window, scores for the scorable slots in the weeks that the week rule leaves out
import sys, pickle

sys.path.insert(0, "scripts")
import replay_lib as L
from replay_lib import *

L.gap = np.load("work/gap0.npy")
OUT5 = np.load("work/gapr5.npy") & ~L.gap  # load() then drops only periods with an empty job table
M = {(q, s): pickle.load(open(f"work/rep/m_main_{q}_{s}.pkl", "rb")) for q in range(153, 159) for s in "ABC"}
for m in M.values():
    m._n_threads = 1
os.makedirs("work/rep/wk", exist_ok=True)
for r in sys.argv[1:]:
    o_ = f"work/rep/wk/{r}.npz"
    if os.path.exists(o_):
        continue
    O = []
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & OUT5 & (BLK >= 152) & (BLK <= 158))
        if not len(w):
            continue
        A, B = feats(X, o, bad, w)
        b = BLK[w]
        P = np.full((len(w), 6), np.nan, "f4")
        for i, s in enumerate("ABC"):
            Q = A if s == "A" else B if s == "B" else np.concatenate([A, B], 1)
            for q in np.unique(b):
                k = b == q
                if 153 <= q <= 158:
                    P[k, i] = M[q, s].predict_proba(Q[k])[:, 1]
                if 153 <= q + 1 <= 158:
                    P[k, 3 + i] = M[q + 1, s].predict_proba(Q[k])[:, 1]
        O.append((np.full(len(w), n, "i2"), w.astype("i4"), P))
    np.savez(
        o_,
        n=np.concatenate([a[0] for a in O]),
        t=np.concatenate([a[1] for a in O]),
        P=np.concatenate([a[2] for a in O]),
    )
    print(r, sum(len(a[1]) for a in O), flush=True)
