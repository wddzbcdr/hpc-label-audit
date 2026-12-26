# SR22: main window, scores for the scorable slots that the 36-hour rule for an empty job table masks (gap0). Usage: replay3v.py rack ...
import sys, pickle

sys.path.insert(0, "scripts")
import replay_lib as L
from replay_lib import *

MASKED = np.load("work/gap0.npy")
L.gap = np.zeros(T, bool)
M = {(q, s): pickle.load(open(f"work/rep/m_main_{q}_{s}.pkl", "rb")) for q in range(153, 159) for s in "ABC"}
for m in M.values():
    m._n_threads = 1
os.makedirs("work/rep/masked", exist_ok=True)
for r in sys.argv[1:]:
    if os.path.exists(f"work/rep/masked/{r}.npz"):
        continue
    N, W, FA, FB = [], [], [], []
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        w = np.flatnonzero(el & MASKED & (BLK >= 152) & (BLK <= 158))
        if len(w):
            A, B = feats(X, o, bad, w)
            N.append(np.full(len(w), n, "i2"))
            W.append(w.astype("i4"))
            FA.append(A)
            FB.append(B)
    if not W:
        print(r, 0, flush=True)
        continue
    N, W, A, B = map(np.concatenate, (N, W, FA, FB))
    b = BLK[W]
    P = np.full((len(W), 6), np.nan, "f4")
    for i, s in enumerate("ABC"):
        Q = A if s == "A" else B if s == "B" else np.concatenate([A, B], 1)
        for q in np.unique(b):
            k = b == q
            if 153 <= q <= 158:
                P[k, i] = M[q, s].predict_proba(Q[k])[:, 1]
            if 153 <= q + 1 <= 158:
                P[k, 3 + i] = M[q + 1, s].predict_proba(Q[k])[:, 1]
    np.savez(f"work/rep/masked/{r}.npz", n=N, t=W, P=P)
    print(r, len(W), flush=True)
