# SR4: scores for the slots that were left out because one of the next nine labels is missing (all three windows), and the label state of every slot.
import sys, pickle

sys.path.insert(0, "scripts")
from replay_lib import *

W = ("main", "short", "long")
M = {
    (w, q, s): pickle.load(open(f"work/rep/m_{w}_{q}_{s}.pkl", "rb")) for w in W for q in range(153, 159) for s in "ABC"
}
for m in M.values():
    m._n_threads = 1
for r in sys.argv[1:]:
    o_ = f"work/rep/fu/{r}.npz"
    if os.path.exists(o_):
        continue
    O = []
    nn = []
    ob = []
    bd = []
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        nn.append(n)
        ob.append(np.packbits(np.isfinite(y)))
        bd.append(np.packbits(bad))
        w = np.flatnonzero(el & ~fo & (BLK >= 152))
        if not len(w):
            continue
        A, B = feats(X, o, bad, w)
        b = BLK[w]
        P = np.full((len(w), 3, 6), np.nan, "f4")
        for j, v in enumerate(W):
            for i, s in enumerate("ABC"):
                Q = A if s == "A" else B if s == "B" else np.concatenate([A, B], 1)
                for q in np.unique(b):
                    k = b == q
                    if 153 <= q <= 158:
                        P[k, j, i] = M[v, q, s].predict_proba(Q[k])[:, 1]
                    if 153 <= q + 1 <= 158:
                        P[k, j, 3 + i] = M[v, q + 1, s].predict_proba(Q[k])[:, 1]
        O.append((np.full(len(w), n, "i2"), w.astype("i4"), P))
    np.savez(
        o_,
        n=np.concatenate([a[0] for a in O]),
        t=np.concatenate([a[1] for a in O]),
        P=np.concatenate([a[2] for a in O]),
        nodes=np.array(nn),
        ob=np.array(ob),
        bad=np.array(bd),
    )
    print(r, sum(len(a[1]) for a in O), flush=True)
