# Stage 1: training samples (all positives for each lead window, 1.5% of other scorable slots) and the event lists
import sys

sys.path.insert(0, "scripts")
from replay_xlib import *

W = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}  # lead in slots, inclusive
for r in sys.argv[1:]:
    if os.path.exists(f"work/rep/x1/{r}.npz"):
        continue
    O = []
    E = []
    g = np.random.default_rng(49 if r == "other" else int(r))
    for n, raw in nodes(r):
        X, y, o, bad, ev, el, fo = load(n, raw)
        k = np.flatnonzero(ev)
        nx = np.full(T, 10**7)
        j = np.searchsorted(k, np.arange(T), "right")
        q = j < len(k)
        nx[q] = k[j[q]] - np.arange(T)[q] - 1
        for z in k:
            E.append(
                (n, z, sh[z], bool(el[z - 3]), bool(el[max(0, z - 7) : z - 2].any()), bool(o[z - 1]), bool(gap[z]))
            )
        use = el & fo
        w = np.flatnonzero(use & ((nx <= 8) | (g.random(T) < 0.015)))
        A, B = feats(X, o, bad, w)
        O.append((np.full(len(w), n, "i2"), w.astype("i4"), np.minimum(nx[w], 10**6).astype("i4"), A, B))
    np.savez(
        f"work/rep/x1/{r}.npz",
        n=np.concatenate([a[0] for a in O]),
        t=np.concatenate([a[1] for a in O]),
        lead=np.concatenate([a[2] for a in O]),
        A=np.concatenate([a[3] for a in O]),
        B=np.concatenate([a[4] for a in O]),
        E=np.array(E, "i4"),
    )
    print(r, len(E), flush=True)
