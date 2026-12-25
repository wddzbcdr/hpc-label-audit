# Writes a small cache of the main replay: which slots can raise an alert, label state, events, and the scores that any threshold up to the largest target can reach. replay_from_cache.py reads it.
import sys

sys.path.insert(0, "scripts")
from replay_core import *

S = Replay("main", follow=True)
N = np.unique(S.n)
ix = {int(a): i for i, a in enumerate(N)}
row = np.array([ix[a] for a in N])
M = np.zeros((len(N), T), bool)
r = np.searchsorted(N, S.n)
M[r, S.t] = 1
OB = np.array([S.ob[int(a)][0] for a in N])
BD = np.array([S.ob[int(a)][1] for a in N])
O = {}
for i, s in enumerate("ABC"):
    for q in FOLDS:
        for how_, m, sv in (
            ("val", S.val(q, S.P[:, 3 + i]), S.P[:, 3 + i]),
            ("test", (S.b == q) & np.isfinite(S.P[:, i]), S.P[:, i]),
        ):
            if how_ == "val":
                j = np.flatnonzero(m)
                z = sv[j]
                mx = int(min(len(z) - 1, 50 * m.sum() / 96 / 1000 * 60))
                lo = np.partition(z, len(z) - mx - 1)[len(z) - mx - 1]
                j = j[z >= lo]
                assert (z >= lo).sum() < 3 * mx
            else:
                j = np.flatnonzero(m)
                th = min(
                    f["th"]
                    for f in json.load(open("work/rep/v3/folds_main.json"))["folds"]
                    if f["set"] == s and f["fold"] == q
                )
                j = j[sv[j] > th]
            k = np.argsort(S.key[j])
            j = j[k]
            O[f"{how_}_{s}_{q}_key"] = np.diff(S.key[j], prepend=0).astype("i4")
            O[f"{how_}_{s}_{q}_score"] = sv[j]
            O[f"{how_}_{s}_{q}_n"] = int(m.sum())
np.savez_compressed(
    "work/rep/v3/cache_main.npz",
    nodes=N.astype("i2"),
    T=T,
    t0=t0,
    scorable=np.packbits(M, axis=1),
    observed=np.packbits(OB, axis=1),
    anomalous=np.packbits(BD, axis=1),
    events=S.E.astype("i4"),
    shared=np.packbits(sh),
    block=BLK.astype("i2"),
    **O,
)
print(
    os.path.getsize("work/rep/v3/cache_main.npz") / 1e6,
    "MB",
    {k: len(v) for k, v in O.items() if k.startswith("test_") and k.endswith("key")},
)
