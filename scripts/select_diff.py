# SR12: "both minus job history" and its weekly interval for the settings F and Q, as in replay5.py
import sys

sys.path.insert(0, "scripts")
from replay_core import *
import pickle

S = Replay("main", follow=True)
tb = np.isin(S.b, list(FOLDS))
uw = np.unique(WK[S.t[tb]])
H = len(uw)
rng = np.random.default_rng(0)
C = np.vstack([np.ones(H), [np.bincount(rng.integers(0, H, H), minlength=H) for _ in range(2000)]])
E = S.el[np.isin(BLK[S.el[:, 1] - S.lo - 1], list(FOLDS))]
ne = np.bincount(np.searchsorted(uw, WK[E[:, 1] - S.lo - 1]).clip(0, H - 1), minlength=H) @ C.T
O = {}
for K in "LSRFQ":
    D = pickle.load(open(f"work/rep/sel/{K}.pkl", "rb"))
    r = lambda s, B: (
        np.bincount(
            np.searchsorted(
                uw, WK[np.concatenate([x["t"][x["kind"] == 1] for x in D if x["set"] == s and x["bud"] == B])]
            ),
            minlength=H,
        )
        @ C.T
        / ne
    )
    for B in (5, 50):
        x = (r("C", B) - r("A", B)) * 100
        O[f"{K}_{B}"] = [float(x[0]), *[float(v) for v in np.quantile(x[1:], [0.025, 0.975])]]
        print(K, B, np.round(O[f"{K}_{B}"], 2))
json.dump(O, open("results/select_diff.json", "w"))
