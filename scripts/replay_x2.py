# Stage 2: train. Fold b: train on blocks < b-1, validate on b-1, test on b. Sets: A calendar/job/history, B sensors, C both.
import sys, glob, pickle, time

sys.path.insert(0, "scripts")
from replay_xlib import *
from sklearn.ensemble import HistGradientBoostingClassifier as H

win = sys.argv[1]
lo, hi = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}[win]
Z = [np.load(f) for f in sorted(glob.glob("work/rep/x1/*.npz"))]
t = np.concatenate([z["t"] for z in Z])
L = np.concatenate([z["lead"] for z in Z])
A = np.concatenate([z["A"] for z in Z])
N = sum(len(z["t"]) for z in Z)
B = np.empty((N, 364), "f4")
_i = 0
for z in Z:
    _b = z["B"]
    B[_i : _i + len(_b)] = _b
    _i += len(_b)
y = (L >= lo) & (L <= hi)
neg = L > 8
b = BLK[t]
print(len(t), y.sum(), neg.sum(), flush=True)
st = time.time()
end = {q: np.flatnonzero(BLK == q)[-1] for q in np.unique(BLK)}
for q in map(int, sys.argv[2:]):
    tr = (b < q - 1) & (y | neg) & (t < end[q - 2] - 96)
    for s, X in (("B", B),):
        Q = X[tr] if X is not None else np.concatenate([A[tr], B[tr]], 1)
        m = H(
            max_iter=150,
            learning_rate=0.07,
            max_leaf_nodes=31,
            min_samples_leaf=60,
            l2_regularization=1,
            max_features=0.3,
            early_stopping=False,
            class_weight="balanced",
            random_state=0,
        ).fit(Q, y[tr])
        pickle.dump(m, open(f"work/rep/mx_{win}_{q}_{s}.pkl", "wb"))
    print(win, q, int(tr.sum()), int(y[tr].sum()), round(time.time() - st), flush=True)
