# SR17, stage 2: train as replay2.py, with the trend inputs added. B: sensors, C: job history and sensors.
import sys, glob, pickle, time

sys.path.insert(0, "scripts")
from replay_lib import *
from sklearn.ensemble import HistGradientBoostingClassifier as H

F = sorted(glob.glob("work/rep/s1/*.npz"))
Z = [np.load(f) for f in F]
t = np.concatenate([z["t"] for z in Z])
L = np.concatenate([z["lead"] for z in Z])
b = BLK[t]
y = (L >= 2) & (L <= 6)
neg = L > 8
X = np.concatenate(
    [np.concatenate([z["A"], z["B"], np.load(f.replace("/s1/", "/tr1/"))["D"]], 1) for f, z in zip(F, Z)]
).astype("f4")
print(X.shape, flush=True)
end = {q: np.flatnonzero(BLK == q)[-1] for q in np.unique(BLK)}
for q in map(int, sys.argv[1:]):
    tr = (b < q - 1) & (y | neg) & (t < end[q - 2] - 96)
    for s in "BC":
        st = time.time()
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
        ).fit(X[tr][:, NA:] if s == "B" else X[tr], y[tr])
        pickle.dump(m, open(f"work/rep/mt_{q}_{s}.pkl", "wb"))
        print(q, s, int(tr.sum()), round(time.time() - st), flush=True)
