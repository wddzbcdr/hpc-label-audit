# SR11: other model settings for the main window. replay_alt_train.py <L|S|R>. Same training rows and folds as replay2.py.
import sys, glob, pickle, time

sys.path.insert(0, "scripts")
from replay_lib import *
from alt_models import make

K = sys.argv[1]
os.makedirs("work/rep/alt", exist_ok=True)
Z = [np.load(f) for f in sorted(glob.glob("work/rep/s1/*.npz"))]
t = np.concatenate([z["t"] for z in Z])
L = np.concatenate([z["lead"] for z in Z])
A = np.concatenate([z["A"] for z in Z])
B = np.concatenate([z["B"] for z in Z])
y = (L >= 2) & (L <= 6)
neg = L > 8
b = BLK[t]
st = time.time()
end = {q: np.flatnonzero(BLK == q)[-1] for q in np.unique(BLK)}
for q in [int(a) for a in sys.argv[2:]] or range(153, 159):
    tr = (b < q - 1) & (y | neg) & (t < end[q - 2] - 96)
    for s in "ABC":
        f = f"work/rep/alt/{K}_{q}_{s}.pkl"
        if os.path.exists(f):
            continue
        X = {"A": A, "B": B}[s][tr] if s != "C" else np.concatenate([A[tr], B[tr]], 1)
        pickle.dump(make(K).fit(X, y[tr]), open(f + ".tmp", "wb"))
        os.rename(f + ".tmp", f)
    print(K, q, int(tr.sum()), int(y[tr].sum()), round(time.time() - st), flush=True)
