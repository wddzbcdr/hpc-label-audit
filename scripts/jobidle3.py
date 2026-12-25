# rescore the stored trained detectors (test part) against normals without a job
import numpy as np, json, glob, re
from sklearn.metrics import roc_auc_score as A

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
S = np.load("work/shared.npy")
fl = O.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
import collections

W = collections.Counter()
for p in glob.glob("work/red/*.npz"):
    if p.split("/")[-1][:-4].isdigit():
        z = np.load(p)
        W.update((z["ts"][z["y"] > 0] // 604800).tolist())
TOP = W.most_common(1)[0][0]
print("top week", TOP * 604800, W.most_common(3), sum(W.values()))
R = {}
rng = np.random.default_rng(0)


def add(nm, s, y, k, ts):
    n, k = k
    g = ~gap[k] & (ts // 604800 != TOP)
    o = O[n, k]
    sh = np.isin(ts, S)
    for v, w in (("all", g), ("idle", g & (y | ~o)), ("idle", None), ("iso", g & (y | ~o) & ~sh)):
        if w is None:
            continue
        if v != "all":
            w = w & ~(y & o)
        Y = y[w]
        if 5 <= Y.sum() <= len(Y) - 50:
            R.setdefault(nm, {}).setdefault(v, []).append(A(Y, s[w]))


for p in sorted(glob.glob("work/red/*.npz")):
    b = p.split("/")[-1][:-4]
    z = np.load(p)
    if b.isdigit() and b != "388":
        k = (int(b), z["ts"] // 900 - t0)
        for nm, s in (("pw", -z["pw"]), ("rf", z["rf"]), ("pca", z["pca"]), ("zm", z["zm"])):
            add(nm, np.nan_to_num(s), z["y"] > 0, k, z["ts"])
    elif b.startswith("ruad_full_"):
        n = int(re.search(r"(\d+)", b)[1])
        if "ts" in z:
            add("ruad", z["s"], z["y"] > 0, (n, z["ts"] // 900 - t0), z["ts"])
o = {}
for nm, x in R.items():
    for v, a in x.items():
        a = np.array(a)
        b = np.median(rng.choice(a, (2000, len(a))), 1)
        o[nm + "_" + v] = [float(np.median(a)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(a)]
        print(nm, v, np.round(o[nm + "_" + v], 3))
json.dump(o, open("results/jobidle2_noweek.json", "w"), indent=1)
