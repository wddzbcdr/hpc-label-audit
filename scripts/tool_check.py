import sys

sys.path.insert(0, "labelaudit")
sys.dont_write_bytecode = True
import numpy as np, pandas as pd, glob, json, labelaudit as la, time

J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, :T].astype(bool)
fl = O.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
L = []
for p in glob.glob("work/red/*.npz"):
    b = p.split("/")[-1][:-4]
    if not b.isdigit() or b == "388":
        continue
    z = np.load(p)
    k = z["ts"] // 900 - t0
    g = ~gap[k]
    L.append(
        pd.DataFrame(
            dict(
                node=np.int32(b),
                time=pd.to_datetime(k[g] * 900 + t0 * 900, unit="s"),
                label=z["y"][g] > 0,
                busy=O[int(b), k[g]],
                pw=-z["pw"][g].astype("f4"),
                rf=z["rf"][g].astype("f4"),
            )
        )
    )
D = pd.concat(L, ignore_index=True)
D = D.drop_duplicates(["node", "time"])
print(len(D))
print(la.describe(D))
for c in ("pw", "rf"):
    t = time.time()
    print(c, round(D[c].isna().mean(), 3))
    print(la.audit(D.rename(columns={c: "score"})[["node", "time", "label", "busy", "score"]]).round(3).to_string())
    print(round(time.time() - t), "s")
