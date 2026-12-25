import sys, tarfile, io, os, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
k = sys.argv[1]
S = np.load("work/shared.npy")
st = time.time()
out = []
J = json.load(open("work/occ.json"))
_o = np.unpackbits(np.load("work/occ.npy"), axis=1)[:, : J["T"]].astype(bool)
_f = _o.mean(0)
_d = np.diff(np.r_[0, (_f < 0.01).astype(int), 0])
gap = np.zeros(J["T"], bool)
del _o
for _a, _b in zip(np.nonzero(_d == 1)[0], np.nonzero(_d == -1)[0]):
    if _b - _a >= 144:
        gap[max(0, _a - 96) : _b + 96] = 1
with tarfile.open(f"work/all/{k}.tar") as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        n = int(os.path.basename(m.name)[:-8])
        if not os.path.exists(f"work/roll/{n}.npz") or n == 388 or n % 3:
            continue
        z = np.load(f"work/roll/{n}.npz")
        q = z["idle"] & ~gap[z["ts"] // 900 - J["t0"]] & np.isfinite(z["rf"]) & ~(z["y"] & np.isin(z["ts"], S))
        ts, y = z["ts"][q], z["y"][q]
        if not 5 <= y.sum() <= len(y) - 50:
            continue
        d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
        t = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        c = [x for x in d if x.endswith(("_avg", "_std"))]
        d = d[c].astype("f4").set_index(t)
        d = d[~d.index.duplicated()].loc[ts].reset_index(drop=True)
        b = ts.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        num = 0
        den = 0
        for v in np.unique(b):
            g = b == v
            Y = y[g]
            n1 = Y.sum()
            n0 = len(Y) - n1
            if n1 == 0 or n0 == 0:
                continue
            r = d[g].rank()
            num = num + (r[Y].sum() - n1 * (n1 + 1) / 2)
            den += n1 * n0
        if den:
            a = num / den
            a[d.isna().mean() > 0.5] = np.nan
            a["node"] = n
            out.append(a)
pd.DataFrame(out).to_parquet(f"work/uni/{k}.parquet")
print(k, len(out), round(time.time() - st), flush=True)
