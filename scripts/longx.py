import sys, tarfile, io, os, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, warnings

warnings.filterwarnings("ignore")
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
O = np.load("work/occ.npy", mmap_mode="r")
S = np.load("work/shared.npy")
E = pd.read_parquet("work/ad/outages.parquet")
k = sys.argv[1]
st = time.time()
out = []
o_all = np.unpackbits(np.asarray(O), axis=1)[:, :T].astype(bool)
fl = o_all.mean(0)
d = np.diff(np.r_[0, (fl < 0.01).astype(int), 0])
gap = np.zeros(T, bool)
for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
    if b - a >= 144:
        gap[max(0, a - 96) : b + 96] = 1
os.makedirs("work/longx", exist_ok=True)
with tarfile.open(f"work/all/{k}.tar") as tf:
    for m in tf:
        if not m.name.endswith(".parquet"):
            continue
        n = int(os.path.basename(m.name)[:-8])
        if n == 388:
            continue
        d = pq.read_table(io.BytesIO(tf.extractfile(m).read())).to_pandas()
        d = d[d.value.notna()].sort_values("timestamp")
        ts = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values
        y = (d.value.astype(float) > 0).values
        ix = ts // 900 - t0
        c = sorted(x for x in d if x.endswith("_avg"))
        X = d[c].astype("f4")
        X.index = pd.to_datetime(ts, unit="s")
        busy = np.zeros(len(d), bool)
        q = (ix >= 0) & (ix < T)
        busy[q] = o_all[n, ix[q]] & ~gap[ix[q]]
        w = np.flatnonzero(y)
        j = np.searchsorted(w, np.arange(len(y)), "right")
        has = j < len(w)
        nx = np.full(len(y), 1e9)
        nt = np.full(len(y), -1)
        nt[has] = ts[w[j[has]]]
        nx[has] = nt[has] - ts[has]
        e = E[E.node == n].set_index("s").h.to_dict()
        h = np.array([e.get(v, np.nan) if v >= 0 else np.nan for v in nt])  # length of the next onset if isolated
        base = busy & ~y
        r = np.random.default_rng(n)
        pos = base & (nx <= 86400) & ~np.isnan(h)
        neg = np.flatnonzero(base & (nx > 2 * 86400))
        neg = r.choice(neg, min(400, len(neg)), False)
        i = np.sort(np.r_[np.flatnonzero(pos), neg])
        if len(i) == 0:
            continue
        wk = X.shift(1).rolling("7D", min_periods=96).mean()
        s6 = X.rolling("6h", min_periods=4).mean()
        F = (
            pd.concat(
                [X.iloc[i], (X.iloc[i] - wk.iloc[i]).add_suffix("_d"), (s6.iloc[i] - wk.iloc[i]).add_suffix("_t")],
                axis=1,
            )
            .astype("f4")
            .reset_index(drop=True)
        )
        F["_node"] = n
        F["_ts"] = ts[i]
        F["_nx"] = np.where(pos[i], nx[i], 1e9)
        F["_h"] = np.where(pos[i], h[i], np.nan)
        F["_on"] = np.where(pos[i], nt[i], -1)
        out.append(F)
pd.concat(out).to_parquet(f"work/longx/{k}.parquet")
print(k, len(out), round(time.time() - st), flush=True)
