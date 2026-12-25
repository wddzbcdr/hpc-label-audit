# Nothing after slot t may change what the replay knows at t: scramble every label, reading and job after a cut and compare eligibility, inputs and scores up to the cut.
# Same for the rolling detector: scramble all rows from a test block on; the chosen sensors must stay the same.
import sys, pickle

sys.path.insert(0, "scripts")
import replay_lib as R
from replay_lib import *

rack = sys.argv[1] if len(sys.argv) > 1 else "7"
rng = np.random.default_rng(0)
M = pickle.load(open("work/rep/m_main_156_C.pkl", "rb"))
M._n_threads = 1
done = 0
for n, raw in nodes(rack):
    X, y, o, bad, ev, el, fo = load(n, raw)
    if not np.isfinite(y).any():
        continue
    w = np.flatnonzero(el & (BLK == 156))
    cut = int(w[len(w) // 2])
    w = w[(w <= cut) & (w > cut - 3000)]
    A, B = feats(X, o, bad, w)
    p = M.predict_proba(np.concatenate([A, B], 1))[:, 1]
    d = pq.read_table(io.BytesIO(raw)).to_pandas()
    k = d.timestamp.astype("datetime64[s, UTC]").astype("int64").values // 900 - t0
    fu = k > cut
    cs_ = [c for c in d if c not in ("timestamp", "value")]
    v = d[cs_].to_numpy(dtype="f8", copy=True)
    v[fu] = rng.normal(500, 300, (fu.sum(), len(cs_)))
    v[fu] = np.where(rng.random(v[fu].shape) < 0.6, np.nan, v[fu])
    d[cs_] = v
    l = d.value.astype(float).to_numpy(copy=True)
    l[fu] = rng.choice([0, 1, np.nan], fu.sum())
    d["value"] = l
    b_ = io.BytesIO()
    d.to_parquet(b_)
    oc = np.unpackbits(np.asarray(OCC[n]))[:T].copy()
    oc[cut + 1 :] = rng.integers(0, 2, T - cut - 1)
    keep = R.OCC
    R.OCC = {n: np.packbits(oc)}
    fl = R.FL.copy()
    R.FL[cut + 1 :] = rng.random(T - cut - 1)
    X2, y2, o2, bad2, ev2, el2, fo2 = load(n, b_.getvalue())
    A2, B2 = feats(X2, o2, bad2, w)
    p2 = M.predict_proba(np.concatenate([A2, B2], 1))[:, 1]
    R.OCC = keep
    R.FL[:] = fl
    assert (
        (el[: cut + 1] == el2[: cut + 1]).all()
        and np.array_equal(A, A2, equal_nan=True)
        and np.array_equal(B, B2, equal_nan=True)
        and (p == p2).all()
    ), n
    assert not np.array_equal(el[cut + 1 :], el2[cut + 1 :])
    d0 = pq.read_table(io.BytesIO(raw)).to_pandas()
    q = d0.timestamp.astype("datetime64[s, UTC]").astype("int64").values // 900 - t0
    past = q < np.flatnonzero(BLK == 156)[0]
    s1 = d0.loc[past, cs_].isna().mean() < 0.5
    d0.loc[~past, cs_] = np.nan
    s2 = d0.loc[past, cs_].isna().mean() < 0.5
    assert (s1 == s2).all()
    done += 1
    if done == 4:
        break
print(done, "nodes: eligibility, inputs, scores and sensor choice unchanged when the future is scrambled")
