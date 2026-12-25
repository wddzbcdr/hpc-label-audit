# SR18, description: how often the GPU counters move, and how often they moved in the 24 hours before a new event
import sys, json

sys.path.insert(0, "scripts")
from replay_core import *
import raw_feats as RF

J = int(np.datetime64("2022-01-01", "s").astype("i8")) // 900 - t0
A = int(np.datetime64("2022-03-02", "s").astype("i8")) // 900 - t0
E = int(np.datetime64("2022-09-01", "s").astype("i8")) // 900 - t0
S = Replay("main", follow=True)
LN = sorted(map(int, json.load(open("work/tarindex.json"))))
POS = {n: i for i, n in enumerate(LN)}
use = np.array(sorted({int(n) for n in np.unique(S.n)}))
el = S.el
el = el[(el[:, 1] - S.lo - 1 >= A) & (el[:, 1] < E)]
u = (S.t >= A) & (S.t < E)
sn, st = S.n[u], S.t[u]
R = {"nodes": len(use), "events": len(el), "isolated": int((el[:, 2] == 0).sum())}
for k in ("ecc_sbe_volatile_total", "ecc_dbe_volatile_total", "retired_pages_sbe", "retired_pages_dbe", "xid_errors"):
    up = None
    for g in range(4):
        P = []
        for m in RF.MONTHS:
            f = f"work/rawm/{m}/Gpu{g}_{k}.npz"
            ns = RF.calendar.monthrange(2000 + int(m[:2]), int(m[3:]))[1] * 96
            P.append(np.load(f)["mx"].astype("f4") if os.path.exists(f) else np.full((len(LN), ns), np.nan, "f4"))
        a = np.concatenate(P, 1)
        fin = np.isfinite(a)
        last = np.maximum.accumulate(np.where(fin, np.arange(a.shape[1]), -1), 1)
        prev = np.concatenate([np.full((len(a), 1), -1), last[:, :-1]], 1)
        v = np.take_along_axis(a, np.maximum(prev, 0), 1)
        d = a - v
        x = fin & (prev >= 0) & ((d != 0) if k == "xid_errors" else (d > 0))
        up = x if up is None else up | x
    c = np.concatenate([np.zeros((len(up), 1), "i4"), np.cumsum(up, 1, dtype="i4")], 1)
    # did the counter move in the 96 slots that end with slot t
    moved = lambda n, t: (
        (
            c[np.array([POS[int(q)] for q in n]), t - J + 1]
            - c[np.array([POS[int(q)] for q in n]), np.maximum(t - J + 1 - 96, 0)]
        )
        > 0
    )
    w = moved(el[:, 0], el[:, 1] - S.lo - 1)
    iso = el[:, 2] == 0
    R[k] = {
        "nodes_moved": int(up[[POS[n] for n in use]].any(1).sum()),
        "slots_moved": int(up[[POS[n] for n in use]].sum()),
        "events_before": int(w.sum()),
        "isolated_before": int((w & iso).sum()),
        "share_isolated": float(w[iso].mean()),
        "share_slots": float(moved(sn, st).mean()),
    }
    print(k, R[k], flush=True)
print(R["nodes"], R["events"], R["isolated"])
json.dump(R, open("work/rep/v3/raw_counters.json", "w"), indent=1)
