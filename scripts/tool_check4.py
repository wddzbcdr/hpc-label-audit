# labelaudit.replay_alerts (version 1.1 rules) against replay_core: test block May to Aug 2022, limit from Jan to Apr 2022, sets A, B and C, 12 racks
import sys

sys.path.insert(0, "labelaudit")
sys.path.insert(0, "scripts")
from replay_core import *
import labelaudit as la

S = Replay("main", follow=True)
L = {}
for r in range(0, 48, 4):
    d = pd.read_parquet(f"work/red/rack_{r}.parquet", columns=["node", "ts", "lab"])
    d = d[d.lab.notna() & (d.node.astype(str) != "388")]
    for a, h in d.groupby("node", observed=True):
        L[int(a)] = h
k0, k1, k2 = [np.flatnonzero(BLK == q)[i] for q, i in ((156, 0), (157, 0), (157, -1))]
u = np.isin(S.n, list(L))
for si, s in enumerate("ABC"):
    D = []
    for a, h in L.items():
        k = h.ts.values // 900 - t0
        m = (k >= k0 - 30) & (k <= k2 + 9)
        k = k[m]
        z = np.full(T, np.nan)
        i0, i1 = np.searchsorted(S.key, [a * T, (a + 1) * T])
        t = S.t[i0:i1]
        b = S.b[i0:i1]
        P = S.P[i0:i1]
        z[t[b == 156]] = P[b == 156, 3 + si]
        z[t[b == 157]] = P[b == 157, si]
        D.append(
            pd.DataFrame(
                dict(node=a, time=pd.to_datetime((k + t0) * 900, unit="s"), label=h.lab.values[m] > 0, score=z[k])
            )
        )
    D = pd.concat(D)
    for B in (5, 50):
        x = la.replay_alerts(D, pd.Timestamp((k1 + t0) * 900, unit="s"), B, boot=100)
        v = S.val(157, S.P[:, 3 + si]) & u
        w = (S.b == 157) & u & np.isfinite(S.P[:, si])
        th = S.pick(S.P[:, 3 + si], v, B)[0]
        ix, d, e = S.run(w & (S.P[:, si] > th))
        rng = np.random.default_rng(0)
        i = np.flatnonzero(w)
        print(
            s,
            B,
            "tool",
            {k: round(float(q), 3) for k, q in x.items()},
            "| paper alerts",
            len(ix),
            "in time",
            int((d == 1).sum()),
            "false",
            int(np.isin(d, (0, 3)).sum()),
            "open",
            int((d == 4).sum()),
            "node-days",
            round(w.sum() / 96, 1),
            "chance",
            round(np.mean([S.random(i, len(ix), rng)[0] for _ in range(100)]), 2),
            flush=True,
        )
