# labelaudit.replay_alerts against the paper's own replay: test block May to Aug 2022, limit from Jan to Apr 2022, sets A and C, 12 racks
import sys

sys.path.insert(0, "labelaudit")
sys.argv = ["x", "main"]
src = open("scripts/replay4.py").read().split("R = {}\nRAW = []")[0]
exec(src)
import labelaudit as la

RK = [str(r) for r in range(0, 48, 4)]
L = {}
for r in RK:
    d = pd.read_parquet(f"work/red/rack_{r}.parquet", columns=["node", "ts", "lab"])
    d = d[d.lab.notna() & (d.node.astype(str) != "388")]
    for a, h in d.groupby("node", observed=True):
        L[int(a)] = h
u = np.isin(n, list(L))
k0, k1, k2 = [np.flatnonzero(BLK == q)[i] for q, i in ((156, 0), (157, 0), (157, -1))]
for s, si in (("A", 0), ("C", 2)):
    D = []
    for a, h in L.items():
        k = h.ts.values // 900 - t0
        m = (k >= k0 - 30) & (k <= k2 + 9)
        k = k[m]
        z = np.full(T, np.nan)
        i = np.flatnonzero(u & (n == a) & (b == 156))
        z[t[i]] = P[i, 3 + si]
        i = np.flatnonzero(u & (n == a) & (b == 157))
        z[t[i]] = P[i, si]
        D.append(
            pd.DataFrame(
                dict(node=a, time=pd.to_datetime((k + t0) * 900, unit="s"), label=h.lab.values[m] > 0, score=z[k])
            )
        )
    D = pd.concat(D)
    v = u & (b == 156) & np.isfinite(P[:, 3 + si])
    w = u & (b == 157) & np.isfinite(P[:, si])
    sv = P[:, 3 + si]
    for B in (5, 50):
        x = la.replay_alerts(D, pd.Timestamp((k1 + t0) * 900, unit="s"), B)
        o = np.sort(sv[v])[::-1]
        ND = v.sum() / 96
        a_, c = 0, int(B * ND / 1000 * 60) + 1
        while c - a_ > 1:
            mid = (a_ + c) // 2
            f = sum(q[2] in ("late", "unmatched") for q in top(sv, v, o[mid]))
            a_, c = (mid, c) if f <= B * ND / 1000 else (a_, mid)
        A_ = top(P[:, si], w, o[a_])
        kd = collections.Counter(q[2] for q in A_)
        print(
            s,
            B,
            "tool",
            x.round(3).to_dict(),
            "| paper alerts",
            len(A_),
            "in time",
            kd["timely"],
            "false",
            kd["late"] + kd["unmatched"],
            "node-days",
            round(w.sum() / 96, 1),
            flush=True,
        )
