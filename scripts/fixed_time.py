# Exploratory checks suggested by the fifth review: (1) events that start with the state UNKNOWN; (2) random choice of nodes at the actual alert times.
# (2): every batch of alerts keeps its time and size, but its nodes are drawn at random among those that could raise an alert then (silence and claimed events follow the actual alerts).
# The expected number of hits in a batch of m alerts is m*K/N, with N such nodes and K of them with an unclaimed event in the lead window. It describes the choice of nodes, not another policy.
import json, glob, sys, numpy as np, pandas as pd

WIN = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}
z = np.load("results/cache_main.npz")
nodes = z["nodes"]
t0 = int(z["t0"])
T = int(z["T"])
blk = z["block"]
SC = np.unpackbits(z["scorable"], axis=1)[:, :T].astype(bool)
M = pd.concat(
    [
        pd.read_parquet(p, columns=["node", "ts", "lab", "shared", "hw"])
        for p in sorted(glob.glob("results/months/??-??.parquet"))
    ]
)
M["ev"] = M.ts.astype("int64") // 900 - t0
M = M.set_index(["node", "ev"])
EV = np.zeros(SC.shape, bool)
E = z["events"]
EV[np.searchsorted(nodes, E[:, 0]), E[:, 1]] = True


def fixed(d, lo, hi):
    last = np.full(len(nodes), -99)
    cl = np.zeros_like(EV)
    exp = 0
    hit = 0
    sure = 0
    nb = 0
    b = -1
    for t, g in d.groupby("t"):
        if blk[t] != b:
            b = blk[t]
            last[:] = -99
            cl[:] = False  # each test block is replayed on its own
        i = np.searchsorted(nodes, g.node.values)
        free = SC[:, t] & (t - last >= 4)
        assert free[i].all() and len(set(i)) == len(i)
        w = slice(t + 1 + lo, t + 2 + hi)
        m = EV[:, w] & ~cl[:, w]
        pos = m.any(1) & free
        h = int(pos[i].sum())
        assert h == (g.kind == "timely").sum()
        exp += len(i) * pos.sum() / free.sum()
        hit += h
        nb += h > 0
        sure += h > 0 and bool(pos.sum() == free.sum())
        last[i] = t
        cl[i, w] |= m[i]
    return dict(timely=hit, expected=float(exp), batches_with_hits=nb, batches_where_all_nodes_qualify=int(sure))


def events(lo, hi):
    a, k = np.nonzero(EV)
    ok = np.isin(blk[k - lo - 1], range(153, 159)) & np.logical_or.reduce([SC[a, k - 1 - j] for j in range(lo, hi + 1)])
    return pd.DataFrame(dict(node=nodes[a[ok]], ev=k[ok])).join(M, on=["node", "ev"])


if __name__ == "__main__":
    R = {}
    for w, (lo, hi) in WIN.items():
        e = events(lo, hi)
        assert e.lab.notna().all()
        u = e[e.lab == 3]
        day = pd.to_datetime((e.ev + t0) * 900, unit="s").dt.date.astype(str)
        D = pd.read_parquet(f"results/alerts_{w}.parquet")
        U = set(zip(u.node, u.ev))
        R[w] = dict(
            events=len(e),
            shared=int(e.shared.sum()),
            onset_slots=int(e.ev.nunique()),
            days=int(day.nunique()),
            shared_days=int(day[e.shared.values.astype(bool)].nunique()),
            top_days=day.value_counts().head(5).to_dict(),
            top5_share=float(day.value_counts().head(5).sum() / len(e)),
            unknown=len(u),
            unknown_starts={
                str(pd.Timestamp((k + t0) * 900, unit="s")): int(c) for k, c in u.ev.value_counts().items()
            },
            isolated=int((~e.shared.astype(bool)).sum()),
        )
        for (s, B), d in D.groupby(["set", "bud"]):
            h = d[d.kind == "timely"]
            x = fixed(d, lo, hi)
            x["known_state"] = sum((a, int(b)) not in U for a, b in zip(h.node, h.ev))
            j = h.assign(ev=h.ev.astype(int)).merge(e, on=["node", "ev"])
            n = pd.to_datetime((j.ev + t0) * 900, unit="s").dt.date.astype(str) != "2022-07-04"
            x.update(
                isolated=int((~j.shared.astype(bool)).sum()),
                without_4jul=int(n.sum()),
                hw_without_4jul=int((j.hw[n.values] > 0).sum()),
            )
            R[w][f"{s}_{int(B)}"] = x
        R[w]["events_without_4jul"] = int((day != "2022-07-04").sum())
    print(json.dumps(R, indent=1))
    json.dump(R, open("results/fixed_time.json", "w"), indent=1)
