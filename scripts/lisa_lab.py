# Lisa labels on a 15-minute grid: bad (unavailable, no job), busy, life, onset events. Same rules as lisa3.py.
import pandas as pd, numpy as np, glob, re, json

J = pd.concat(
    [pd.read_parquet(f) for f in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")], ignore_index=True
)
N = sorted(pd.read_parquet("work/lisa/hw.parquet").node)
ix = {n: i for i, n in enumerate(N)}


def expand(s):
    o = []
    for q in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", s):
        m = re.match(r"(.*)\[(.*)\]$", q.strip())
        if not m:
            o.append(q.strip())
            continue
        for r in m[2].split(","):
            a, _, b = r.partition("-")
            o += [m[1] + str(k).zfill(len(a)) for k in range(int(a), int(b or a) + 1)]
    return o


J = J[J.node.notna() & (J.end_date > "2022-06-30 18")].copy()
J["node"] = J.node.map(expand)
J = J.explode("node")
J = J[J.node.isin(ix)]
sec = lambda s: pd.to_datetime(s).astype("datetime64[s]").astype("int64").values
J["a"], J["e"], J["i"] = sec(J.start_date), sec(J.end_date), J.node.map(ix).values
t0 = int(pd.Timestamp("2022-06-30 18:00").timestamp()) // 900
T = int(pd.Timestamp("2022-11-01").timestamp()) // 900 - t0
c = np.zeros((len(N), T + 1), "i4")
np.add.at(c, (J.i.values, np.clip(J.a.values // 900 - t0, 0, T)), 1)
np.add.at(c, (J.i.values, np.clip(J.e.values // 900 - t0 + 1, 0, T)), -1)
busy = np.cumsum(c, 1)[:, :T] > 0
f = J[(J.state == "NODE_FAIL") & (J.numnodes == 1)].groupby(["i", "e"]).size().reset_index().sort_values(["i", "e"])
f = f[~((f.i == f.i.shift()) & (f.e - f.e.shift() <= 3600))]
f = f[(f.e // 900 - t0 >= 0) & (f.e // 900 - t0 < T)]
g = J[(J.state != "NODE_FAIL") & (J.e - J.a >= 60)]
st = {n: np.sort(h.a.values) for n, h in g.groupby("i")}
bad = np.zeros((len(N), T), bool)
unk = np.zeros((len(N), T), bool)  # no job for more than seven days after a failure, or none seen: state unknown
ev = []
for n, e in zip(f.i.values, f.e.values):
    a = st.get(n, np.array([]))
    k = np.searchsorted(a, e, "right")
    x = a[k] if k < len(a) else 1 << 60
    if x - e <= 7 * 86400:
        bad[n, e // 900 - t0 + 1 : max(e // 900 - t0 + 2, x // 900 - t0)] = 1
    else:
        unk[n, e // 900 - t0 + 1 : min(T, x // 900 - t0)] = 1
    sh = len(set(f.i.values[abs(f.e.values - e) <= 900])) >= 0.1 * 338
    ev.append((n, e // 900 - t0, x - e, sh))
ev = np.array(ev, float)
unk &= ~bad
np.savez("work/lisa_lab.npz", busy=busy, bad=bad, unk=unk, ev=ev, t0=t0, N=np.array(N))
if __name__ == "__main__":
    d = pd.to_datetime((ev[:, 1] + t0) * 900, unit="s")
    print(len(ev), pd.Series(d.date).value_counts().sort_index().to_string())
    u = ev[ev[:, 3] == 0]
    print(
        "unshared",
        len(u),
        pd.Series(pd.to_datetime((u[:, 1] + t0) * 900, unit="s").strftime("%Y-%m")).value_counts().to_dict(),
    )
    long = ev[ev[:, 2] > 7 * 86400]
    print("waits over seven days", len(long), "no later job", int((long[:, 2] > 1e12).sum()), "unknown jobless slots", int((unk & ~busy).sum()))
    json.dump(
        dict(failures=len(ev), waits_over_seven_days=len(long), no_later_job=int((long[:, 2] > 1e12).sum()), unknown_jobless_slots=int((unk & ~busy).sum())),
        open("results/lisa_labels.json", "w"),
    )
    B = bad & ~busy
    m = pd.to_datetime((np.arange(T) + t0) * 900, unit="s").strftime("%Y-%m")
    print({k: int(B[:, m == k].sum()) for k in sorted(set(m))}, busy.mean())
