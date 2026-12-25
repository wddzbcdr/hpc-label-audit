# SR19: how often does the operator-drain flag follow within an hour when a check of the raw Nagios record starts to fire?
# usage: check_drain.py MONTH [...]
import sys, os, json
import numpy as np, pyarrow.parquet as pq

LN = set(map(int, json.load(open("work/tarindex.json")))) - {388}
OUT = "work/rep/drain/"
os.makedirs(OUT, exist_ok=True)
SHARED = np.load("work/shared.npy")
STATE = "batchs::client::state"
H = 3600
COLS = ["timestamp", "value", "description", "node", "nagiosdrained"]


def load(path, rule):
    d = pq.read_table(path, columns=COLS, filters=[rule]).to_pandas()
    d["node"] = d.node.astype(str)
    d = d[d.node.str.isdigit()].copy()
    d["node"] = d.node.astype(int)
    d = d[d.node.isin(LN)].copy()
    d["ts"] = d.timestamp.astype("datetime64[s, UTC]").astype("int64") // 900 * 900
    d["dr"] = d.nagiosdrained.astype(str) == "1"
    return d


def firsts(key, gap):
    """Positions in the sorted key array that open a run: no other entry of the node in the last `gap` seconds."""
    return np.flatnonzero(np.diff(key, prepend=-(10**12)) > gap)


for m in sys.argv[1:]:
    f = f"data/nagios/{m}.parquet"
    c = load(f, ("description", "=", STATE)).sort_values("value").drop_duplicates(["node", "ts"], keep="last")
    c = c.sort_values(["node", "ts"])
    k = c.node.values.astype("i8") * 10**11 + c.ts.values
    bad = c.value.values > 0
    dr = c.dr.values
    kd = k[dr]
    start = c.ts.min()

    def drained_between(key, a, b):  # any drained reading with key + a < time <= key + b
        return np.searchsorted(kd, key + b, "right") > np.searchsorted(kd, key + a, "right")

    def normal_at(key):  # last reading of the scheduler check within the hour up to key: normal, not drained
        i = np.searchsorted(k, key, "right") - 1
        ok = (i >= 0) & (key - k[np.maximum(i, 0)] <= H)
        return ok & ~bad[i] & ~dr[i]

    o = load(f, ("value", ">", 0))
    o = o[o.description.astype(str) != STATE]
    R = {"month": m, "checks": {}}
    on = {}
    for name, g in o.groupby(o.description.astype(str)):
        kg = np.unique(g.node.values.astype("i8") * 10**11 + g.ts.values)
        x = kg[firsts(kg, 6 * H)]
        x = x[(x % 10**11 > start + 6 * H) & normal_at(x) & ~drained_between(x, -6 * H, 0)]
        ctl = x - 24 * H
        ctl = ctl[normal_at(ctl)]
        t_, n_ = np.unique(x % 10**11, return_counts=True)
        mass = np.isin(x % 10**11, t_[n_ >= 0.1 * c.node.nunique()])
        val = dict(zip(g.node.values.astype("i8") * 10**11 + g.ts.values, g.value.values))
        lv = np.array([val[q] for q in x.tolist()], int)
        on[name] = x
        t = kd[np.minimum(np.searchsorted(kd, x, "right"), len(kd) - 1)] - x if len(kd) else np.zeros(0)
        t = t[(t > 0) & (t <= H)]
        R["checks"][name] = dict(
            onsets=len(x),
            drained=int(drained_between(x, 0, H).sum()),
            control=len(ctl),
            control_drained=int(drained_between(ctl, 0, H).sum()),
            minutes=[int(v) // 60 for v in t],
            levels={
                str(v): [int((~mass & (lv == v)).sum()), int((drained_between(x, 0, H) & ~mass & (lv == v)).sum())]
                for v in (1, 2, 3)
            },
            mass=[int(mass.sum()), int((drained_between(x, 0, H) & mass).sum())],
        )
    # isolated onsets of the label and the checks that began to fire in the two hours before, on a node that was still normal
    kb = k[bad]
    e = kb[firsts(kb, 6 * H)]
    e = e[(e % 10**11 > start + 6 * H) & ~np.isin(e % 10**11, SHARED)]
    R["isolated"] = len(e)
    R["isolated_drained_first"] = int(np.isin(e, kd).sum())
    R["isolated_after"] = {}
    anyc = np.zeros(len(e), bool)
    for name, x in on.items():
        w = np.searchsorted(x, e, "left") > np.searchsorted(x, e - 2 * H, "left")
        R["isolated_after"][name] = int(w.sum())
        anyc |= w
    R["isolated_after_any"] = int(anyc.sum())
    json.dump(R, open(OUT + m + ".json", "w"), indent=1)
    q = R["checks"].get("nvidia::memory::retirement", {})
    print(
        m,
        "isolated",
        len(e),
        "after any",
        int(anyc.sum()),
        "retirement",
        q.get("onsets"),
        q.get("drained"),
        "control",
        q.get("control"),
        q.get("control_drained"),
        flush=True,
    )
