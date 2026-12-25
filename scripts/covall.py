# Share of labelled samples in the test weeks that get no score, by class (all nodes). Also stores the outcome of the sensor-selection check.
import numpy as np, json, glob, os, pandas as pd, sys
from concurrent.futures import ProcessPoolExecutor

J = json.load(open("work/occ.json"))
t0 = J["t0"]
gap = np.load("work/gapr5.npy")


def one(f):
    d = pd.read_parquet(f, columns=["node", "ts", "lab"])
    c = np.zeros(4, int)
    nn = 0
    ts = (
        d.ts.values.astype("int64")
        if d.ts.dtype != "datetime64[ns]"
        else d.ts.values.astype("datetime64[s]").astype("int64")
    )
    d = pd.DataFrame(dict(node=d.node.values, ts=ts, lab=d.lab.values))
    d = d[(d.lab >= 0) & (d.node != 388)]
    for n, g in d.groupby("node"):
        if not any(os.path.exists(f"work/{q}/{n}.npz") for q in ("roll", "rollall")):
            print("no score file", n)
            continue
        g = g.drop_duplicates("ts")
        t = g.ts.values
        b = t.astype("datetime64[s]").astype("datetime64[M]").astype(int) // 4
        k = (b >= 153) & ~gap[np.clip(t // 900 - t0, 0, len(gap) - 1)]
        p = [q for q in (f"work/roll/{n}.npz", f"work/rollall/{n}.npz") if os.path.exists(q)]
        o = set()
        if p:
            z = np.load(p[0])
            o = z["ts"][np.isfinite(z["rf"])]
        s = np.isin(t, o) if len(p) else np.zeros(len(t), bool)
        y = g.lab.values > 0
        nn += 1
        c += [(k & y).sum(), (k & y & s).sum(), (k & ~y).sum(), (k & ~y & s).sum()]
    return c, nn


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        r = list(ex.map(one, sorted(glob.glob("work/red/rack_*.parquet"))))
    c = sum(x[0] for x in r)
    n = sum(x[1] for x in r)
    L = np.array([x for f in glob.glob("work/strict/log/sel_*.json") for x in json.load(open(f))], float)
    R = dict(
        coverage=dict(
            nodes=n, pos=int(c[0]), neg=int(c[2]), pos_unscored=1 - c[1] / c[0], neg_unscored=1 - c[3] / c[2]
        ),
        selection=dict(
            nodes=len(set(L[:, 0])),
            node_blocks=len(L),
            differ=int((L[:, 3] > 0).sum()),
            nearest_to_half=float(L[:, 4].min()),
        ),
    )
    R = json.loads(json.dumps(R, default=float))
    json.dump(R, open("work/strict/strictsum.json", "w"), indent=1)
    print(R)
