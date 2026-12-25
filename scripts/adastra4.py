# C3: node power at a fixed lead time before the end; failed one-node jobs against other one-node jobs of the same partition with run time within 25%.
import pandas as pd, numpy as np, json

P = pd.read_pickle("work/ad/p.pkl")
rng = np.random.default_rng(0)
R = {}


def at(v, rt, m):
    v = np.asarray(v, float)
    n = len(v)
    dt = rt / n
    k = n - 1 - int(round(m * 60 / dt))
    return v[k - 2 : k + 1].mean() if k >= 2 else np.nan


def rel(v, rt, m):
    v = np.asarray(v, float)
    return at(v, rt, m) / np.median(v)


C = P[P.job_state != "NODE_FAIL"]
for nm, mask in (("isolated", P.iso), ("big event", P.big)):
    F = P[mask & (P.num_nodes_alloc == 1)]
    R[nm] = {"n": len(F)}
    for m in (0, 1, 5, 15, 60):
        for fn, g in (("power", at), ("relative", rel)):
            au = []
            for r in F.itertuples():
                x = g(r.node_power_consumption, r.run_time, m)
                c = C[(C.partition == r.partition) & (C.run_time.between(0.75 * r.run_time, 1.25 * r.run_time))]
                c = c.sample(min(100, len(c)), random_state=0)
                if len(c) < 20 or np.isnan(x):
                    continue
                y = np.array([g(a, b, m) for a, b in zip(c.node_power_consumption, c.run_time)])
                y = y[~np.isnan(y)]
                au.append(((y > x).mean() + 0.5 * (y == x).mean()))
            au = np.array(au)
            b = [rng.choice(au, len(au)).mean() for _ in range(2000)]
            R[nm][f"{fn} -{m} min"] = [len(au), round(au.mean(), 3), *np.percentile(b, [2.5, 97.5]).round(2)]
print(json.dumps(R, indent=0))
json.dump(R, open("work/ad/c3.json", "w"))
