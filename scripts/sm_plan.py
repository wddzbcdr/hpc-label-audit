import pandas as pd, numpy as np, glob, json, sys

sys.path.insert(0, "scripts")
from sm_ev import opn, T
from concurrent.futures import ThreadPoolExecutor

HW = set()
mon = sys.argv[1:]
P = []
for M in mon:
    F = [f for f in T if f["path"].startswith(M)]

    def one(f):
        d = f["path"].split("/")[-1][:-8]
        e = pd.read_parquet(f"work/summit/ev/{d}.parquet")
        if not len(e):
            return []
        m = opn(f).metadata
        j = [m.row_group(0).column(i).path_in_schema for i in range(m.num_columns)].index("timestamp")
        t = e.timestamp.values.astype("datetime64[ms]").astype("int64")
        o = []
        for r in range(m.num_row_groups):
            s = m.row_group(r).column(j).statistics
            a, b = [pd.Timestamp(x).value // 10**6 for x in (s.min, s.max)]
            if ((t >= a) & (t <= b)).any():
                o.append((d, r))
                if (((t >= a) & (t <= b)) & e.xid.isin([48, 63, 74]).values).any():
                    HW.add((d, r))
        return o

    with ThreadPoolExecutor(8) as x:
        A = [q for l in x.map(one, F) for q in l]
    g = np.random.default_rng(0).permutation(len(A))[:60]
    K = set(g) | {i for i, a in enumerate(A) if tuple(a[:2]) in HW}
    P += [A[i] for i in sorted(K)]
    print(M, len(A), flush=True)
print(len(P), len(HW))
json.dump(P, open("work/summit/plan.json", "w"))
