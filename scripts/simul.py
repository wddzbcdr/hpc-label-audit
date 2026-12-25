import pandas as pd, numpy as np

S = pd.read_parquet("work/hispell.parquet")
S = S[S.len >= 4]
c = S.groupby("s").n.transform("count")
r = np.random.default_rng(0)
z = S.s + r.integers(-48, 49, len(S))
cz = z.groupby(z).transform("count")
print(
    "spells >=1h",
    len(S),
    "median h",
    S.len.median() / 4,
    "share starting with >=4 other nodes in the same 15 min",
    round((c >= 5).mean(), 3),
    "if starts are jittered by up to 12 h",
    round((cz >= 5).mean(), 3),
)
k = S.groupby("s").n.agg(["count"])
print(k["count"].describe().round(1).to_dict())
