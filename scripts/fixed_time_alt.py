# The check of fixed_time.py for other sensor models of the replay, and for the short window without 4 July 2022
import sys, pickle

sys.path.insert(0, "scripts")
from fixed_time import *

O = {}
d = pd.read_parquet("results/alerts_short.parquet")
d = d[(d.set == "B") & (d.bud == 5)]
day = pd.to_datetime((d.t + t0) * 900, unit="s").dt.date.astype(str)
d = d[day != "2022-07-04"]
h = d[d.kind == "timely"]
O["short_B_5_without_4jul"] = dict(fixed(d, 1, 5), lead15=int((h.lead == 1).sum()), nodes=int(h.node.nunique()))
for K in ("R", "L", "F", "Q", "S"):
    r = pickle.load(open(f"work/rep/sel/{K}.pkl", "rb"))
    g = pd.concat(
        [
            pd.DataFrame(dict(node=q["node"], t=q["t"], kind=np.where(q["kind"] == 1, "timely", "x")))
            for q in r
            if q["set"] == "B" and q["bud"] == 50 and len(q["t"])
        ]
    )
    O[f"{K}_B_50"] = fixed(g, 2, 6)
print(json.dumps(O, indent=1))
json.dump(O, open("results/fixed_time_alt.json", "w"), indent=1)
