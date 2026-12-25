# judge 1 against the drain flag and hardware alarm (any time in the event), isolated and machine-wide apart
import json, re, pandas as pd
from scipy.stats import fisher_exact

D = "results/"
k = pd.DataFrame(json.load(open(D + "eye_key.json"))).T
k.index = k.index.astype(int)
a = re.findall(r"(\d+)([ABCD])(\d)", json.load(open(D + "eye_judge1.json"))["answers"])
j = pd.DataFrame(a, columns=["i", "ans", "conf"]).astype({"i": int, "conf": int}).set_index("i")
d = k.join(j)
d["t"] = pd.to_datetime(d.s.astype("int64"), unit="s")
for c in ("sh", "dr", "dr0", "hw"):
    d[c] = d[c].astype(bool)
print(d[["node", "t", "h", "sh", "dr0", "dr", "hw", "ans", "conf"]].to_string())
r = {}
for n, x in (("all", d), ("isolated", d[~d.sh]), ("machine_wide", d[d.sh])):
    g = x.groupby("ans").agg(n=("dr", "size"), drained=("dr", "sum"), drained_at_onset=("dr0", "sum"), hw=("hw", "sum"))
    r[n] = g.astype(int).to_dict("index")
    print(n)
    print(g)
x = d[~d.sh]
A = x.ans == "A"
t = [[int((A & x.dr).sum()), int((A & ~x.dr).sum())], [int((~A & x.dr).sum()), int((~A & ~x.dr).sum())]]
r["fisher_A_vs_drain_isolated"] = [t, float(fisher_exact(t)[1])]
print(t, fisher_exact(t)[1])
json.dump(r, open(D + "eye_compare.json", "w"), indent=1)
