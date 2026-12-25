# On how many days do the events caught in time fall, and what is left without the largest day
import pandas as pd, json, os

t0 = json.load(open("work/occ.json"))["t0"]
o = {}
for w in ("main", "short", "long"):
    f = f"work/rep/v3/alerts_{w}.parquet"
    if not os.path.exists(f):
        continue
    D = pd.read_parquet(f)
    h = D[D.kind == "timely"].copy()
    h["day"] = pd.to_datetime((h.ev + t0) * 900, unit="s").dt.date.astype(str)
    for (s, B), d in D.groupby(["set", "bud"]):
        c = h[(h["set"] == s) & (h.bud == B)].day.value_counts()
        o[f"{w}_{s}_{B}"] = dict(
            timely=int(c.sum()),
            days=len(c),
            top=c.index[0] if len(c) else None,
            top_n=int(c.iloc[0]) if len(c) else 0,
            rest=int(c.iloc[1:].sum()),
        )
json.dump(o, open("work/rep/v3/replay_days.json", "w"), indent=1)
