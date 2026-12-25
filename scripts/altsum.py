# SR11: events in time by model setting, with machine-wide events and days
import pandas as pd, json, numpy as np, os

t0 = json.load(open("work/occ.json"))["t0"]
S = set((np.load("work/shared.npy") // 900 - t0).tolist())
R = {}
for z, f in (("main", "main"), ("S", "altS_main"), ("R", "altR_main"), ("L", "altL_main")):
    if not os.path.exists(f"work/rep/v3/replay_{f}.json"):
        continue
    D = pd.read_parquet(f"work/rep/v3/alerts_{f}.parquet")
    r = json.load(open(f"work/rep/v3/replay_{f}.json"))
    c = json.load(open(f"work/rep/v3/replay_chance_{f}.json"))
    for s in "ABC":
        for B in (1, 5, 10, 50):
            h = D[(D["set"] == s) & (D.bud == B) & (D.kind == "timely")]
            R[f"{z}_{s}_{B}"] = dict(
                timely=len(h),
                isolated=sum(int(e) not in S for e in h.ev),
                days=len({(int(e) + t0) // 96 for e in h.ev}),
                false=r[f"{s}_{B}"]["false_per_1000nd"][0],
                late=r[f"{s}_{B}"].get("late", 0),
                chance=round(c[f"{s}_{B}"]["chance"], 2),
                chance95=[c[f"{s}_{B}"]["lo"], c[f"{s}_{B}"]["hi"]],
            )
    for B in (1, 5, 10, 50):
        R[f"{z}_diff_C_A_{B}"] = r[f"diff_C_A_{B}"]
json.dump(R, open("work/rep/v3/alt.json", "w"), indent=1)
for k, v in R.items():
    print(k, list(v.values()) if isinstance(v, dict) else v)
