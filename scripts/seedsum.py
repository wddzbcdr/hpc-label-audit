# SR8: events in time by seed, with machine-wide events and days
import pandas as pd, json, numpy as np

t0 = json.load(open("work/occ.json"))["t0"]
S = set((np.load("work/shared.npy") // 900 - t0).tolist())
R = {}
for z, f in ((0, "main"), (1, "sd1_main"), (2, "sd2_main")):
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
                blocks=int(h.fold.nunique()),
                false=r[f"{s}_{B}"]["false_per_1000nd"][0],
                late=r[f"{s}_{B}"].get("late", 0),
                chance=c[f"{s}_{B}"]["chance"],
                chance95=[c[f"{s}_{B}"]["lo"], c[f"{s}_{B}"]["hi"]],
            )
    for B in (1, 5, 10, 50):
        R[f"{z}_diff_C_A_{B}"] = r[f"diff_C_A_{B}"]
json.dump(R, open("work/rep/v3/seeds.json", "w"), indent=1)
for k, v in R.items():
    if "_5" in k[-3:]:
        print(k, v)
