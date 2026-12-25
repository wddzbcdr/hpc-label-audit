import json, glob, numpy as np

D = [r for f in glob.glob("work/attr/*.json") for r in json.load(open(f)) if r["pos"] >= 5]
g = np.random.default_rng(0)
i = g.integers(0, len(D), (2000, len(D)))
R = dict(nodes=len(D), racks=len(glob.glob("work/attr/*.json")), groups=D[0]["groups"])


def f(v):
    v = np.array(v, float)
    b = np.nanmedian(v[i], 1)
    return [round(float(np.nanmedian(v)), 3), *np.round(np.quantile(b, [0.025, 0.975]), 3).tolist()]


R["full"] = f([r["full"] for r in D])
for h in ("power", "temperature", "fan", "voltage", "other"):
    if "perm_" + h in D[0]:
        R["loss_" + h] = f([r["full"] - r.get("perm_" + h, np.nan) for r in D])
        R["only_" + h] = f([r.get("only_" + h, np.nan) for r in D])
json.dump(R, open("work/attr.json", "w"), indent=1)
print(json.dumps(R))
