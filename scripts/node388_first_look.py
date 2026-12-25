import pandas as pd, numpy as np, warnings

warnings.filterwarnings("ignore")
d = pd.read_parquet("work/m100/388.parquet").sort_values("timestamp").reset_index(drop=True)
print(
    d.timestamp.min(),
    d.timestamp.max(),
    "dt",
    d.timestamp.diff().value_counts().head(4).to_dict(),
    "dups",
    d.timestamp.duplicated().sum(),
)
y = d.value
f = [c for c in d.columns if c not in ("timestamp", "value")]
allmiss = d[f].isna().all(axis=1)
anym = d[f].isna().any(axis=1)
print("sensor all-missing", allmiss.mean(), "any", anym.mean())
print("label x missing\n", pd.crosstab(y.astype("float").fillna(-1), allmiss))
full = pd.date_range(d.timestamp.min(), d.timestamp.max(), freq="15min")
print("grid", len(full), "rows", len(d))
lab = y.astype("float")
bad = lab > 0
# events: consecutive runs of bad (merge gaps where label missing)
g = lab.ffill() > 0
run = (g != g.shift()).cumsum()
ev = d[g].groupby(run[g]).agg(start=("timestamp", "min"), end=("timestamp", "max"), n=("value", "size"))
ev["h"] = (ev.end - ev.start).dt.total_seconds() / 3600 + 0.25
print("events", len(ev))
print(ev.to_string())
for s in ["total_power_avg", "p0_power_avg", "ambient_avg", "gpu0_core_temp_avg", "p0_core0_temp_avg", "fan0_0_avg"]:
    if s in d:
        print(
            s,
            "normal",
            d.loc[lab == 0, s].describe()[["mean", "25%", "50%", "75%"]].round(1).tolist(),
            "bad",
            d.loc[lab > 0, s].describe()[["count", "mean", "25%", "50%", "75%"]].round(1).tolist(),
        )
