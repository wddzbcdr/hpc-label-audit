# second site: how do power / telemetry gaps look around 16 GPU incidents (incident day vs earlier days)? only the date is known.
import pandas as pd, sys, re, json

K = [
    "ipmi_chassis_power_state",
    "ipmi_dcmi_power_consumption_watts",
    "ipmi_up",
    "DCGM_FI_DEV_POWER_USAGE",
    "DCGM_FI_DEV_GPU_UTIL",
]
f = sys.argv[1]
day = re.search(r"\d{4}-\d\d-\d\d", f)[0]
P = [
    c[c.metric.isin(K)]
    for c in pd.read_csv(f, usecols=["timeUtc", "metric", "value", "device"], chunksize=200000, low_memory=False)
]
al = pd.concat(P)
al["t"] = pd.to_datetime(al.timeUtc)
D = al.t.dt.strftime("%Y-%m-%d")
al["ph"] = (D >= day).map({True: "on/after", False: "before"})
g = pd.date_range(al.t.min().floor("D"), al.t.max(), freq="10min")
st = []
for ph, ix in (("before", g[g < day]), ("on/after", g[g >= day])):
    a = al[al.ph == ph]
    u = lambda m: a[a.metric == m].groupby("t").value
    pw = u(K[1]).mean()
    gp = u(K[3])
    n = max(len(ix), 1)
    w = pw.median()
    st.append(
        dict(
            ph=ph,
            slots=len(ix),
            power_med=None if pw.empty else round(w),
            power_slots=len(pw),
            off=round(float((u(K[0]).min() == 0).mean()), 3),
            gpu_slots=gp.ngroups,
            gpus_med=float(gp.count().median()) if gp.ngroups else 0,
            gpus_min=int(gp.count().min()) if gp.ngroups else 0,
            util_med=round(float(u(K[4]).mean().median()), 1) if gp.ngroups else None,
        )
    )
for s in st:
    print(f.split("/")[-1][:32], json.dumps(s))
