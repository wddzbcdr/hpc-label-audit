# Collects the Adastra numbers used in the paper into adastra.json
import pandas as pd, numpy as np, json

d = pd.read_parquet("work/dl/adastra/meta.parquet")
E = pd.read_parquet("work/ad/ev.parquet")
c = json.load(open("work/ad/c3.json"))
f = d[d.job_state == "NODE_FAIL"]
mx = d.end_time.max()
obs = (mx - E.t).dt.total_seconds() / 3600
big = E.others15 >= 20
ap = E.t.dt.date == pd.Timestamp("2026-02-23").date()
sec = E.t.value_counts().iloc[0]
s = d.start_time.sort_values()
en = d.end_time.sort_values()
w0, w1 = pd.Timestamp("2026-02-09 07:00"), pd.Timestamp("2026-02-13 09:00")
run = d[(d.start_time < w1) & (d.end_time > w0)]
R = dict(
    jobs=len(d),
    nodes=int(len(set(np.concatenate(d.nodes.values)))),
    first=str(d.start_time.min()),
    last=str(mx),
    nf_jobs=len(f),
    nf_one=int((f.num_nodes_alloc == 1).sum()),
    events=len(E),
    big=int(big.sum()),
    same_second=int(sec),
    big_when=str(E.t[big].min()),
    iso=int((E.others15 < 3).sum()),
    iso_nodes=int(E.node[E.others15 < 3].nunique()),
    iso_top=int(E.node[E.others15 < 3].value_counts().iloc[0]),
    back24=float((E.gap[obs >= 24] <= 24).mean()),
    back24_iso=float((E.gap[(obs >= 24) & ~big] <= 24).mean()),
    n_back_iso=int(((obs >= 24) & ~big).sum()),
    gap_jobs_running=len(run),
    last_before=str(en[en <= pd.Timestamp("2026-02-09 08:00")].max()),
    first_after=str(s[s >= pd.Timestamp("2026-02-09 08:00")].min()),
    nf_in_gap=int(((f.end_time >= w0 - pd.Timedelta("12h")) & (f.end_time <= w1 + pd.Timedelta("12h"))).sum()),
    topuser=float(
        f[f.end_time.dt.date == pd.Timestamp("2026-02-23").date()].user_id.value_counts(normalize=True).iloc[0]
    ),
    pow=c,
)
print(json.dumps(R, indent=0)[:1500])
json.dump(R, open("work/adastra.json", "w"), indent=1)
