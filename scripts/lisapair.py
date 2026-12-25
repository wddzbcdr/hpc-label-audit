# summary numbers for the paper: agreement of two public releases of Lisa's 2022 jobs, one-node jobs that end before November 2022
import pandas as pd, glob, json

N = pd.read_csv("work/lisa22/j.csv", usecols=["Start", "End", "NodeList", "State", "Submit"], low_memory=False)
for c in ("Start", "End", "Submit"):
    N[c] = pd.to_datetime(N[c], errors="coerce")
J = pd.concat([pd.read_parquet(x) for x in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")])
J = J[J.numnodes == 1].copy()
for c in ("submit_date", "start_date", "end_date"):
    J[c] = pd.to_datetime(J[c], utc=True).dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None)
J = J[J.end_date < "2022-11-01"]
J["k"] = range(len(J))
m = J.merge(
    N.rename(columns={"State": "S2"}).drop_duplicates(["Start", "End", "NodeList"]),
    left_on=["start_date", "end_date", "node"],
    right_on=["Start", "End", "NodeList"],
    how="left",
)
m["hit"] = m.S2.notna()
g = m.groupby("state").hit.agg(["size", "mean"])
print(g)
nf = m[(m.state == "NODE_FAIL") & ~m.hit]
u = nf[["k", "submit_date", "end_date", "node"]].merge(N, left_on="submit_date", right_on="Submit")
late = u[u.Start >= u.end_date - pd.Timedelta("1min")].k.nunique()
back = N[(N.State.astype(str).str.startswith("NODE")) & (N.End < "2022-11-01")]
R = dict(
    nf=int(g.loc["NODE_FAIL", "size"]),
    nf_hit=int(round(g.loc["NODE_FAIL", "size"] * g.loc["NODE_FAIL", "mean"])),
    other=int(g.drop("NODE_FAIL")["size"].sum()),
    other_hit=float(m[m.state != "NODE_FAIL"].hit.mean()),
    later=int(late),
    nf_second=len(back),
)
print(R)
json.dump(R, open("work/lisapair.json", "w"))
