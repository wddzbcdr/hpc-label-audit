import pandas as pd, glob, json

N = pd.read_csv(
    "work/lisa22/j.csv", usecols=["JobID", "Submit", "Start", "End", "NNode", "NodeList", "State"], low_memory=False
)
for c in ("Submit", "Start", "End"):
    N[c] = pd.to_datetime(N[c], errors="coerce")
J = pd.concat([pd.read_parquet(x) for x in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")])
for c in ("submit_date", "start_date", "end_date"):
    J[c] = pd.to_datetime(J[c], utc=True).dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None)
c = J[J.state != "NODE_FAIL"].sample(20000, random_state=0)
for off in (0, 1, 2):
    y = c.assign(s=c.start_date + pd.Timedelta(hours=off - 0)).merge(
        N, left_on=["s", "node"], right_on=["Start", "NodeList"]
    )
    print("offset", off, "control matched on start+node", round(len(y) / len(c), 3))
raw = pd.concat([pd.read_parquet(x) for x in glob.glob("work/lisa/s/slurm_table_cleaned.parquet/part-*")])
for nm, g in (("NODE_FAIL", J[J.state == "NODE_FAIL"]), ("control", c)):
    one = g[g.numnodes == 1].copy()
    one["key"] = range(len(one))
    m = one.merge(
        N, left_on=["start_date", "end_date", "node"], right_on=["Start", "End", "NodeList"], how="left"
    ).drop_duplicates("key")
    s = one.merge(
        N[["Submit", "JobID", "Start", "End", "State", "NodeList"]],
        left_on="submit_date",
        right_on="Submit",
        how="left",
    )
    print(
        nm,
        len(one),
        "same start,end,node:",
        round(m.State.notna().mean(), 3),
        m.State.astype(str).str.split().str[0].value_counts().head(5).to_dict(),
        "| same submit second:",
        round(one.key.isin(s[s.State.notna()].key).mean(), 3),
    )
    ms = (
        one[~one.key.isin(m[m.State.notna()].key)]
        .merge(N, left_on=["start_date", "node"], right_on=["Start", "NodeList"], how="left")
        .drop_duplicates("key")
    )
    print("   rest, same start+node", ms.State.notna().sum(), ms.State.value_counts().head(4).to_dict())
    if nm == "NODE_FAIL":
        u = one[~one.key.isin(m[m.State.notna()].key)].merge(
            N[["Submit", "Start", "End", "State", "NodeList"]], left_on="submit_date", right_on="Submit"
        )
        u = u[u.Start >= u.end_date - pd.Timedelta("1min")].sort_values("Start").drop_duplicates("key")
        print("   later run of a job with the same submit time", len(u), u.State.value_counts().to_dict())
        print(m[["start_date", "end_date", "node", "End", "State"]].head(5))
