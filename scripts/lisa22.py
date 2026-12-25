import pandas as pd, numpy as np, json

d = pd.read_csv("work/lisa22/j.csv", usecols=["JobID", "Start", "End", "NNode", "NodeList", "State"], low_memory=False)
d["s"] = pd.to_datetime(d.Start, errors="coerce")
d["e"] = pd.to_datetime(d.End, errors="coerce")
d = d.dropna(subset=["s", "e"])
print(len(d), d.s.min(), d.e.max(), d.State.str.split().str[0].value_counts().head(9).to_dict())
o = d[d.NNode == 1].copy()
o["nf"] = o.State.str.startswith("NODE_FAIL")
o["sq"] = o.s.astype("datetime64[s]").astype("i8")
o["eq"] = o.e.astype("datetime64[s]").astype("i8")


def an(o, nm):
    x = o[o.nf].sort_values(["NodeList", "eq"])
    g = x.groupby("NodeList").eq.diff()
    ev = x[g.isna() | (g > 3600)][["NodeList", "eq"]].copy()
    ev["q"] = ev.eq // 900
    day = pd.concat(
        [o[["NodeList", "sq"]].rename(columns={"sq": "t"}), o[["NodeList", "eq"]].rename(columns={"eq": "t"})]
    )
    act = day.assign(d=day.t // 86400).groupby("d").NodeList.nunique()
    ev["same"] = ev.q.map(ev.groupby("q").NodeList.nunique())
    ev["act"] = (ev.eq // 86400).map(act)
    b = {h: np.sort(v.sq.values) for h, v in o[~o.nf].groupby("NodeList")}

    def nx(h, t):
        a = b.get(h, np.array([]))
        i = np.searchsorted(a, t, "right")
        return (a[i] - t) / 3600 if i < len(a) else np.inf

    ev["nx"] = [nx(h, t) for h, t in zip(ev.NodeList, ev.eq)]
    dd = (ev.eq // 86400).value_counts()
    r = dict(
        nodes=int(o.NodeList.nunique()),
        events=len(ev),
        ev_nodes=int(ev.NodeList.nunique()),
        shared=float((ev.same >= 0.1 * ev.act).mean()),
        same5=float((ev.same >= 5).mean()),
        alone=float((ev.same == 1).mean()),
        days=len(dd),
        top3=float(dd.head(3).sum() / max(len(ev), 1)),
        back1=float((ev.nx <= 1).mean()),
        back24=float((ev.nx <= 24).mean()),
    )
    print(nm, r, [(str(pd.Timestamp(k * 86400, unit="s"))[:10], int(v)) for k, v in dd.head(5).items()])
    return r


R = {
    "jan_jun": an(o[o.e < "2022-07-01"], "Jan-Jun"),
    "jul_dec": an(o[o.e >= "2022-07-01"], "Jul-"),
    "all": an(o, "2022"),
}
json.dump(R, open("work/lisa22.json", "w"), indent=1)
