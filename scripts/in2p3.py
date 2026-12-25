import pandas as pd, numpy as np, glob, json
from multiprocessing import Pool


def rd(f):
    d = pd.read_csv(
        f,
        sep="\t",
        compression={"method": "tar", "mode": "r:gz"},
        usecols=["state", "start", "end", "hostnames", "started"],
        na_values="NULL",
        dtype={"state": "category", "hostnames": "str"},
    )
    n = len(d)
    d = d[(d.started == 1) & d.hostnames.notna() & d.start.notna() & d.end.notna()]
    nf = d[d.state == "node_fail"].copy()
    multi = float(d.hostnames.str.contains(r"[,\[]").mean())
    o = d[~d.hostnames.str.contains(r"[,\[]")]
    c = o.hostnames.astype("category")
    w = (o.state != "node_fail").values
    s = pd.DataFrame(dict(h=c.astype(str).values[w], s=o.start.astype("i8").values[w] // 900)).drop_duplicates()
    e = pd.DataFrame(dict(h=c.astype(str).values, e=o.end.astype("i8").values // 900)).drop_duplicates()
    return n, multi, nf, s, e


if __name__ == "__main__":
    with Pool(3) as p:
        R = p.map(rd, sorted(glob.glob("work/in2p3/*.tgz")), chunksize=1)
    nf = pd.concat([r[2] for r in R])
    S = pd.concat([r[3] for r in R]).drop_duplicates()
    E = pd.concat([r[4] for r in R]).drop_duplicates()
    print("jobs", sum(r[0] for r in R), "multi-node share", np.mean([r[1] for r in R]), "node_fail jobs", len(nf))
    nf["m"] = nf.hostnames.str.contains(r"[,\[]")
    print("node_fail multi", nf.m.sum())
    x = nf[~nf.m].sort_values(["hostnames", "end"])
    g = x.groupby("hostnames").end.diff()
    ev = x[(g.isna()) | (g > 3600)][["hostnames", "end"]].rename(columns={"hostnames": "h"})
    ev["q"] = ev.end.astype("i8") // 900
    active = pd.concat([S.rename(columns={"s": "q"}), E.rename(columns={"e": "q"})])
    active["d"] = active.q // 96
    na = active.groupby("d").h.nunique()
    ev["d"] = ev.q // 96
    k = ev.groupby("q").h.nunique()
    ev["same"] = ev.q.map(k).values
    ev["act"] = ev.d.map(na).values
    ev["sh"] = ev.same >= 0.1 * ev.act
    days = ev.groupby("d").size().sort_values(ascending=False)
    b = {h: np.sort(v.s.values) for h, v in S.groupby("h")}

    def nx(h, q):
        a = b.get(h, np.array([]))
        i = np.searchsorted(a, q + 1)
        return (a[i] - q) / 4 if i < len(a) else np.inf

    ev["next"] = [nx(h, q) for h, q in zip(ev.h, ev.q)]
    out = dict(
        jobs=int(sum(r[0] for r in R)),
        nodes=int(active.h.nunique()),
        nf_jobs=len(nf),
        events=len(ev),
        ev_nodes=int(ev.h.nunique()),
        shared=float(ev.sh.mean()),
        same5=float((ev.same >= 5).mean()),
        alone=float((ev.same == 1).mean()),
        top3=float(days.head(3).sum() / len(ev)),
        days=len(days),
        back1=float((ev.next <= 1).mean()),
        back24=float((ev.next <= 24).mean()),
        back24_alone=float((ev.next[ev.same == 1] <= 24).mean()),
        med_next=float(ev.next.median()),
        n_alone=int((ev.same == 1).sum()),
    )
    print(json.dumps(out, indent=0))
    print([(str(pd.Timestamp(d * 86400, unit="s"))[:10], n) for d, n in days.head(8).items()])
    json.dump(out, open("work/in2p3.json", "w"))
    ev.to_parquet("work/in2p3_ev.parquet")
