# SR18: inputs from the raw metrics for given slots of one node. Everything uses readings up to the end of the slot.
import numpy as np, os, glob, calendar

MONTHS = ["22-01", "22-02", "22-03", "22-04", "22-05", "22-06", "22-07", "22-08"]
CNT = (
    "ecc_sbe_volatile_total",
    "ecc_dbe_volatile_total",
    "retired_pages_sbe",
    "retired_pages_dbe",
    "xid_errors",
    "power_violation",
    "thermal_violation",
    "boottime",
)
METRICS = [l.strip() for f in ("rawlist.txt", "rawlist2.txt") for l in open("work/" + f)]


def grid(
    rows,
):  # one array per statistic: metric x node row x slot over all months; rows: positions of the nodes in the sorted node list
    out = {}
    for x in METRICS:
        for k in ("mean", "last", "sd", "mx", "n"):
            P = []
            for m in MONTHS:
                f = f"work/rawm/{m}/{x}.npz"
                ns = calendar.monthrange(2000 + int(m[:2]), int(m[3:]))[1] * 96
                z = np.load(f) if os.path.exists(f) else None
                P.append(
                    z[k][rows].astype("f4")
                    if z is not None and k in z.files
                    else np.full((len(rows), ns), np.nan, "f4")
                )
            out[x, k] = np.concatenate(P, 1)
    return out


def week_mean(a):  # mean over the 672 slots before each slot, at least 96 readings
    f = np.isfinite(a)
    c = np.concatenate([[0], np.cumsum(np.where(f, a, 0), dtype="f8")])
    n = np.concatenate([[0], np.cumsum(f)])
    i = np.arange(len(a))
    lo = np.maximum(i - 672, 0)
    k = n[i] - n[lo]
    with np.errstate(all="ignore"):
        return np.where(k >= 96, (c[i] - c[lo]) / k, np.nan).astype("f4")


def lag(a, i, k):
    return a[i] - np.where(i >= k, a[np.maximum(i - k, 0)], np.nan)


def names():
    N = []
    for x in METRICS:
        N += [
            f"{x}:{k}"
            for k in (
                ("value", "d1h", "d24h", "n")
                if x.endswith(CNT)
                else ("mean", "last5", "sd", "max", "week", "d1h", "d6h", "slope")
            )
        ]
    return N


def feats(G, r, i):  # r: row of the node, i: slots counted from 1 January 2022
    O = []
    for x in METRICS:
        a = G[x, "mean"][r]
        if x.endswith(CNT):
            v = G[x, "mx"][r]
            O += [v[i], lag(v, i, 4), lag(v, i, 96), G[x, "n"][r][i]]
        else:
            l = G[x, "last"][r]
            O += [
                a[i],
                l[i],
                G[x, "sd"][r][i],
                G[x, "mx"][r][i],
                a[i] - week_mean(a)[i],
                lag(a, i, 4),
                lag(a, i, 24),
                l[i] - a[i],
            ]
    return np.stack(O, 1).astype("f4")
