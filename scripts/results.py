import os

# final numbers -> numbers.tex, table.tex, results.json, figures
import pandas as pd, numpy as np, glob, json
from scipy.stats import binomtest

rng = np.random.default_rng(0)
OUT = "paper/"
r = pd.concat(
    [pd.read_json(p, dtype={"node": str}) for p in sorted(glob.glob("results/red/rack_*.json"))], ignore_index=True
)
r = r[r.node != "388"]
M = {}


def ci(x):
    x = np.asarray(pd.Series(x).dropna())
    b = np.median(rng.choice(x, (3000, len(x))), 1)
    return np.median(x), *np.quantile(b, [0.025, 0.975]), len(x)


M["Nnodes"] = str(int((r.nlab > 0).sum()))
M["Nracks"] = str(r.rack.nunique())
M["AnomPct"] = "%.1f" % (100 * r.npos.sum() / r.nlab.sum())
SL = "results/slots.parquet"  # node counts per 15-minute slot; rebuilt from work/red (reduce.py) if missing
if os.path.exists(SL):
    g = pd.read_parquet(SL)
else:
    g = 0
    for p in sorted(glob.glob("work/red/rack_*.parquet")):
        x = pd.read_parquet(p, columns=["ts", "lab", "node", "pw"])
        x = x[x.node.astype(str) != "388"]
        fl = x.groupby("node", observed=True).pw.transform(lambda v: v.quantile(0.05))
        x = pd.DataFrame(dict(ts=x.ts, ni=x.pw.notna(), si=x.pw < fl * 1.15, n=x.lab.notna(), nb=x.lab > 0))
        x = x.groupby("ts").sum().astype(float)
        g = x if isinstance(g, int) else g.add(x, fill_value=0)
    g.to_parquet(SL)
g["idle"] = g.si / g.ni.where(g.ni > 0)
g["bad"] = g.nb / g.n.where(g.n > 0)
g = g.reindex(np.arange(g.index.min(), g.index.max() + 1, 900))
ok = g.n >= 0.5 * g.n.max()
for k, th in (("SharedFive", 0.05), ("SharedPct", 0.1), ("SharedTwenty", 0.2), ("SharedFifty", 0.5)):
    M[k] = "%.0f" % (100 * g.nb[ok & (g.bad >= th)].sum() / g.nb.sum())
M["SharedTime"] = "%.1f" % (100 * (ok & (g.bad >= 0.1)).sum() / ok.sum())
M["IdleBase"] = "%.0f" % (100 * (g.idle[ok] >= 0.5).mean())


def starts(ix):
    return [t for i, t in enumerate(ix) if i == 0 or t - ix[i - 1] > 12 * 3600]


loc = lambda t: pd.Timestamp(t, unit="s", tz="UTC").tz_convert("Europe/Rome")
ev = starts(g.index[ok & (g.bad >= 0.5)])
pre = [g.idle.loc[t - 3600 : t - 900].mean() for t in ev]
hrs = [float((g.bad.loc[t : t + 72 * 3600] >= 0.5).sum() / 4) for t in ev]
M["Events"] = str(len(ev))
M["Drained"] = str(int(np.sum(np.array(pre) >= 0.5)))
tu = sum(loc(t).weekday() == 1 for t in ev)
M["Tue"] = str(tu)
_dd = {loc(t).date(): loc(t).weekday() for t in ev}
M["EvDays"] = str(len(_dd))
M["TueDays"] = str(sum(v == 1 for v in _dd.values()))
M["TueDaysP"] = "%.4f" % binomtest(int(M["TueDays"]), len(_dd), 1 / 7, alternative="greater").pvalue
p = binomtest(tu, len(ev), 1 / 7, alternative="greater").pvalue
M["TueP"] = "%.1e" % p if p < 1e-3 else "%.3f" % p
import re

m = re.match(r"(.+)e-0?(\d+)", M["TueP"])
M["TueP"] = "%s\\times10^{-%s}" % (m[1], m[2]) if m else M["TueP"]
pl = [t for t in starts(g.index[ok & (g.idle >= 0.8)]) if loc(t) >= pd.Timestamp("2020-09-25", tz="Europe/Rome")]
mb = [g.bad.loc[t : t + 12 * 3600].max() for t in pl]
M["Plateaus"] = str(len(pl))
M["PlatTue"] = str(sum(loc(t).weekday() == 1 for t in pl))
M["PlatBad"] = str(sum(x >= 0.5 for x in mb))
M["PlatOK"] = str(sum(x < 0.5 for x in mb))
T = []
q = r[r.power_auc.notna()]
for k, nm in (
    ("power", "Low node power"),
    ("pca", "PCA reconstruction"),
    ("zmean", "Mean $|z|$"),
    ("rf", "Random forest"),
):
    s = q[q[k + "_auc"].notna()]
    a = ci(s[k + "_auc"])
    T.append((nm, *a, 100 * s[k + "_hit"].sum() / s.ep_test.sum(), 100 * s[k + "_on"].sum() / s.ep_test.sum()))
ms = pd.read_csv("results/missing.csv", dtype={"node": str})
a = ci(ms.auc_fill)
T.insert(0, ("Low power or missing", *a, float("nan"), float("nan")))
M["MissBad"] = "%.0f" % (100 * ms.na_pos.sum() / ms.pos.sum())
M["MissGood"] = "%.1f" % (100 * ms.na_neg.sum() / (ms.n - ms.pos).sum())
M["MissShared"] = "%.0f" % (100 * ms.na_pos_sh.sum() / ms.pos_sh.sum())
M["MissIso"] = "%.0f" % (100 * (ms.na_pos - ms.na_pos_sh).sum() / (ms.pos - ms.pos_sh).sum())
M["FillAUC"] = "%.2f" % a[0]
M["MissAUC"] = "%.2f" % ms.auc_na.median()
T0 = T.pop(0)
M["PowerAUC"] = "%.2f" % T[0][1]
M["PcaAUC"] = "%.2f" % T[1][1]
M["PowerOnset"] = "%.0f" % T[0][6]
M["IdleBad"] = "%.0f" % (100 * r.idle_pos.median())
M["IdleGood"] = "%.0f" % (100 * r.idle_neg.median())
M["PowerAll"] = "%.2f" % r.pw_auc_all.median()
M["PowerIdle"] = "%.2f" % r.pw_auc_idle.median()
af = pd.DataFrame([json.loads(l) for l in open("results/antic_full.jsonl")]).drop_duplicates(["rack", "h"], keep="last")
S = {h: {k: ci(a[k]) for k in ("all", "last", "onset", "onset_unshared")} for h, a in af.groupby("h")}
M["FullAll"], M["FullOnset"], M["FullUnsh"] = ["%.2f" % S[1][k][0] for k in ("all", "onset", "onset_unshared")]
M["FullSixOn"], M["FullDayOn"] = "%.2f" % S[6]["onset"][0], "%.2f" % S[24]["onset"][0]
ru = pd.DataFrame([json.loads(l) for l in open("results/ruad.jsonl")]).drop_duplicates(["node", "tag"], keep="last")
R = {t: {k: ci(a[k]) for k in ("ruad", "power", "ruad_strat")} for t, a in ru[ru.ruad.notna()].groupby("tag")}
from sklearn.metrics import roc_auc_score as AU

qz = [np.load(p) for p in glob.glob("results/red/ruad_full_*.npz")]
c = R["full"]["ruad"]
M["RuadMed"] = "%.2f" % c[0]
M["RuadN"] = str(c[3])
M["RuadPool"] = "%.2f" % AU(np.concatenate([a["y"] for a in qz]), np.concatenate([a["s"] for a in qz]))
M["RuadHigh"] = str(int((ru[ru.tag == "full"].ruad > 0.5).sum()))
se = pd.read_csv("results/sensitivity.csv")
b = se[(se.event_share == 0.5) & (se.idle_mult == 1.15)].iloc[0]
rg = lambda c: str(se[c].min()) if se[c].nunique() == 1 else "%s to %s" % (se[c].min(), se[c].max())
M["DrainExp"] = "%.1f" % b.expected
M["EventsR"], M["DrainedR"], M["WinR"], M["FlagR"] = [rg(c) for c in ("events", "drained", "windows", "win_flag50")]
M["WinLowMax"] = "%.0f" % np.ceil(100 * max(x for x in mb if x < 0.5))
M["WinHighMin"] = "%.0f" % np.floor(100 * min(x for x in mb if x >= 0.5))
bl = json.load(open("results/block.json"))
M["BlkAUC"], M["BlkLo"], M["BlkHi"] = ["%.2f" % v for v in (bl["pooled_auc"], *bl["ci"])]
M["BlkWeeks"] = str(bl["weeks"])
M["TopWeek"] = "%.0f" % (100 * bl["top_week_share"])
gf = pd.DataFrame([json.loads(l) for l in open("results/graafe.jsonl")]).drop_duplicates(
    ["rack", "h", "var"], keep="last"
)
cnt = gf.groupby("rack").size()
gf = gf[gf.rack.isin(cnt.index[cnt == 6])]
M["GfN"] = str(gf.rack.nunique())
GF = []
for h, H in ((1, "One"), (6, "Six")):
    for v, V in (("orig", "O"), ("noval", "N"), ("aligned", "A")):
        q = gf[(gf.h == h) & (gf["var"] == v)]
        row = [q[k].median() for k in ("all", "last", "onset", "onset_unshared")]
        GF.append((h, v, *row))
        M["Gf" + H + V + "All"], M["Gf" + H + V + "Last"], M["Gf" + H + V + "On"], M["Gf" + H + V + "Un"] = [
            "%.2f" % z for z in row
        ]
MD = "results/months/"
ma = [json.load(open(f)) for f in sorted(glob.glob(MD + "*.json")) if "onset" not in f]
mo = [json.load(open(f)) for f in sorted(glob.glob("results/months846/*.onset.json"))]
sm = lambda k, l: sum(x[k] for x in l)
iso = sm("anom", ma) - sm("shared", ma)
M["MonN"] = str(len(ma))
M["MonS"] = "%.1f" % (sm("n", ma) / 1e6)
M["MonA"] = "%.2f" % (sm("anom", ma) / 1e6)
M["MonD"] = str(sm("lab_only", ma) + sm("chk_only", ma))
M["MonDrIso"] = "%.0f" % (100 * sm("dr_iso", ma) / iso)
M["MonDrSh"] = "%.0f" % (100 * sm("dr_shared", ma) / sm("shared", ma))
M["MonHw"] = "%.0f" % (100 * sm("hw_iso", ma) / iso)
dm = [100 * x["dr_iso"] / (x["anom"] - x["shared"]) for x in ma if x["anom"] > x["shared"]]
M["MonDrLo"], M["MonDrHi"] = "%.0f" % min(dm), "%.0f" % max(dm)
M["OnN"] = "{:,}".format(sm("isolated", mo)).replace(",", "{,}")
M["OnDr"] = "%.0f" % (100 * sm("drain_first", mo) / sm("isolated", mo))
M["PreOn"] = "%.0f" % (100 * sm("no_rvitals_on_1", mo) / sm("isolated", mo))
M["PreCtl"] = "%.1f" % (100 * sm("no_rvitals_ctl_1", mo) / sm("normal", mo))
M["PreAny"] = "%.0f" % (100 * sm("any_on_1", mo) / sm("isolated", mo))
M["PreAnyCtl"] = "%.1f" % (100 * sm("any_ctl_1", mo) / sm("normal", mo))
pm = [100 * x["no_rvitals_on_1"] / x["isolated"] for x in mo if x["isolated"] >= 20]
M["PreLo"], M["PreHi"] = "%.0f" % min(pm), "%.0f" % max(pm)
ic = json.load(open("results/iso.json"))
for h, H in (("1", "One"), ("6", "Six")):
    M["Iso" + H + "M"], M["Iso" + H + "C"] = "%.2f" % ic[h]["mixed"], "%.2f" % ic[h]["clean"]
ng = json.load(open("results/nagios_21-09.json"))
ck = ng["checks"]
M["NagLab"] = "{:,}".format(ng["labelled"]).replace(",", "{,}")
M["NagAnom"] = "{:,}".format(ng["anom"]).replace(",", "{,}")
M["NagUnk"] = "%.0f" % (100 * ng["states"].get("3.0", ng["states"].get("3", 0)) / ng["anom"])
M["NagDrIso"] = "%.0f" % (100 * ng["drained_of_isolated"])
M["NagDrSh"] = "%.0f" % (100 * ng["drained_of_shared"])
sx = json.load(open("results/states.json"))
M["StUnk"] = "%.0f" % (100 * sx["s3"] / sx["total"])
rv = ck["1|sys::rvitals"]
M["NagRv"] = "{:,}".format(rv["fired"]).replace(",", "{,}")
M["NagRvLab"] = "%.0f" % (100 * rv["p_label"])
M["NagRvCov"] = "%.0f" % (100 * rv["p_fired"])
M["NagJ"] = "%.0f" % (100 * ck["1|batchs::client::state"]["jaccard"])
on = pd.read_csv("results/onsets_21-09.csv")
oi = on[~on.shared]
M["NagOn"] = str(len(oi))
M["NagOnDr"] = "%.0f" % (100 * oi.dr_first.mean())
M["NagOnH"] = "%.1f" % oi.hours.median()
L = json.load(open("results/lisa.json"))
LC = L["all_5min"]
LQ = L["all_-60min"]
M["LiN"] = str(L["nodes"])
M["LiFn"] = str(L["fail_nodes"])
M["LiEv"] = "{:,}".format(L["events"]).replace(",", "{,}")
M["LiSh"] = "%.0f" % (100 * L["shared"] / L["events"])
M["LiTop"] = "%.0f" % (100 * L["top3_days"])
M["LiHour"] = "%.0f" % (100 * L["all_next_1h"])
M["LiDay"] = "%.0f" % (100 * L["all_next_24h"])
M["LiBoot"] = "%.0f" % (100 * L["all_reboot24h"][0])
for k, K in (("all_5min", "After"), ("all_-60min", "Before"), ("all_60min", "HourA")):
    M["Li" + K], M["Li" + K + "Lo"], M["Li" + K + "Hi"] = ["%.2f" % v for v in (L[k]["auc"], *L[k]["ci"])]
_w = json.load(open("results/weekall_r5.json"))
_v = json.load(open("results/weekboot_3.json"))
_h2 = json.load(open("results/hwsplit2.json"))
_F = lambda x: "%.2f" % (x + 0.0)
for _k, _d, _q in (
    ("WpAll", _w, "power_all"),
    ("WpIdle", _w, "power_idle"),
    ("WpIso", _w, "power_iso"),
    ("WpDiff", _w, "power_diff"),
    ("WmDiff", _w, "powermiss_diff"),
    ("WtRf", _v, "rf_diff"),
    ("WtPw", _v, "pw_diff"),
    ("HzNone", _h2, "zm_test_none"),
    ("HzCtl", _h2, "zm_test_ctrl"),
    ("HzOff", _h2, "zm_test_off"),
    ("HzSpec", _h2, "zm_test_specific"),
    ("HpNone", _h2, "pca_test_none"),
    ("HpCtl", _h2, "pca_test_ctrl"),
    ("HpOff", _h2, "pca_test_off"),
    ("HpSpec", _h2, "pca_test_specific"),
    ("HmNone", _h2, "missing_full_none"),
    ("HmCtl", _h2, "missing_full_ctrl"),
    ("HmOff", _h2, "missing_full_off"),
    ("HmSpec", _h2, "missing_full_specific"),
):
    M[_k] = _F(_d[_q][0])
    M[_k + "CI"] = "[%s, %s]" % (_F(_d[_q][1]).replace("-", "$-$"), _F(_d[_q][2]))
    if _k[0] == "H":
        M[_k + "N"] = str(int(_d[_q][3]))
_h3 = json.load(open("results/hwroll_r5.json"))
for _k, _q in (("HfNone", "none"), ("HfCtl", "ctrl"), ("HfOff", "off"), ("HfSpec", "specific")):
    _d = _h3["rfroll_" + _q]
    M[_k] = "%.2f" % _d[0]
    M[_k + "N"] = str(int(_d[3]))
    M[_k + "CI"] = "[%.2f, %.2f]" % tuple(_d[1:3])
M["WkN"] = str(_w["weeks"])
_m = pd.DataFrame([json.loads(l) for l in open("results/matched.jsonl")])
_r = np.random.default_rng(0)
for _k, _q in (("MaIdle", "matched_idle"), ("MaIso", "matched_iso"), ("MrIdle", "rack_idle"), ("MrIso", "rack_iso")):
    _x = _m[_q].dropna().values
    _b = np.median(_r.choice(_x, (2000, len(_x))), 1)
    M[_k] = _F(np.median(_x))
    M[_k + "CI"] = "[%s, %s]" % tuple(_F(z) for z in np.quantile(_b, [0.025, 0.975]))
_q = json.load(open("results/rollfull4_r5.json"))
M["RtNodes"] = str(json.load(open("results/rollmain_r5.json"))["nodes"])
_q["mt_idle"] = json.load(open("results/rollm_r5.json"))["mt_idle"]
_u = json.load(open("results/rollstr_r5.json"))
_g = json.load(open("results/longm.json"))
_O = pd.read_parquet("results/outages.parquet")
for _k, _v in (
    ("RoAll", _q["rf_all"]),
    ("RoIdle", _q["rf_idle"]),
    ("RoIso", _q["rf_iso"]),
    ("RoDiff", _q["rf_diff"]),
    ("RoMt", _q["mt_idle"]),
    ("RoNew", _u["iso_new"]),
    ("RoEv", _u["ev_iso_new"]),
    ("LgOne", _g["long_1h_all"]),
    ("LgDay", _g["long_24h_all"]),
    ("LaOne", _g["any_1h_all"]),
):
    M[_k] = "%.2f" % _v[0]
    M[_k + "CI"] = "[%.2f, %.2f]" % tuple(_v[1:3])

for _k, _d in (("Pw", "pw"), ("Zm", "zm"), ("Pc", "pc"), ("Rf", "rf")):
    for _K, _e in (("All", "all"), ("Idle", "idle"), ("Iso", "iso"), ("Diff", "diff")):
        _v = _q[_d + "_" + _e]
        M["Rq" + _k + _K] = _F(_v[0]).replace("-", "$-$")
        M["Rq" + _k + _K + "CI"] = "[%s, %s]" % tuple(_F(z).replace("-", "$-$") for z in _v[1:3])
_t = {t: json.load(open(f"results/rollmain_r{t}.json")) for t in (2, 10)}
M["RqIsoN"] = str(_q["rf_iso"][3])
for t, T_ in ((2, "Two"), (10, "Ten")):
    _v = _t[t]["rf_idle"]
    M["Rq" + T_] = "%.2f [%.2f, %.2f]" % tuple(_v[:3])
    M["RqWk" + T_] = str(_t[t]["weeks"])
_Q = pd.read_parquet("results/quality.parquet")
_Q = _Q[_Q.n >= 500]
_p = json.load(open("results/rollmain_q5.json"))
M["QpWk"] = str(_p["weeks"])
for _k, _e in (("QpRf", "rf_idle"), ("QpPw", "pw_idle"), ("QpZm", "zm_idle")):
    M[_k] = _F(_p[_e][0])
    M[_k + "CI"] = "[%.2f, %.2f]" % tuple(_p[_e][1:3])
_y = json.load(open("results/quality2.json"))
_z = pd.DataFrame(_y["month"]).set_index("m")
_x = pd.read_parquet("results/quality2.parquet")
_x = _x[(_x.n >= 500) & (_x.ev >= 100)]
M["SwAll"] = str(len(_x))
M["SwOk"] = str(int((_x.share <= 0.05).sum()))
M["SwBad"] = str(int((_x.share > 0.05).sum()))
M["SwBoth"] = str(int(((_x.share > 0.05) & (_x.hi > 0.05)).sum()))
M["SwOdd"] = str(int(((_x.share <= 0.05) & (_x.hi > 0.05)).sum()))
M["SwRho"] = "%.2f" % _y["rho"]
M["SmN"] = str(len(_z))
M["SmMiss"] = "{:,}".format(int(round((_z.ev * _z.miss).sum()))).replace(",", "{,}")
M["SmMissP"] = "%.0f" % (100 * (_z.ev * _z.miss).sum() / _z.ev.sum())
M["SmSep"] = "%.0f" % (100 * _z.miss["21-09"])
M["SmAug"] = "%.0f" % (100 * _z.node_share["21-08"])
M["SmLate"] = "%.1f" % (100 * _z.miss[_z.index >= "21-12"].max())
M["SmEarly"] = "%.1f" % (100 * _z.miss[_z.index <= "20-10"].max())
_Q["m"] = pd.to_datetime((_Q.week * 7 - 3) * 86400, unit="s").dt.strftime("%y-%m")
_Q["h"] = _Q.hi * _Q.n
_g2 = _Q.groupby("m")[["h", "n"]].sum()
_g2 = 100 * _g2.h / _g2.n
_b = _g2[(_g2.index >= "20-11") & (_g2.index <= "21-11")]
_r2 = _g2.drop(_b.index)
M["QmLo"] = "%.0f" % _b.min()
M["QmHi"] = "%.0f" % _b.max()
M["QmFeb"] = "%.0f" % _r2["22-02"]
_r2 = _r2.drop("22-02")
M["QmMed"] = "%.0f" % _r2.median()
M["QmMax"] = "%.0f" % _r2.max()
_S = json.load(open("results/simul.json"))
M["QsSame"] = "%.0f" % (100 * _S["same"])
M["QsJit"] = "%.0f" % (100 * _S["jit"])
M["QsMed"] = "%.0f" % _S["median_h"]
_o = json.load(open("results/rollmain.json"))
M["RuRf"] = "%.2f" % _o["rf_idle"][0]
M["RuPw"] = "%.2f" % _o["pw_idle"][0]
_i4 = json.load(open("results/in2p3.json"))
M["InJobs"] = "%.1f" % (_i4["jobs"] / 1e6)
M["InNodes"] = str(_i4["nodes"])
M["InEv"] = str(_i4["events"])
M["InEvN"] = str(_i4["ev_nodes"])
M["InDays"] = str(_i4["days"])
for _k, _e in (
    ("InSh", "shared"),
    ("InFive", "same5"),
    ("InAlone", "alone"),
    ("InTop", "top3"),
    ("InHour", "back1"),
    ("InDay", "back24"),
    ("InDayAl", "back24_alone"),
):
    M[_k] = "%.0f" % (100 * _i4[_e])
_gs = pd.DataFrame([json.loads(l) for l in open("results/graafe_seeds.jsonl")])
_g3 = pd.DataFrame([json.loads(l) for l in open("results/graafe.jsonl")])
_rk = _gs.rack.astype(str).unique()
_g3 = _g3[(_g3.h == 1) & (_g3["var"] == "orig") & _g3.rack.astype(str).isin(_rk)]
_sd = [_g3.busy_unshared.median(), *_gs.groupby("seed").busy_unshared.median()]
M["GsLo"] = "%.2f" % min(_sd)
M["GsHi"] = "%.2f" % max(_sd)
M["GsN"] = str(len(_rk))
_ow = json.load(open("results/oddweeks.json"))
M["OwOdd"] = "%.0f" % (100 * _ow["only power fails"]["tog"])
M["OwBad"] = "%.0f" % (100 * _ow["stream fails"]["tog"])
_tl = json.load(open("results/twolabels.json"))
M["TlRuAn"] = "%.3f" % (100 * _tl["ruad"]["anom_share"])
M["TlRuDr"] = "%.1f" % (100 * _tl["ruad"]["dr_of_anom"])
M["TlPuAn"] = "%.1f" % (100 * _tl["first10"]["anom_share"])
M["TlPuDr"] = "%.0f" % (100 * _tl["first10"]["dr_of_anom"])
_lp = json.load(open("results/lisapair.json"))
M["LpNf"] = "{:,}".format(_lp["nf"]).replace(",", "{,}")
M["LpHit"] = str(_lp["nf_hit"])
M["LpOther"] = "%.1f" % (100 * _lp["other_hit"])
M["LpN"] = "%.2f" % (_lp["other"] / 1e6)
M["LpLater"] = str(_lp["later"])
_ie = pd.read_parquet("results/in2p3_ev.parquet")
M["InMaint"] = str(
    int(
        pd.to_datetime(_ie.end, unit="s")
        .dt.tz_localize("UTC")
        .dt.tz_convert("Europe/Paris")
        .dt.strftime("%m-%d")
        .isin(["03-12", "06-25", "09-17", "12-03"])
        .sum()
    )
)
_nc = json.load(open("results/nfclean.json"))["clean"]
M["NcOn"] = "%.0f" % (100 * _nc["nf"])
M["NcN"] = "{:,}".format(_nc["n"]).replace(",", "{,}")
M["NcBusy"] = "%.0f" % (100 * _nc["busy"])
_ra, _rb, _rc = [json.load(open(f"results/readthrough_{x}.json")) for x in "abc"]
_n = lambda v: "{:,}".format(v).replace(",", "{,}")
_g6 = [_ra[f"gap{h}"] for h in (1, 2, 6, 12)]
M.update(
    RtDrop="%.0f" % (100 * _rc["dropped"]),
    RtUnkEv="%.1f" % (100 * _ra["gap6"]["all_unknown"]),
    RtEver="%.0f" % (100 * _ra["gap6"]["ever"]),
    RtGapHi=_n(max(x["isolated"] for x in _g6)),
    RtGapLo=_n(min(x["isolated"] for x in _g6)),
    RtShLo="%.0f" % (100 * min(x["mean_share"] for x in _g6)),
    RtShHi="%.0f" % (100 * max(x["mean_share"] for x in _g6)),
    RtGapZero=_n(_ra["gap0"]["isolated"]),
    RtShZero="%.0f" % (100 * _ra["gap0"]["mean_share"]),
)
_fo = json.load(open("results/folds_main.json"))
_f1 = json.load(open("results/first_run/replay_main.json"))
_f2n = json.load(open("results/rule_nine_labels/replay_main.json"))
_fs = json.load(open("results/replay_main_open_false.json"))
_rn = json.load(open("results/replay_main.json"))
_go = json.load(open("results/gaponset.json"))
_ci = json.load(open("results/cells_ci.json"))
_cu = json.load(open("results/curve_main.json"))
_c1 = json.load(open("results/first_run/replay_chance_main.json"))
_o1 = json.load(open("results/first_run/rollfull4_r5.json"))
_sc = json.load(open("results/strictcmp.json"))
M.update(
    SrN="{:,}".format(_sc["selection"]["node_blocks"]).replace(",", "{,}"),
    ReSimpleX="%.1f" % _c1["B_50"]["chance"],
    SrOldIdle="%.2f" % _o1["rf_idle"][0],
    ScNeg="%.1f" % (100 * _sc["coverage"]["neg_unscored"]),
    **{"ReOld" + _s: str(_f1[_s + "_5"].get("timely", 0)) for _s in "ABC"},
)
_fc = [x for x in _fo["folds"] if x["set"] == "C" and x["bud"] == 5]
M.update(
    RfCLo="%.1f" % min(x["test_false"] for x in _fc),
    RfCHi="%.1f" % max(x["test_false"] for x in _fc),
    RfCBlk=str(max(x["timely"] for x in _fc)),
)
_p0 = lambda v: "%.0f" % (100 * v)
_ci2 = lambda v: "[%.0f, %.0f]" % (100 * v[1], 100 * v[2])
_sg = lambda v: ("%.2f" % v).replace("-", "$-$")
_ja = _ci["job_absence"]
_ho = [json.load(open(f"results/replay_main_hole_{z}.json")) for z in "fl"]
assert all(
    h[f"{a}_{b}"].get("timely", 0) == _rn[f"{a}_{b}"].get("timely", 0)
    for h in _ho
    for a in "ABC"
    for b in (1, 5, 10, 50)
)
_se = json.load(open("results/seeds.json"))
for _s in "ABC":
    for _b, _w in ((5, "Five"), (50, "Fifty")):
        for _z, _y in ((0, "a"), (1, "b"), (2, "c")):
            M["Se" + _s + _w + _y] = str(_se[f"{_z}_{_s}_{_b}"]["timely"])
    M["Se" + _s + "Iso"] = str(max(_se[f"{z}_{_s}_5"]["isolated"] for z in (0, 1, 2)))
    M["Se" + _s + "Days"] = str(max(_se[f"{z}_{_s}_5"]["days"] for z in (0, 1, 2)))
assert all(_se[f"{z}_diff_C_A_{b}"][1] <= 0 <= _se[f"{z}_diff_C_A_{b}"][2] for z in (0, 1, 2) for b in (5, 50))
M.update(
    HoAdd=_n(_ho[0]["events"] - _rn["events"]),
    HoChance="%.1f" % json.load(open("results/replay_chance_main_hole_f.json"))["B_50"]["chance"],
)
M.update(
    **{"ReNine" + _s: str(_f2n[_s + "_5"].get("timely", 0)) for _s in "ABC"},
    **{"ReSt" + _s: str(_fs[_s + "_5"].get("timely", 0)) for _s in "ABC"},
    ReNineEv=_n(_f2n["events"]),
    ReOpenSl="%.1f" % (100 * _rn["open_slots"]),
    ReOpenB=str(_rn["B_5"].get("open", 0)),
    ReOpenBfifty=str(_rn["B_50"].get("open", 0)),
    ReOpenBad=str(_rn["B_5"]["next_label"]["anomalous"]),
    ReOpenBadFifty=str(_rn["B_50"]["next_label"]["anomalous"]),
    GoBad=_n(_go["holes_then_anomalous"]),
    GoAll=_n(_go["holes"]),
    FcCI=_ci2(_ci["ratio"]),
    FcYa=_p0(_ci["by"]["year_2021"]["ratio"]),
    FcYb=_p0(_ci["by"]["year_2022"]["ratio"]),
    FcLwLo=_p0(_ci["leave_week"][0]),
    FcLwHi=_p0(_ci["leave_week"][1]),
    FcLrLo=_p0(_ci["leave_rack"][0]),
    FcLrHi=_p0(_ci["leave_rack"][1]),
    FcDay=_p0(_ci["noday"]["ratio"][0]),
    FcIso=_p0(_ci["iso"]["ratio"][0]),
    FcIsoCI=_ci2(_ci["iso"]["ratio"]),
    JaMean="%.2f" % _ja["mean"][0],
    JaMed="%.2f" % _ja["median"][0],
    JaRfMean="%.2f" % _ja["rf_mean"][0],
    JaDiff=_sg(-_ja["diff_mean"][0]),
    JaDiffCI="[%.2f, %.2f]" % (-_ja["diff_mean"][2], -_ja["diff_mean"][1]),
)
for _s in "ABC":
    for _b, _w in ((5, "Five"), (50, "Fifty"), (100, "Hundred")):
        _x = _cu[f"{_s}_{_b}_frozen"]
        M["Cu" + _s + _w + "I"] = str(_x["timely"] - _x["shared"])
        M["Cu" + _s + _w + "T"] = str(_x["timely"])
        M["Cu" + _s + _w + "F"] = "%.0f" % _x["false"][0]
_rw = json.load(open("results/replay_windows.json"))
M.update(
    RtLateFif=str(_rw["late_B_5"]["15.0"]),
    RtLateZero=str(_rw["late_B_5"]["0.0"]),
    RtLateDay=str(_rw["late_B_5_top_day"][1]),
    RtWinAdd=str(_rw["long_not_main"]),
    RtWinSh="%.0f" % (100 * _rw["long_not_main_shared"]),
)
for _s, _l in zip("ABC", "abc"):
    for _b, _w in ((5, "Five"), (50, "Fifty")):
        M["RtM" + _l + _w] = str(_fo["same"][f"{_s}_{_b}"]["timely"])
_a = json.load(open("results/apfa.json"))["rf"]["alarm"]
M["RtBase"] = "%.1f" % (100 * _a["pos"] / (_a["pos"] + _a["neg"]))
_j = [json.loads(l) for l in open("results/antic_job.jsonl")]
_j = [x for x in _j if x["h"] == 1 and x["auc"] and x["auc_un"]]
M["RtShPos"] = "%.0f" % (100 * (1 - sum(x["pos_un"] for x in _j) / sum(x["pos"] for x in _j)))
M["RtShAuc"] = "%.2f" % np.median(
    [
        (x["auc"] * x["pos"] - x["auc_un"] * x["pos_un"]) / (x["pos"] - x["pos_un"])
        for x in _j
        if x["pos"] - x["pos_un"] >= 5
    ]
)
M["RoWk"] = str(_q["weeks"])
M["RoNodes"] = str(_q["nodes"])
M["RoEvN"] = "{:,}".format(_u["ev_iso_new"][3])
M["RoSeen"] = "%.0f" % (100 * _u["seen"])
M["OuN"] = "{:,}".format(len(_O)).replace(",", "{,}")
_z = _O.h > 96
M["OuLong"] = "%.0f" % (100 * _z.mean())
M["OuShare"] = "%.0f" % (100 * _O.n[_z].sum() / _O.n.sum())
M["LgNo"] = str(_g["long_1h_all"][5])
_xr = json.load(open("results/replay_xmain.json"))
_xc = json.load(open("results/replay_chance_xmain.json"))
M["XmFiveT"] = str(_xr["B_5"]["timely"])
M["XmFiftyT"] = str(_xr["B_50"]["timely"])
M["XmFiftyX"] = "%.1f" % _xc["B_50"]["chance"]
M["XmFiveX"] = "%.1f" % _xc["B_5"]["chance"]
_tr = json.load(open("results/replay_trend.json"))
assert _tr["A_50"]["timely"] == 56 and _tr["events"] == 4900
for _s, _b, _k in (("B", 5, "Five"), ("B", 50, "Fifty"), ("C", 5, "Five"), ("C", 50, "Fifty")):
    _x = _tr[f"{_s}_{_b}"]
    M["Tr" + _s + _k + "T"] = str(_x["timely"])
    M["Tr" + _s + _k + "X"] = "%.1f" % _x["chance"]
    M["Tr" + _s + _k + "F"] = "%.0f" % _x["false"]
    M["Tr" + _s + _k + "XCI"] = "%.0f to %.0f" % tuple(_x["chance95"])
_cd = json.load(open("results/check_drain.json"))
_rt = [
    (m["month"], m["checks"]["nvidia::memory::retirement"]) for m in _cd if "nvidia::memory::retirement" in m["checks"]
]
_lv = lambda level, months=_rt: [sum(c["levels"][level][i] for _, c in months) for i in (0, 1)]
M["CdN"], M["CdD"] = map(str, _lv("2"))
M["CdP"] = "%.0f" % (100 * _lv("2")[1] / _lv("2")[0])
M["CdLate"] = str(_lv("2", [q for q in _rt if q[0] >= "22-02"])[0])
assert _lv("2", [q for q in _rt if q[0] >= "22-02"]) == [36, 36] and _lv("3")[1] == 0
M["CdUnk"] = str(_lv("3")[0])
_mi = [v for _, c in _rt for v in c["minutes"]]
M["CdAll"], M["CdQuarter"] = str(len(_mi)), str(sum(v == 15 for v in _mi))
M["CdMonths"] = str(len(_rt))
M["CdMassA"] = "{:,}".format(sum(c["mass"][0] for _, c in _rt)).replace(",", "{,}")
M["CdOn"] = "{:,}".format(sum(c["onsets"] for _, c in _rt)).replace(",", "{,}")
_cr = json.load(open("results/counter_rule.json"))
for _k, _n in (
    ("march_august", "Pa"),
    ("september", "Ps"),
    ("corrected_march_august", "Pe"),
    ("xid_march_august", "Px"),
):
    _x = _cr[_k]
    M[_n + "Al"], M[_n + "T"], M[_n + "Fa"] = str(_x["alerts"]), str(_x["timely"]), str(_x["false"])
    M[_n + "Ev"] = "{:,}".format(_x["events"]).replace(",", "{,}")
    M[_n + "Iso"] = "{:,}".format(_x["isolated"]).replace(",", "{,}")
    M[_n + "Nd"] = "{:,}".format(round(_x["node_days"])).replace(",", "{,}")
    M[_n + "Rate"] = "%.1f" % _x["false_rate"]
assert _cr["march_august"]["timely_isolated"] == 23 and _cr["september"]["timely_isolated"] == 9
_of = _cr["march_august"]["minutes_to_event"] + _cr["september"]["minutes_to_event"]
_of = [v - 15 for v in _of]  # a reading counts as available at the end of its slot
assert sum(15 <= v <= 90 for v in _of) == len(_of) - 1
M["CrN"], M["CrMed"] = str(len(_of)), "%.0f" % np.median(_of)
for _w, _n in (("short", "S"), ("long", "L")):
    _x = json.load(open(f"results/counter_rule_{_w}.json"))
    M["Pa" + _n], M["Ps" + _n] = str(_x["march_august"]["timely"]), str(_x["september"]["timely"])
M["PaRate"] = "%.3f" % _cr["march_august"]["false_rate"]
M["PaShare"] = "%.0f" % (100 * _cr["march_august"]["timely_isolated"] / _cr["march_august"]["isolated"])
_ey = json.load(open("results/eye_compare.json"))
_ei = _ey["isolated"]
_en = sum(v["n"] for v in _ei.values())
M["EyN"] = str(_en)
from scipy.stats import beta as _bt

for _a in "ABCD":
    _x = _ei[_a]["n"]
    M["Ey" + _a] = str(_x)
    M["Ey" + _a + "Dr"] = str(_ei[_a]["drained"])
    M["Ey" + _a + "Hw"] = str(_ei[_a]["hw"])
    M["Ey" + _a + "CI"] = "%.0f to %.0f" % (
        100 * _bt.ppf(0.025, _x, _en - _x + 1),
        100 * _bt.ppf(0.975, _x + 1, _en - _x),
    )
_t = _ey["fisher_A_vs_drain_isolated"]
M["EyOthN"] = str(sum(_t[0][1]))
M["EyOthDr"] = str(_t[0][1][0])
M["EyP"] = "%.2f" % _t[1]
_de = json.load(open("results/drain_events.json"))
M["DeEv"] = "{:,}".format(_de["events"]).replace(",", "{,}")
M["DeByEv"] = "%.0f" % (100 * _de["by_event"])
M["DeFirst"] = "%.0f" % (100 * _de["first"])
M["LgN"] = str(int(_g["long_24h_all"][5]))
A3 = json.load(open("results/adastra.json"))
_i = A3["pow"]["isolated"]["power -5 min"]
_h = A3["pow"]["isolated"]["power -60 min"]
M["AdJobs"] = "{:,}".format(A3["jobs"]).replace(",", "{,}")
M["AdNodes"] = str(A3["nodes"])
M["AdEv"] = str(A3["events"])
M["AdBig"] = str(A3["same_second"])
M["AdIso"] = str(A3["iso"])
M["AdIsoN"] = str(A3["iso_nodes"])
M["AdTop"] = str(A3["iso_top"])
M["AdBack"] = "%.0f" % (100 * A3["back24_iso"])
M["AdBackN"] = str(A3["n_back_iso"])
M["AdUser"] = "%.0f" % (100 * A3["topuser"])
M["AdPow"], M["AdPowLo"], M["AdPowHi"] = ["%.2f" % v for v in _i[1:]]
M["AdPowH"], M["AdPowHLo"], M["AdPowHHi"] = ["%.2f" % v for v in _h[1:]]
M["AdPowHN"] = str(_h[0])
M["AdGap"] = "%.0f" % ((pd.Timestamp(A3["first_after"]) - pd.Timestamp(A3["last_before"])).total_seconds() / 3600)
M["LiMiss"] = "%.0f" % (100 * LC["missing"])
M["LiMissN"] = "%.1f" % (100 * L["rule_miss_normal"])
LS = json.load(open("results/lisa_state.json"))
M["LsN"] = str(LS["all"][3])
LF = json.load(open("results/lisa_state_first.json"))
M["LsFirstAll"], M["LsFirstIdle"] = "%.2f" % LF["all"], "%.2f" % LF["idle_only"]
for k, K in (("all", "All"), ("idle_only", "Idle")):
    M["Ls" + K], M["Ls" + K + "Lo"], M["Ls" + K + "Hi"] = ["%.2f" % v for v in LS[k][:3]]
JI = json.load(open("results/jobidle.json"))
NJ = json.load(open("results/nfjob.json"))
for k, K in (("test_idle", "Test"), ("test_idle_iso", "Iso")):
    M["Ji" + K], M["Ji" + K + "Lo"], M["Ji" + K + "Hi"] = ["%.2f" % v for v in JI[k][:3]]
M["JiAll"], M["JiFAll"], M["JiFTest"], M["JiFIso"] = [
    "%.2f" % JI[k][0] for k in ("test_all", "full_all", "full_idle", "full_idle_iso")
]
M["JiIsoN"] = str(JI["test_idle_iso"][3])
M["JiOnBad"], M["JiOnGood"] = "%.0f" % (100 * JI["job_on_anom"]), "%.0f" % (100 * JI["job_on_normal"])
M["NfJobs"] = str(NJ["jobs"])
M["NfHit"] = "%.0f" % (100 * NJ["any_hit"])
_c = lambda v: "{:,}".format(v).replace(",", "{,}")
NT = json.load(open("results/nftime.json"))
M["NtIsoOne"] = str(NT["iso_single"]["jobs"])
M["NtIsoOneHit"] = "%.0f" % (100 * NT["iso_single"]["within30"])
M["NtShared"] = "%.0f" % (100 * NJ["shared"])
MT = json.load(open("results/match2.json"))
M["MtDup"] = "%.0f" % (100 * MT["table_dup"])
M["MtRev"] = "%.1f" % (100 * MT["table_not_stream_keys"])
GT = pd.DataFrame([json.loads(l) for l in open("results/graafe_t.jsonl")]).drop_duplicates(["rack", "h"], keep="last")
M["GtN"] = str(len(GT))
assert len(GT) == 49
_g17 = json.load(open("results/replay_g_17.json"))
M.update(
    RgOldN=str(_g17["racks"]),
    RgOldT=str(_g17["graph_50"]["timely"]),
    RgOldEv=str(_g17["events"]),
    RgOldX="%.1f" % _g17["graph_50"]["chance"],
    GtOldBusy="%.2f" % GT[GT.rack.astype(int) % 3 == 0].time_busy.median(),
)
_gr = np.random.default_rng(0)


def _mc(v):
    v = pd.to_numeric(v).dropna().values
    b = np.median(_gr.choice(v, (2000, len(v))), 1)
    return float(np.median(v)), *map(float, np.quantile(b, [0.025, 0.975])), len(v)


for _v, _V in (("row", "Row"), ("time", "Time"), ("time_noval", "Nov")):
    for _s, _S in (
        ("all", "All"),
        ("normal", "Norm"),
        ("busy", "Busy"),
        ("busy_un", "Un"),
        ("new", "New"),
        ("new_busy", "Nb"),
    ):
        _x = _mc(GT[_v + "_" + _s])
        M["Gt" + _V + _S] = "%.2f" % _x[0]
        M["Gt" + _V + _S + "CI"] = "[%.2f, %.2f]" % _x[1:3]
M["GtLast"] = "%.2f" % _mc(GT.last_all)[0]
M["GtNojob"] = "%.2f" % _mc(GT.nojob_normal)[0]
_dy = json.load(open("results/replay_days.json"))
_sh = json.load(open("results/replay_short.json"))
M["RsEv"] = "{:,}".format(_sh["events"]).replace(",", "{,}")
for _w, _W in (("main", "Main"), ("short", "Short"), ("long", "Long")):
    for _a in "ABC":
        for _B, _bn in ((5, "Five"), (50, "Fifty")):
            _x = _dy.get(f"{_w}_{_a}_{_B}")
            if _x:
                (
                    M["Rd" + _W + _a + _bn + "T"],
                    M["Rd" + _W + _a + _bn + "D"],
                    M["Rd" + _W + _a + _bn + "Top"],
                    M["Rd" + _W + _a + _bn + "Rest"],
                ) = [str(_x[z]) for z in ("timely", "days", "top_n", "rest")]
_lw = {"short": ("15 to 75",), "main": ("30 to 90",), "long": ("60 to 120",)}
_ls = np.load("results/shared.npy") // 900 - json.load(open("results/occ.json"))["t0"]
_ro = ""
for _w in ("short", "main", "long"):
    _j = json.load(open("results/replay_%s.json" % _w))
    _al = pd.read_parquet(f"results/alerts_{_w}.parquet")
    _al = _al[_al.kind == "timely"]
    _ro += (
        _lw[_w][0]
        + " & {:,}".format(_j["events"])
        + "".join(
            " & %d (%d)" % (_dy[f"{_w}_{_a}_{_B}"]["timely"], _dy[f"{_w}_{_a}_{_B}"]["days"])
            for _B in (5, 50)
            for _a in "ABC"
        )
        + "\\\\\n"
    )
    _ro += (
        " & False"
        + "".join(
            " & %.1f" % json.load(open(f"results/replay_{_w}.json"))[f"{_a}_{_B}"]["false_per_1000nd"][0]
            for _B in (5, 50)
            for _a in "ABC"
        )
        + "\\\\\n"
    )
    for _a in "ABC":
        _x = _al[(_al["set"] == _a) & (_al.bud == 5)]
        M["Rm" + _w.title() + _a] = "%.0f" % (100 * np.isin(_x.ev.astype(int), _ls).mean()) if len(_x) else "0"
open(OUT + "table_lead.tex", "w").write(
    "\\begin{table}[t]\\centering\\footnotesize\\caption{Events caught in time for three lead windows, in brackets the number of days on which they fall, and below them the false alerts per 1{,}000 node-days measured in the test. J: job history; S: sensors; J+S: both.}\\label{tab:lead}\n\\setlength{\\tabcolsep}{2.6pt}\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule &  & \\multicolumn{3}{c}{Target 5} & \\multicolumn{3}{c}{Target 50}\\\\ Lead (min) & Events & J & S & J+S & J & S & J+S\\\\\\midrule\n"
    + _ro
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
_lg = json.load(open("results/replay_long.json"))
M["RlEv"] = "{:,}".format(_lg["events"]).replace(",", "{,}")
M["RlPct"] = "%.1f" % (100 * _lg["A_5"]["recall"][0])
M["RsPct"] = "%.1f" % (100 * _sh["B_5"]["recall"][0])
_de = json.load(open("results/drain_events.json"))
M["PreN"] = M["OnN"]
M["OnDr"] = "%.0f" % (100 * _de["first"])
_d2 = json.load(open("results/dur2h.json"))
_k2 = _d2["kept"]
_i2 = "{:,}"
M["DuEv"] = "{:,}".format(_d2["events"]).replace(",", "{,}")
M["DuKeep"] = "%.0f" % (100 * _k2["event_share"])
M["DuSamp"] = "%.0f" % (100 * _k2["sample_share"])
M["DuEither"] = "%.0f" % (100 * _k2["either"])
M["DuShared"] = "%.0f" % (100 * _k2["machine_wide"])
M["DuIso"] = "{:,}".format(_k2["isolated"]).replace(",", "{,}")
M["DuIsoDr"] = "%.0f" % (100 * _k2["isolated_drained"])
M["DuIsoHw"] = "%.0f" % (100 * _k2["isolated_hw"])
_gz = [json.load(open(f"results/replay_g_s{z}.json")) for z in (1, 2)]
_gt = pd.read_json("results/graafe_t_seeds.jsonl", lines=True)
assert (_gt.groupby("seed").size() == 49).all()
M.update(
    RgSbT=str(_gz[0]["graph_50"]["timely"]),
    RgScT=str(_gz[1]["graph_50"]["timely"]),
    RgSbW=str(_gz[0]["graph_50"]["machine_wide"]),
    RgScW=str(_gz[1]["graph_50"]["machine_wide"]),
    RgSX="%.1f and %.1f" % tuple(z["graph_50"]["chance"] for z in _gz),
    RgSD=str(max(z["graph_50"]["days"] for z in _gz)),
    GtSb="%.2f" % _gt[_gt.seed == 1].time_busy.median(),
    GtSc="%.2f" % _gt[_gt.seed == 2].time_busy.median(),
)
_al = json.load(open("results/alt.json"))
for _z in "LSR":
    for _s in "ABC":
        for _B, _bn in ((5, "Five"), (50, "Fifty")):
            _x = _al.get(f"{_z}_{_s}_{_B}")
            if _x:
                M.update(
                    {
                        f"Al{_z}{_s}{_bn}T": str(_x["timely"]),
                        f"Al{_z}{_s}{_bn}F": "%.0f" % _x["false"],
                        f"Al{_z}{_s}{_bn}X": "%.1f" % _x["chance"],
                        f"Al{_z}{_s}{_bn}CI": "%.0f to %.0f" % tuple(_x["chance95"]),
                        f"Al{_z}{_s}{_bn}I": str(_x["isolated"]),
                        f"Al{_z}{_s}{_bn}D": str(_x["days"]),
                    }
                )
_sl = json.load(open("results/select.json"))
for _s in "ABC":
    for _B, _bn in ((5, "Five"), (50, "Fifty")):
        _x = _sl[f"{_s}_{_B}"]
        M.update(
            {
                f"Sl{_s}{_bn}T": str(_x["timely"]),
                f"Sl{_s}{_bn}F": "%.0f" % _x["false"],
                f"Sl{_s}{_bn}X": "%.1f" % _x["chance"],
                f"Sl{_s}{_bn}CI": "%.0f to %.0f" % tuple(_x["chance95"]),
            }
        )
        for _z in "FQ":
            M[f"Al{_z}{_s}{_bn}T"] = str(_sl["settings"][f"{_z}_{_s}_{_B}"]["timely"])
M.update(
    SlVal=str(_sl["B_50"]["val_timely"][5]),
    SlTest=str(_sl["B_50"]["by_block"][5]),
    SlTop=str(max(_sl["B_50"]["by_block"])),
)
_rb = lambda k: (
    [_se[f"{z}_{k}_5"]["timely"] for z in (0, 1, 2)]
    + [_al[f"{z}_{k}_5"]["timely"] for z in "LSR"]
    + [_sl["settings"][f"{z}_{k}_5"]["timely"] for z in "FQ"]
    + [_sl[f"{k}_5"]["timely"]]
)
M.update(RbSLo=str(min(_rb("B"))), RbSHi=str(max(_rb("B"))), RbHLo=str(min(_rb("A"))), RbHHi=str(max(_rb("A"))))
_as = json.load(open("results/altR_same.json"))
M.update(
    AsFifty=str(_as["B_50"]["timely"]),
    AsFiftyR="%.1f" % (100 * _as["B_50"]["timely"] / 4900),
    AsFiftyX="%.1f" % _as["B_50"]["chance"],
    AsFiftyI=str(_as["B_50"]["isolated"]),
    AsFiftyD=str(_as["B_50"]["days"]),
    AsTop=str(_as["B_50"]["top"]["2022-07-04"]),
    AsFive=str(_as["B_5"]["timely"]),
)
M["AlRBFiftyR"] = "%.1f" % (100 * _al["R_B_50"]["timely"] / 4900)
_lr = json.load(open("results/lisa_replay.json"))
_r3 = lambda k, t, f="timely": [_lr[f"{k}_{t}_{q}"][f] for q in (0, 1, 2)]
_l3 = lambda v: "%d, %d and %d" % tuple(v)
M.update(
    LrEv=str(_lr["events"]),
    LrDays=str(_lr["event_days"]),
    LrNd="{:,}".format(round(_lr["node_days"])).replace(",", "{,}"),
    LrMax=str(max(max(_r3(k, 5)) for k in ("history", "sensors", "both"))),
    LrHist=_l3(_r3("history", 50)),
    LrSens=_l3(_r3("sensors", 50)),
    LrBoth=_l3(_r3("both", 50)),
    LrCh="%.1f to %.1f" % (min(_r3("sensors", 50, "chance")), max(_r3("sensors", 50, "chance"))),
)
_rg = json.load(open("results/replay_g.json"))
_kk = lambda v: "{:,}".format(round(v)).replace(",", "{,}")
M["RgN"] = str(_rg["nodes"])
M["RgNd"] = _kk(_rg["nd"])
M["RgEv"] = _kk(_rg["events"])
M["RgFiftyTop"] = str(_rg["graph_50"]["top_day"])
M["RgFiftyXCI"] = "%.0f to %.0f" % tuple(_rg["graph_50"]["chance95"])
for _B, _bn in ((5, "Five"), (50, "Fifty")):
    _x = _rg[f"graph_{_B}"]
    M["Rg" + _bn + "T"] = str(_x["timely"])
    M["Rg" + _bn + "R"] = "%.1f" % (100 * _x["recall"])
    M["Rg" + _bn + "X"] = "%.1f" % _x["chance"]
    M["Rg" + _bn + "D"] = str(_x["days"])
    M["Rg" + _bn + "W"] = str(_x["machine_wide"])
    M["Rg" + _bn + "F"] = "%.1f" % _x["false1000"]
    M["RgC" + _bn + "T"] = str(_rg[f"C_{_B}"]["timely"])
M["RgCFiftyF"] = "%.1f" % _rg["C_50"]["false1000"]
_r4 = json.load(open("results/review4.json"))
_sr = json.load(open("results/strict_rerun.json"))
assert (
    _sr["nodes_that_differ"] == 0
    and _r4["weeks"]["without_500"] == _r4["weeks"]["all_rules"]
    and not _r4["silence_main"]
)
M.update(
    RvShared=str(_r4["main_5"]["shared"]),
    RvBothOnly=str(_r4["main_5"]["both_only"]),
    RvHistOnly=str(_r4["main_5"]["history_only"]),
    RvLo=str(_r4["ranks"]["lo"]),
    RvHi=str(_r4["ranks"]["hi"]),
    RvNodes=str(_sr["nodes"]),
)
_ft = json.load(open("results/fixed_time.json"))
_fm = _ft["main"]
_fa = json.load(open("results/fixed_time_alt.json"))
_un = json.load(open("results/unscored.json"))
_uc = _un["counts"]
_kf = lambda v: "{:,}".format(v).replace(",", "{,}")
assert (
    _fm["unknown"] == max(_fm["unknown_starts"].values())
    and all(_fm[f"{x}_5"]["known_state"] == _fm[f"{x}_5"]["timely"] for x in "ABC")
    and all(_fm[f"{x}_5"]["batches_with_hits"] == _fm[f"{x}_5"]["batches_where_all_nodes_qualify"] for x in "AC")
    and _fm["C_50"]["known_state"] == _fm["C_50"]["timely"] - 1
)
M.update(
    FtSlots=str(_fm["onset_slots"]),
    FtShDays=str(_fm["shared_days"]),
    FtTop="%.0f" % (100 * _fm["top5_share"]),
    FtUnk=str(_fm["unknown"]),
    FtKnown=_kf(_fm["events"] - _fm["unknown"]),
    FtAlt="%.0f" % _fa["R_B_50"]["expected"],
    FtShortX="%.1f" % _fa["short_B_5_without_4jul"]["expected"],
    FtShortQ=str(_fa["short_B_5_without_4jul"]["lead15"]),
    FtShortHw=str(_ft["short"]["B_5"]["hw_without_4jul"]),
    FtShortEv=_kf(_ft["short"]["events_without_4jul"]),
)
M.update(
    UnPN="%.0f" % (100 * _uc["anomalous_no_job"]["unscored"]),
    UnPJ="%.0f" % (100 * _uc["anomalous_job"]["unscored"]),
    UnN="%.1f" % (100 * max(_uc["normal_job"]["unscored"], _uc["normal_no_job"]["unscored"])),
    UnHi="%.0f" % (100 * _un["high"]["share"]),
    UnLo="%.0f" % (100 * _un["low"]["share"]),
)
_ro3 = json.load(open("results/roll_other.json"))
assert (
    _ro3["nodes"] == 846
    and _ro3["weeks"] == 56
    and all(
        "%.2f" % _ro3["rf_" + k][0] == M["RqRf" + K]
        for k, K in (("all", "All"), ("idle", "Idle"), ("iso", "Iso"), ("drop", "Diff"))
    )
)
for _k, _K in (("gb", "Gb"), ("lr", "Lr")):
    for _e, _E in (("all", "All"), ("idle", "Idle"), ("iso", "Iso"), ("drop", "Diff")):
        _v = _ro3[f"{_k}_{_e}"]
        M["Ro" + _K + _E] = "%.2f" % _v[0]
        M["Ro" + _K + _E + "CI"] = "[%.2f, %.2f]" % tuple(_v[1:3])
    M["Ro" + _K + "Share"] = "%.0f" % (100 * _ro3[_k + "_share"])
_eg = json.load(open("results/event_groups.json"))
_ss = json.load(open("results/same_status.json"))
_ci = lambda v: "[%.2f, %.2f]" % tuple(v[1:])
assert _eg["groups"]["all"] == _rn["events"] and all(
    _eg[f"{x}_{b}"]["all"]["hits"] == _rn[f"{x}_{b}"]["timely"] for x in "ABC" for b in (5, 50)
)
_i = _eg["groups"]
M.update(
    {
        "EgBrief": "%.0f" % (100 * _eg["brief"]),
        "EgSh": "%.0f" % (100 * _i["shared"] / _i["all"]),
        "EgAl": str(_i["isolated_alarm"]),
        "EgAlB": str(_eg["B_5"]["isolated_alarm"]["hits"]),
        "EgAlBF": str(_eg["B_50"]["isolated_alarm"]["hits"]),
        "EgAlBX": "%.1f" % _eg["B_5"]["isolated_alarm"]["chance"],
        "EgAlBFX": "%.1f" % _eg["B_50"]["isolated_alarm"]["chance"],
        "SsMed": "%.2f" % _ss["same"]["median"][0],
        "SsMedCI": _ci(_ss["same"]["median"]),
        "SsMean": "%.2f" % _ss["same"]["mean"][0],
        "SsMeanCI": _ci(_ss["same"]["mean"]),
        "SsShare": "%.0f" % (100 * _ss["same"]["share"][0]),
        "SsNJ": "%.0f" % (100 * _ss["share_nojob_job"][0]),
    }
)
_L = []
for _k, _nm in (
    ("shared_brief", "Machine-wide, brief"),
    ("shared_longer", "Machine-wide, longer"),
    ("isolated_brief", "Isolated, brief"),
    ("isolated_longer_no_alarm", "Isolated, longer, no alarm"),
    ("isolated_longer_alarm", "Isolated, longer, alarm"),
    ("all", "All"),
):
    _L.append(
        ("\\midrule " if _k == "all" else "")
        + _nm
        + " & "
        + "{:,}".format(_i[_k]).replace(",", "{,}")
        + "".join(" & %d" % _eg[f"{x}_{b}"][_k]["hits"] for b in (5, 50) for x in "ABC")
        + " & %.1f\\\\" % _eg["B_50"][_k]["chance"]
    )
assert all(
    sum(
        v[k] if isinstance(v[k], int) else 0
        for k in (
            "shared_brief",
            "shared_longer",
            "isolated_brief",
            "isolated_longer_no_alarm",
            "isolated_longer_alarm",
        )
    )
    == v["all"]
    for v in [_i]
)
open(OUT + "table_groups.tex", "w").write(
    "\\begin{table}[t]\\centering\\footnotesize\\caption{New events of the main replay by type, and those caught in time at validation targets of 5 and 50. Brief: one anomalous slot in the first six hours; longer: more than one. Alarm: a hardware-related check fires in one of the anomalous slots of these six hours. H: job history, S: sensors, B: both. Random: mean for random alerts, as many as S raises at 50. This split was made after the replay.}\\label{tab:groups}\n\\begin{tabular}{@{}l@{\\hspace{5pt}}r@{\\hspace{6pt}}ccc@{\\hspace{8pt}}cccc@{}}\\toprule & & \\multicolumn{3}{c}{Target 5} & \\multicolumn{4}{c}{Target 50}\\\\\nEvents & $n$ & H & S & B & H & S & B & Random\\\\\\midrule\n"
    + "\n".join(_L)
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
_rw = [json.load(open(f"results/replay_raw{k}.json")) for k in ("", "2")]
_nm = dict(A="Job history", B="Board sensors", R="Raw metrics", T="All telemetry", C="Telemetry and job history")
_rows = []
for _s, _t in _nm.items():
    for _m in ("trees", "linear"):
        _c = []
        for _x in _rw:
            _u, _v = _x[f"{_s}_{_m}_5"], _x[f"{_s}_{_m}_50"]
            _c += [f"{_q['timely']} ({_q['isolated']})" for _q in (_u, _v)] + [
                "%.1f" % _v["chance"],
                "%.0f" % _v["false"],
            ]
        _rows.append(
            f"{_t if _m == 'trees' else ''} & {_m if _m == 'trees' else 'logistic'} & " + " & ".join(_c) + "\\\\"
        )
_big = lambda v: "{:,}".format(v).replace(",", "{,}")
open(OUT + "table_raw.tex", "w").write(
    "\\begin{table*}[t]\\centering\\footnotesize\\caption{Replay with the finer raw metrics of 2022. Events caught in time at targets of 5 and 50, with isolated events in brackets, the mean for random alerts at 50, and the measured false alerts per 1{,}000 node-days at 50. First test: May to August, "
    + _big(_rw[0]["events"])
    + " events; second: July and August, "
    + _big(_rw[1]["events"])
    + " events.}\\label{tab:raw}\n\\begin{tabular}{@{}llcccccccc@{}}\\toprule & & \\multicolumn{4}{c}{Training to 26 March} & \\multicolumn{4}{c}{Training to 31 May}\\\\\nInputs & Model & 5 & 50 & Random & False & 5 & 50 & Random & False\\\\\\midrule\n"
    + "\n".join(_rows)
    + "\\bottomrule\\end{tabular}\\end{table*}\n"
)
for _k, _x in zip(("Ra", "Rb"), _rw):
    M[_k + "Ev"], M[_k + "Iso"] = _big(_x["events"]), _big(_x["events"] - _x["shared"])
    for _s in _nm:
        for _m, _l in (("trees", "t"), ("linear", "l")):
            for _b, _w in ((5, "Five"), (50, "Fifty")):
                _q = _x[f"{_s}_{_m}_{_b}"]
                M[_k + _s + _l + _w], M[_k + _s + _l + _w + "I"] = str(_q["timely"]), str(_q["isolated"])
_ov = json.load(open("results/raw_overlap2.json"))
_o = _ov["R_trees_50"]
assert _o["after_page"] == _ov["R_trees_5"]["after_page"] == 0
M["RoPg"], M["RoSl"], M["RoDay"] = str(_ov["events_after_page"]), str(_o["isolated_slots"]), str(_o["isolated_top_day"])
M["RoLin"] = str(_ov["R_linear_50"]["after_page"])
_tl = [_rw[0][f"{s}_{m}_5"]["false"] for s in "BRTC" for m in ("trees", "linear")]
M["RaFLo"], M["RaFHi"] = "%.0f" % min(_tl), "%.0f" % max(_tl)
M["RbRF"], M["RbRX"] = "%.1f" % _rw[1]["R_trees_5"]["false"], "%.1f" % _rw[1]["R_trees_5"]["chance"]
M["RbRFf"], M["RbRXf"] = "%.0f" % _rw[1]["R_trees_50"]["false"], "%.1f" % _rw[1]["R_trees_50"]["chance"]
M["RbBF"] = "%.0f" % _rw[1]["B_trees_5"]["false"]
_wk = json.load(open("results/replay_weeks.json"))
_pc = lambda v: ("%.2f" % v).replace("-", "$-$")
assert all(
    _wk["kept"][f"{x}_{b}"]["timely"] == json.load(open("results/replay_main.json"))[f"{x}_{b}"]["timely"]
    for x in "ABC"
    for b in (5, 50)
) and all(_wk[m][f"diff_{b}"][1] < 0 < _wk[m][f"diff_{b}"][2] for m in ("all", "prev") for b in (5, 50))
for _m, _mn in (("all", "Wa"), ("prev", "Wp")):
    _x = _wk[_m]
    M.update(
        {
            _mn + "Wk": str(_x["weeks"]),
            _mn + "Ev": "{:,}".format(_x["events"]).replace(",", "{,}"),
            _mn + "X": "%.1f" % _x["B_5"]["chance"],
            _mn + "F": "%.0f" % _x["B_5"]["false"],
            _mn + "XF": "%.0f" % _x["B_50"]["chance"],
            _mn + "XFCI": "%.0f to %.0f" % tuple(_x["B_50"]["chance95"]),
        }
    )
    for _s in "ABC":
        M[_mn + _s] = str(_x[f"{_s}_5"]["timely"])
        M[_mn + _s + "F"] = str(_x[f"{_s}_50"]["timely"])
WB = json.load(open("results/weekblock.json"))
M["WbLo"] = "%.2f" % WB["rf_idle"]["loo"][0]
M["WbHi"] = "%.2f" % WB["rf_idle"]["loo"][1]
M["WbTwo"], M["WbFour"] = ["[%.2f, %.2f]" % tuple(WB["rf_idle"][q]) for q in ("ci2", "ci4")]
LL = json.load(open("results/lisa_loo.json"))
_d = LL["days"]
_q = lambda k, m: [LL[x][k][m][0] for x in _d]
M["LoTop"] = "%.0f" % (100 * sum(LL["share"]))
M["LoRfAllLo"], M["LoRfAllHi"] = "%.2f" % min(_q("forest", "all")), "%.2f" % max(_q("forest", "all"))
M["LoRfIdLo"], M["LoRfIdHi"] = "%.2f" % min(_q("forest", "idle")), "%.2f" % max(_q("forest", "idle"))
for k, K in (("power", "Pw"), ("forest", "Rf")):
    M["LoT" + K + "All"], M["LoT" + K + "Id"] = ["%.2f" % LL["all3"][k][m][0] for m in ("all", "idle")]
M["NfOn"] = "%.0f" % (100 * JI["onset_with_nf_1h"])
M["NfIsoN"] = "{:,}".format(JI["iso_onsets"]).replace(",", "{,}")
M["NfBusy"] = "%.0f" % (100 * JI["iso_job_before"])
JT = json.load(open("results/jobidle2.json"))
_b = json.load(open("results/jobbit_detect.json"))
M["JbDet"], M["JbDetLo"], M["JbDetHi"] = ["%.2f" % _b[k] for k in ("auc", "low", "high")]
M["JiFIsoN"] = str(JI["full_idle_iso"][3])
for k, K in (("pw", "Pw"), ("rf", "Rf"), ("pca", "Pca"), ("ruad", "Ruad")):
    for v, V in (("all", "All"), ("idle", "Idle")):
        M["Jt" + K + V] = "%.2f" % JT[k + "_" + v][0]
ci = lambda q: "%.2f [%.2f, %.2f]" % tuple(q[:3])
TI = [("Low power or missing", *[JI[k] for k in ("test_all", "test_idle", "test_idle_iso")])] + [
    (nm, *[JT[k + "_" + v] for v in ("all", "idle", "iso")])
    for nm, k in (
        ("Low node power", "pw"),
        ("Random forest", "rf"),
        ("Mean $|z|$", "zm"),
        ("PCA reconstruction", "pca"),
        ("LSTM autoencoder$^{\\mathrm{a}}$", "ruad"),
    )
]
open(OUT + "table_idle.tex", "w").write(
    "\\begin{table}[t]\\centering\\caption{Detection on samples without a job: median per-node AUC with 95\\% bootstrap interval, test part. The last column also removes machine-wide slots and covers only the "
    + "%d to %d" % (min(JT["pw_iso"][3], JI["test_idle_iso"][3]), max(JT["pw_iso"][3], JI["test_idle_iso"][3]))
    + " nodes with at least five anomalous samples left.}\\label{tab:idle}\\footnotesize\\setlength{\\tabcolsep}{1.5pt}\\begin{tabular}{lccc}\\toprule Score & All samples & No job & No job, isolated\\\\\\midrule\n"
    + "".join("%s & %s & %s & %s\\\\\n" % (n, ci(a), ci(b), "--" if "LSTM" in n else ci(c)) for n, a, b, c in TI)
    + "\\bottomrule\\end{tabular}\\par\\smallskip $^{\\mathrm{a}}$One node per rack; %d nodes remain in the last column, too few to report\\end{table}\n"
    % JT["ruad_iso"][3]
)
jp = pd.read_csv("results/jobpred.csv")
jp["rack"] = jp.rack.astype(str)
af = pd.DataFrame([json.loads(l) for l in open("results/antic_full.jsonl")]).drop_duplicates(["rack", "h"], keep="last")
af["rack"] = af.rack.astype(str)
jm = af.merge(jp, on=["rack", "h"])
RG = np.random.default_rng(0)
for h, H in ((1, "One"), (6, "Six"), (24, "Day")):
    q = jm[jm.h == h]
    for a, b, V in (("onset", "onset_nojob", "On"), ("onset_unshared", "unsh_nojob", "Un")):
        d = (q[a] - q[b]).dropna().values
        w = np.median(RG.choice(d, (4000, len(d))), 1)
        M["Jp" + H + V] = "%.2f" % q[b].median()
        M["Jd" + H + V] = "%.2f" % np.median(d)
        M["Jd" + H + V + "Lo"], M["Jd" + H + V + "Hi"] = "%.2f" % np.quantile(w, 0.025), "%.2f" % np.quantile(w, 0.975)
q = jm[jm.h == 1]
M["JpN"] = str(len(q))
M["JpTpr"], M["JpFpr"], M["JpUtpr"] = ["%.0f" % (100 * q[k].median()) for k in ("onset_tpr", "onset_fpr", "unsh_tpr")]
M["RlAny"] = "%.2f" % json.load(open("results/ruadlabel.json"))["any_critical"]["pooled"]
AJ = json.load(open("results/antic_job.json"))
M["AjN"] = str(AJ["1"]["n"])
for h, H in (("1", "One"), ("6", "Six")):
    M["Aj" + H + "All"] = "%.2f" % AJ[h]["auc"][0]
    M["Aj" + H + "Un"], M["Aj" + H + "UnLo"], M["Aj" + H + "UnHi"] = ["%.2f" % v for v in AJ[h]["auc_un"][:3]]
    M["Aj" + H + "Rec"] = "%.0f" % (100 * AJ[h]["rec_un"])
    M["Aj" + H + "Prec"] = "%.1f" % (100 * AJ[h]["prec_un"])
    M["Aj" + H + "Base"] = "%.2f" % (100 * AJ[h]["base_un"])
PB = json.load(open("results/jobidle2_placebo.json"))
M["PbPw"], M["PbRf"] = "%.2f" % PB["pw_idle"][0], "%.2f" % PB["rf_idle"][0]
gb = pd.DataFrame([json.loads(l) for l in open("results/graafe.jsonl")]).drop_duplicates(
    ["rack", "h", "var"], keep="last"
)
gb = gb[gb["busy"].notna()]
q = gb[(gb.h == 1) & (gb["var"] == "orig")]
M["GbN"] = str(len(q))
if len(q):
    M["GbNorm"], M["GbBit"], M["GbBusy"], M["GbBusyUn"], M["GbAll"] = [
        "%.2f" % q[k].median() for k in ("onset", "nojob", "busy", "busy_unshared", "all")
    ]
if len(q):
    _r = np.random.default_rng(0)
    for _m, _k in (("GbNormCI", "onset"), ("GbBitCI", "nojob"), ("GbBusyCI", "busy"), ("GbBusyUnCI", "busy_unshared")):
        _v = q[_k].dropna().values
        M[_m] = "[%.2f, %.2f]" % tuple(np.percentile(np.median(_r.choice(_v, (4000, len(_v))), 1), [2.5, 97.5]))
NW = json.load(open("results/jobidle2_noweek.json"))
M["NwN"] = str(NW["pw_idle"][3])
for k, K in (("pw", "Pw"), ("rf", "Rf")):
    M["Nw" + K + "All"], M["Nw" + K + "Idle"] = "%.2f" % NW[k + "_all"][0], "%.2f" % NW[k + "_idle"][0]
wc = json.load(open("results/withchk.json"))
for h, H in (("1", "One"), ("6", "Six")):
    for k, K in (("sensors", "S"), ("checks", "C"), ("both", "B")):
        M["Wc" + H + K] = "%.2f" % wc[h][k]
M["WcN"] = str(wc["1"]["n"])
M["WcRule"] = "%.0f" % (100 * wc["1"]["rule_rec"])
M["WcFpr"] = "%.1f" % (100 * wc["1"]["rule_fpr"])

# --- journal version: Lisa full test, four cells, attribution, alarms, Summit, replay, cases
_P = "results/"
_L = lambda f: json.load(open(_P + f))
_f2 = lambda v: "%.2f" % v
_ci = lambda v: "[%.2f, %.2f]" % tuple(v[1:3])
_k = lambda v: "{:,}".format(int(v)).replace(",", "{,}")
for _t, _n in (("oct", "A"), ("week", "B")):
    _x = _L(f"lisa_full_{_t}.json")
    for _a, _b in (("power", "Pw"), ("forest", "Rf"), ("z", "Zm"), ("pca", "Pc")):
        for _c, _d in (("all", "All"), ("jobless", "Idle"), ("jobless_unshared", "Iso")):
            _q9 = _x[_a + "_" + _c]["node"]
            M["Lf" + _n + _b + _d] = _f2(_q9[0])
            M["Lf" + _n + _b + _d + "CI"] = _ci(_q9)
    for _c, _d in (("all", "All"), ("normal_now", "Norm"), ("busy", "Busy"), ("busy_unshared", "BusyUn")):
        _q9 = _x["ahead_" + _c]["node"]
        M["Lf" + _n + "Ah" + _d] = _f2(_q9[0])
        M["Lf" + _n + "Ah" + _d + "CI"] = _ci(_q9)
_c4 = _L("cells.json")
for _a, _b in (("rf", "Rf"), ("pw", "Pw")):
    _m = _c4[_a]["mean"]
    M["Fc" + _b + "Auc"] = _f2(_m["auc"])
    M["Fc" + _b + "Share"] = "%.0f" % (100 * _m["c01"] / (_m["auc"] - 0.5))
    for _z, _y in (("00", "NN"), ("01", "NJ"), ("10", "JN"), ("11", "JJ")):
        M["FcW" + _y] = "%.0f" % (100 * _m["w" + _z]) if _m["w" + _z] >= 0.01 else "%.1f" % (100 * _m["w" + _z])
        M["Fc" + _b + _y] = _f2(_m["a" + _z])
        M["Fc" + _b + _y + "C"] = "%.3f" % _m["c" + _z] if _m["c" + _z] >= 0 else "$-$%.3f" % -_m["c" + _z]
_sn = _c4["rf"]["same_nodes"]
M["FcSnN"] = str(_sn["n"])
M["FcSnAll"], M["FcSnIdle"], M["FcSnIso"] = [_f2(_sn[z]) for z in ("all", "jobless", "iso")]
_at = _L("attr.json")
M["AtN"] = str(_at["nodes"])
for _a, _b in (("power", "Pw"), ("temperature", "Tm"), ("fan", "Fn"), ("voltage", "Vo")):
    M["AtL" + _b] = "%.3f" % _at["loss_" + _a][0]
    M["AtL" + _b + "CI"] = "[%.3f, %.3f]" % tuple(_at["loss_" + _a][1:3])
    M["AtO" + _b] = _f2(_at["only_" + _a][0])
_ap = _L("apfa.json")
for _a, _b in (("rf", "Rf"), ("pw", "Pw")):
    _x = _ap[_a]
    M["Ap" + _b + "All"], M["Ap" + _b + "Idle"], M["Ap" + _b + "Iso"] = [
        _f2(_x[z]["ap"]) for z in ("all", "jobless", "jobless_unshared")
    ]
    _y = _x["alarm"]
    M["Ap" + _b + "Fpr"] = "%.1f" % (100 * _y["fpr"])
    M["Ap" + _b + "Rec"] = "%.0f" % (100 * _y["recall"])
    M["Ap" + _b + "Prec"] = "%.0f" % (100 * _y["precision"])
    M["Ap" + _b + "Fa"] = _k(round(_y["fa_per_day_1000"], -1))
M["ApBAll"] = "%.1f" % (100 * _ap["rf"]["all"]["base"])
M["ApBIdle"], M["ApBIso"] = ["%.0f" % (100 * _ap["rf"][z]["base"]) for z in ("jobless", "jobless_unshared")]
_s = _L("summit_cc1.json")
_xf = _s["xid_first"]
M["SuEv"] = _k(_s["events"])
M["SuN"] = _k(_s["nodes"])
M["SuDays"] = str(_s["days_read"])
M["SuApp"] = "%.0f" % (100 * (_xf["31.0"] + _xf["13.0"]) / _s["events"])
M["SuHw"] = str(_s["hw_n"])
M["SuHwN"] = str(_s["hw_nodes"])
M["SuBusy"] = "%.0f" % (100 * _s["busy"])
M["SuFive"] = "%.0f" % (100 * _s["shared5"])
M["SuRef"] = "%.0f" % (100 * _s["ref_busy"])
M["SuJobs"] = _k(_s["jobs"])
M["SuTen"] = "%.0f" % (100 * _s["share_ge10"])
M["SuSc"] = _k(_s["any"]["gp_all"][3])
for _a, _b in (("any", "An"), ("hw", "Hw")):
    for _c, _d in (("gp_all", "All"), ("gp_busy", "Busy"), ("gp_job", "Job"), ("gt_job", "TJob")):
        M["Su" + _b + _d] = _f2(_s[_a][_c][0])
        M["Su" + _b + _d + "CI"] = _ci(_s[_a][_c])
_r = _L("replay_main.json")
M["ReNd"] = _k(round(_r["node_days"]))
M["ReEv"] = _k(_r["events"])
M["ReSh"] = _k(_r["shared"])
M["ReWk"] = str(_r["weeks"])
_rows = []
for _B, _bn in ((1, "One"), (5, "Five"), (10, "Ten"), (50, "Fifty")):
    for _a in "ABC":
        _x = _r[f"{_a}_{_B}"]
        M["Re" + _a + _bn + "T"] = str(_x.get("timely", 0))
        M["Re" + _a + _bn + "F"] = "%.1f" % _x["false_per_1000nd"][0]
        M["Re" + _a + _bn + "R"] = "%.2f" % (100 * _x["recall"][0])
        M["Re" + _a + _bn + "RCI"] = "[%.2f, %.2f]" % tuple(100 * v for v in _x["recall"][1:3])
        M["Re" + _a + _bn + "L"] = str(_x.get("late", 0))
        _z = _L("replay_chance_main.json")[f"{_a}_{_B}"]
        M["Re" + _a + _bn + "X"] = "%.1f" % _z["chance"]
        M["Re" + _a + _bn + "XCI"] = "%.0f to %.0f" % (_z["lo"], _z["hi"])
        M["Re" + _a + _bn + "P"] = "%.1f" % (100 * _x["precision"][0])
        M["Fx" + _a + _bn] = "%.1f" % _L("fixed_time.json")["main"][f"{_a}_{_B}"]["expected"]
    _x = _r[f"diff_C_A_{_B}"]
    M["ReD" + _bn] = ("%.2f" % (100 * _x[0] + 0.0)).replace("-", "$-$")
    M["ReD" + _bn + "CI"] = "[%s, %s]" % tuple(("%.2f" % (100 * v)).replace("-", "$-$") for v in _x[1:3])
    _rows.append((_B, _bn))
_nm = {"A": "Job history", "B": "Sensors", "C": "Both"}
open(OUT + "table_replay.tex", "w").write(
    "\\begin{table}[t]\\centering\\footnotesize\\caption{Alert replay on \\ReNd{} node-days and \\ReEv{} new events. The threshold is set on the previous four months for the validation target in the first column (false alerts per 1{,}000 node-days) and then frozen. False: the rate measured on the test data, in the same unit. Late: less than 30 minutes of warning. Isolated: events caught in time that start outside machine-wide slots. Days: days on which the events caught in time fall. Random: mean count for the same number of random alerts under the same rules. Same times: count expected when each alert keeps its time and only its node is drawn at random.}\\label{tab:replay}\n\\begin{tabular}{@{}l@{\\hspace{4pt}}lrrrrrrr@{}}\\toprule & & & & In & & & \\multicolumn{2}{c@{}}{By chance}\\\\ Target & Model & False & Late & time & Isolated & Days & Random & Same times\\\\\\midrule\n"
    + "\\midrule\n".join(
        "".join(
            "%s & %s & \\Re%s%sF & \\Re%s%sL & \\Re%s%sT & %d & %d & \\Re%s%sX & \\Fx%s%s\\\\\n"
            % (
                (str(_B) if _a == "A" else ""),
                _nm[_a],
                _a,
                _bn,
                _a,
                _bn,
                _a,
                _bn,
                round(_r[f"{_a}_{_B}"]["recall_iso"][0] * (_r["events"] - _r["shared"])),
                _dy.get(f"main_{_a}_{_B}", {}).get("days", 0),
                _a,
                _bn,
                _a,
                _bn,
            )
            for _a in "ABC"
        )
        for _B, _bn in _rows
    )
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
_rc = [v["B"][0] for k, v in _L("replay_check.json")["split"].items() if k.endswith("lead0-3_iso")]
M["RcMin"], M["RcMax"] = _f2(min(_rc)), _f2(max(_rc))
M["ReNs"] = str(len(_L("replay_cols.json")))
M["LfFeat"] = str(_L("lisa_full_oct.json")["features"])
M["RqFive"] = _f2(_L("rollmain_r5.json")["rf_idle"][0])
_cs = _L("cases.json")
for _x, _b in zip(_cs, ("A", "B", "C")):
    M["Cs" + _b + "N"] = str(_x["nodes"])
    M["Cs" + _b + "H"] = "%.0f" % _x["median_h"]
    M["Cs" + _b + "P"] = "%.2f" % _x["power_vs_busy"]
    M["Cs" + _b + "J"] = "%.0f" % (100 * _x["had_job_after"])
M = {k: ("0.00" if v == "-0.00" else v) for k, v in M.items()}
import re as _re

# --- seventh review (plans SR21 to SR24)
_pw = _L("pair_weights.json")
M["PwNJ"] = "%.1f" % (100 * _c4["rf"]["mean"]["w01"])
M["PwShare"] = "%.1f" % (100 * _L("cells_ci.json")["ratio"][0])
M["PwPairs"] = "%.1f" % (_pw["pairs"] / 1e9)
M["PwPoolNJ"] = "%.1f" % (100 * _pw["pooled_weight_nojob_job"][0])
M["PwPoolShare"] = "%.1f" % (100 * _pw["pooled_share"][0])
M["PwPoolAuc"], M["PwPoolSame"] = _f2(_pw["pooled_auc"][0]), _f2(_pw["pooled_auc_same"][0])
M["PwDrop"], M["PwDropCI"] = _f2(_pw["median_drop"][0]), _ci(_pw["median_drop"])
assert _pw["median_drop"][1] > 0
_un = _L("unscored.json")
M["UnHiA"], M["UnLoA"] = _f2(_un["high"]["mean_auc"]), _f2(_un["low"]["mean_auc"])
_sa = _L("same_status_all.json")
for _a, _b in (("pw", "Pw"), ("rf", "Rf"), ("gb", "Gb"), ("lr", "Lr"), ("zm", "Zm"), ("pc", "Pc")):
    M["Sa" + _b], M["Sa" + _b + "CI"] = _f2(_sa[_a][0]), _ci(_sa[_a])
assert _sa["nodes"] == 846 and M["SaRf"] == M["SsMed"]
M["SaRfCI"] = M["SsMedCI"]  # one interval for one number; the two runs differ only in the random draws
_ld = _L("lisa_full_oct_down.json")
M["LkDownAll"], M["LkDownIdle"] = _f2(_ld["forest_all"]["node"][0]), _f2(_ld["forest_jobless"]["node"][0])
_lo = _L("lisa_labels.json")
M["LkEv"] = str(_lo["waits_over_seven_days"])
_mv = {
    s: max(
        abs(_L(f"lisa_full_{s}.json")[k]["node"][0] - _L(f"lisa_full_{s}_first.json")[k]["node"][0])
        for k in ("forest_all", "forest_jobless", "power_all", "power_jobless")
    )
    for s in ("oct", "week")
}
M["LkMaxOct"], M["LkMax"] = "%.3f" % _mv["oct"], "%.2f" % _mv["week"]
assert _mv["oct"] < 0.005
_g5 = _rg["graph_5"]
M["RgFiveT"], M["RgFiveX"] = str(_g5["timely"]), "%.1f" % _g5["chance"]
M["RgFiveW"], M["RgFiveF"] = str(_g5["machine_wide"]), "%.1f" % _g5["false1000"]
_pa, _ps = _cr["march_august"], _cr["september"]
M["PaAllP"] = "%.1f" % (100 * _pa["timely"] / _pa["events"])
M["PsAllP"] = "%.1f" % (100 * _ps["timely"] / _ps["events"])
M["PsIsoP"] = "%.0f" % (100 * _ps["timely_isolated"] / _ps["isolated"])
_am = pd.read_parquet("results/alerts_main.parquet")
_am = _am[(_am.set == "B") & (_am.bud == 5)]
_ad = pd.to_datetime((_am.t + json.load(open("results/occ.json"))["t0"]) * 900, unit="s")
for _n, _a, _b in (("A", "2022-03-01", "2022-09-01"), ("S", "2022-09-01", "2022-10-01")):
    _q = _am[(_ad >= _a) & (_ad < _b)]
    M["Pb" + _n], M["Pb" + _n + "T"] = str(len(_q)), str(int((_q.kind == "timely").sum()))
M["PbST"] = {"0": "none"}.get(M["PbST"], M["PbST"])
_wk7 = _L("antic_week_ci.json")
M["AwN"], M["AwOnCI"], M["AwUnCI"] = str(_wk7["weeks"]), _ci(_wk7["onset_1"]), _ci(_wk7["onset_unshared_1"])
assert _wk7["racks"] == 49
_lv7 = _L("replay_live.json")
for _m, _n in (("prev_past", "Lv"), ("prev_none", "Ln"), ("all_none", "La")):
    _x = _lv7[_m]
    M.update(
        {
            _n + "Wk": str(_x["weeks"]),
            _n + "Ev": "{:,}".format(_x["events"]).replace(",", "{,}"),
            _n + "X": "%.1f" % _x["B_5"]["chance"],
            _n + "F": "%.1f" % _x["B_5"]["false"],
            _n + "XF": "%.0f" % _x["B_50"]["chance"],
        }
    )
    for _s in "ABC":
        M[_n + _s], M[_n + _s + "F"] = str(_x[f"{_s}_5"]["timely"]), str(_x[f"{_s}_50"]["timely"])
    assert all(_x[f"diff_{b}"][1] < 0 < _x[f"diff_{b}"][2] for b in (5, 50)), _m
M = {k: (_re.sub(r"(?<![\w$])-(?=0\.\d)", "$-$", v) if k.startswith(("AtL", "JdOne")) else v) for k, v in M.items()}
open(OUT + "numbers.tex", "w").write(
    "% generated by pilot/results.py\n" + "".join("\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in M.items())
)
T.insert(1, T0)
_aw = _L("antic_week_ci.json")
f = lambda a: "%.2f [%.2f, %.2f]" % a[:3]
t = (
    "\\begin{table}[t]\\centering\\caption{Detection on the last 20\\%% of each node (%d nodes with anomalies in the test part). Median per-node AUC with 95\\%% bootstrap interval; episode and first-sample recall at a 1\\%% false-positive budget set on test normals.}\\label{tab:main}\\footnotesize\\setlength{\\tabcolsep}{2pt}\\begin{tabular}{lccc}\\toprule Score & AUC & Episode & First\\\\\\midrule\n"
    % T[0][4]
)
pc = lambda v: "--" if v != v else "%.0f\\%%" % v
t += (
    "".join("%s & %s & %s & %s\\\\\n" % (x[0], f(x[1:4]), pc(x[5]), pc(x[6])) for x in T)
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
t += (
    "\\begin{table}[t]\\centering\\caption{Prediction with all sensors: median per-rack AUC over %d racks. First line: 95\\%% interval from resampling racks; second line: from resampling the test weeks for all racks at once.}\\label{tab:ant}\\footnotesize\\setlength{\\tabcolsep}{2pt}\\begin{tabular}{lccc}\\toprule & 1 h & 6 h & 24 h\\\\\\midrule\n"
    % S[1]["all"][3]
)
t += (
    "".join(
        nm + " & " + " & ".join(f(S[h][k]) for h in (1, 6, 24)) + "\\\\\n & " + " & ".join("\\quad[%.2f, %.2f]" % tuple(_aw[f"{k}_{h}"][1:]) for h in (1, 6, 24)) + "\\\\\n"
        for k, nm in (
            ("all", "All samples"),
            ("last", "Last state only"),
            ("onset", "Currently normal"),
            ("onset_unshared", "+ no shared events"),
        )
    )
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
NM = dict(orig="Row index", noval="No current state", aligned="Same input time")
open(OUT + "table_gnn.tex", "w").write(
    "\\begin{table}[t]\\centering\\caption{Reimplementation of the released GRAAFE rack model on %s racks: median per-rack AUC. \\emph{Normal} keeps samples whose node is currently normal; \\emph{Isolated} also drops positives that lead to a shared event. The last-state score uses the current label only.}\\label{tab:gnn}\\small\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{llcccc}\\toprule & Variant & All & Last state & Normal & Isolated\\\\\\midrule\n"
    % M["GfN"]
    + "".join("%d h & %s & %s\\\\\n" % (h, NM[v], " & ".join("%.2f" % z for z in q)) for h, v, *q in GF)
    + "\\bottomrule\\end{tabular}\\end{table}\n"
)
open(OUT + "table.tex", "w").write(t)
json.dump(
    dict(
        M=M,
        detection=T,
        antic=S,
        ruad=R,
        events=[dict(start=str(loc(a)), idle_before=b, hours=c) for a, b, c in zip(ev, pre, hrs)],
        windows=[dict(start=str(loc(a)), max_flagged=b) for a, b in zip(pl, mb)],
    ),
    open("results/results.json", "w"),
    indent=1,
    default=float,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates

# Springer artwork rules: Arial or Helvetica (here Liberation Sans, the free font with the same widths), 8 to 12 pt, embedded fonts, 129 mm wide
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
F, ax = plt.subplots(1, 2, figsize=(5.08, 2.1), sharey=True)
for a, d, p in zip(ax, ("2021-06-29", "2021-09-28"), "ab"):
    s = int(pd.Timestamp(d, tz="Europe/Rome").timestamp())
    x = g.loc[s : s + 86399]
    h = (x.index - s) / 3600
    a.plot(h, 100 * x.idle, color="#8a8a8a", lw=1.4, label="Idle")
    a.plot(h, 100 * x.bad, color="#1f6fd1", lw=1.6, label="Labelled anomalous")
    a.set_title(f"{p}  {d}", fontsize=8, loc="left")
    a.set_xticks([0, 6, 12, 18, 24])
    a.set_xlabel("Local hour")
ax[0].set_ylabel("Nodes (%)")
ax[0].set_ylim(-3, 118)
F.legend(
    *ax[0].get_legend_handles_labels(),
    frameon=False,
    fontsize=8,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.55, -0.04),
)
F.tight_layout(rect=(0, 0.07, 1, 1))
F.savefig(OUT + "fig_windows.pdf")
F.savefig(OUT + "fig_windows.png", dpi=200)
F, a = plt.subplots(figsize=(5.08, 1.35))
dt = lambda L: [loc(t).tz_localize(None) for t in L]
rows = [
    ("Idle window, not labelled", [t for t, x in zip(pl, mb) if x < 0.5], "#c2571a"),
    ("Idle window, labelled", [t for t, x in zip(pl, mb) if x >= 0.5], "#1f6fd1"),
    ("Labelled event, machine loaded", [t for t, x in zip(ev, pre) if x < 0.5], "#6b6b6b"),
]
for i, (nm, L, c) in enumerate(rows):
    a.plot(dt(L), [i] * len(L), "o", ms=5, color=c)
a.set_yticks(range(3), [x[0] for x in rows])
a.set_ylim(-0.5, 2.5)
a.grid(axis="x", lw=0.4, color="#dddddd")
a.set_axisbelow(True)
a.xaxis.set_major_locator(mdates.MonthLocator([1, 7]))
a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
F.tight_layout()
F.savefig(OUT + "fig_timeline.pdf")
F, ax = plt.subplots(1, 2, figsize=(5.08, 2.4))
_cc = json.load(open("results/replay_chance_main.json"))
for a, iso in zip(ax, (0, 1)):
    for _s, l, c, k in (
        ("A", "Job history", "#c2571a", "s"),
        ("B", "Sensors", "#1f6fd1", "o"),
        ("C", "Both", "#444444", "^"),
    ):
        d = [_cu[f"{_s}_{b}_frozen"] for b in (1, 2, 5, 10, 20, 50, 100)]
        x = [z["false"][0] for z in d]
        y = [z["timely"] - iso * z["shared"] for z in d]
        a.plot(x, y, "-", marker=k, ms=3.6, lw=1.2, color=c, label=l)
    a.plot(
        [_rn[f"B_{b}"]["false_per_1000nd"][0] for b in (1, 5, 10, 50)],
        [
            _eg[f"B_{b}"]["isolated" if iso else "all"]["chance"] if iso else _cc[f"B_{b}"]["chance"]
            for b in (1, 5, 10, 50)
        ],
        "--",
        lw=1,
        color="#9a9a9a",
        label="Random alerts",
    )
    a.set_xscale("log")
    a.set_xlim(1.5, 130)
    a.set_xticks([2, 10, 50, 100], ["2", "10", "50", "100"])
    a.minorticks_off()
    a.set_title("b  Isolated events only" if iso else "a  All events", fontsize=8, loc="left")
    a.set_xlabel("Measured false alerts")
    a.set_ylim(-2, 82 if not iso else 25)
ax[0].set_ylabel("Events caught in time")
F.legend(
    *ax[0].get_legend_handles_labels(),
    frameon=False,
    fontsize=8,
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.52, -0.03),
    columnspacing=0.8,
    handlelength=1.6,
)
F.tight_layout(rect=(0, 0.07, 1, 1))
F.savefig(OUT + "fig_cost.pdf")
F.savefig(OUT + "fig_cost.png", dpi=200)
print(json.dumps(M, indent=0))
print(open(OUT + "table.tex").read())
