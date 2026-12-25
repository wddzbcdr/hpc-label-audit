# 30 blinded event sheets for human judgement. Key goes to eye_key.json and must not be shown to the judge before they answer.
import tarfile, io, json, glob, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update(
    {"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False, "font.size": 11, "pdf.fonttype": 42}
)
J = json.load(open("work/occ.json"))
t0, T = J["t0"], J["T"]
gap = np.load("work/gapr5.npy")
O = np.load("work/occ.npy")
A = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("work/months/*.parquet"))]).sort_values(["node", "ts"])
A = A[A.node != 388]
A["ep"] = ((A.node != A.node.shift()) | (A.ts - A.ts.shift() > 6 * 3600)).cumsum()
e = (
    A.groupby("ep")
    .agg(
        node=("node", "first"),
        s=("ts", "first"),
        t=("ts", "last"),
        sh=("shared", "first"),
        dr0=("dr", "first"),
        dr=("dr", "max"),
        hw=("hw", "max"),
    )
    .reset_index(drop=True)
)
e["h"] = (e.t - e.s) / 3600 + 0.25
k = e.s.values // 900 - t0
ok = (e.h >= 1) & (k > 96) & (k < T - 200)
e = e[ok]
k = k[ok]
e = e[~gap[k]]
r = np.random.default_rng(20261225)
e = e.iloc[r.permutation(len(e))].drop_duplicates("node")
p = pd.concat([e[~e.sh.astype(bool)].head(24), e[e.sh.astype(bool)].head(6)])
p = p.iloc[r.permutation(len(p))].reset_index(drop=True)
p.index += 1
print("pool", len(e), p.h.describe().round(1).to_dict())
B = np.unpackbits(O, axis=1)[:, :T].astype(bool)
act = B.any(1)
busy = B[act].mean(0) * 100
want = set(p.node)
R = {}
C = [
    "total_power_avg",
    "p0_power_avg",
    "p1_power_avg",
    "gpu0_core_temp_avg",
    "gpu1_core_temp_avg",
    "gpu3_core_temp_avg",
    "gpu4_core_temp_avg",
    "ambient_avg",
    "fan0_0_avg",
    "value",
    "timestamp",
]
IX = json.load(open("work/tarindex.json"))  # node: [tar, member, offset, size]


def get(n):
    f, _, o, z = IX[str(n)]
    with open(f, "rb") as h:
        h.seek(o)
        return n, pd.read_parquet(io.BytesIO(h.read(z)), columns=C)


from concurrent.futures import ThreadPoolExecutor

R = dict(ThreadPoolExecutor(4).map(get, want))
W = (pd.Timedelta("24h"), pd.Timedelta("36h"))
with PdfPages("results/eye_events.pdf") as pdf:
    for i, x in p.iterrows():
        d = R[x.node].copy()
        d.index = pd.to_datetime(d.timestamp, utc=True).dt.tz_localize(None)
        s = pd.Timestamp(x.s, unit="s")
        d = d.loc[s - W[0] : s + W[1]]
        ix = pd.date_range((s - W[0]).ceil("15min"), s + W[1], freq="15min")
        d = d[~d.index.duplicated()].reindex(ix)
        near = A[(A.ts >= x.s - 3600) & (A.ts <= x.s + 3600)].node.nunique()
        q = ((ix.astype("datetime64[s]").astype("int64") // 900) - t0).values
        h = (ix - s).total_seconds() / 3600
        fig, ax = plt.subplots(4, 1, figsize=(7, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 2, 1, 1.2]})
        a = ax[0]
        a.plot(h, d.total_power_avg, color="#2a78d6", lw=2, label="整机")
        a.plot(h, d.p0_power_avg + d.p1_power_avg, color="#eb6834", lw=2, label="两颗 CPU")
        a.set_ylabel("功率 (W)")
        a.legend(ncol=2, frameon=False, loc="upper right", fontsize=10)
        a.set_ylim(0, max(1000, np.nanmax(np.r_[d.total_power_avg.values, 0]) * 1.25))
        a = ax[1]
        a.plot(h, d[[c for c in C if "core_temp" in c]].max(axis=1), color="#2a78d6", lw=2, label="最热的 GPU")
        a.plot(h, d.ambient_avg, color="#1baf7a", lw=2, label="进风")
        a.set_ylabel("温度 (°C)")
        a.set_ylim(0, 95)
        a.legend(ncol=2, frameon=False, loc="upper right", fontsize=10)
        a = ax[2]
        a.set_yticks([1, 0])
        a.set_yticklabels(["有作业", "标为异常"])
        a.set_ylim(-0.6, 1.6)
        lab = (d.value.astype(float) > 0).values
        oc = B[x.node, q]
        a.fill_between(h, 0.7, 1.3, where=oc, step="mid", color="#2a78d6", lw=0)
        a.fill_between(h, -0.3, 0.3, where=lab, step="mid", color="#4a3aa7", lw=0)
        a = ax[3]
        a.plot(h, busy[q], color="#52514e", lw=2)
        a.set_ylim(0, 105)
        a.set_ylabel("全机有作业\n的节点 (%)")
        a.set_xlabel("距离异常开始的小时数")
        for a in ax:
            a.axvline(0, color="#0b0b0b", lw=1, ls="--")
            a.grid(axis="y", color="#e6e5e1", lw=0.7)
            [a.spines[z].set_visible(False) for z in ("top", "right")]
            a.set_xlim(-24, 36)
            a.set_xticks(range(-24, 37, 12))
        loc = s.tz_localize("UTC").tz_convert("Europe/Rome")
        fig.suptitle(f"事件 {i}", x=0.02, ha="left", fontsize=18)
        fig.text(
            0.02,
            0.925,
            f"开始：周{'一二三四五六日'[loc.weekday()]} {loc:%H:%M}（意大利时间）。异常标记持续 {x.h:.1f} 小时。\n前后一小时内，有标签的 {A.node.nunique()} 个节点里有 {near} 个被标为异常。曲线断开表示没有读数。",
            fontsize=11,
            va="center",
        )
        fig.text(
            0.02,
            0.012,
            "A 计划内操作（维护、升级、测试、主动停用）    B 这个节点自己的故障\nC 节点以外的突发问题（调度、网络、供电、冷却）    D 看不出来\n把握：1 猜的，2 比较有把握，3 很确定。例：1A2",
            fontsize=10.5,
            va="bottom",
            linespacing=1.5,
        )
        fig.subplots_adjust(top=0.885, left=0.15, right=0.97, bottom=0.135, hspace=0.15)
        pdf.savefig(fig)
        if i in (1, 2, 3, 4):
            fig.savefig(f"work/eye{i}.png", dpi=60)
        plt.close(fig)
p["node"] = p.node.astype(int)
json.dump(json.loads(p.to_json(orient="index")), open("results/eye_key.json", "w"), indent=1)
print("missing power share", [round(float(R[n].total_power_avg.isna().mean()), 2) for n in list(want)[:5]])
