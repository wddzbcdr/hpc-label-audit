import pandas as pd, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md

w = pd.read_parquet("work/quality2.parquet")
w = w[(w.n >= 500) & (w.ev >= 100)].copy()
w["d"] = pd.to_datetime((w.week * 7 - 3) * 86400, unit="s")
w = w.set_index("d")[["share", "hi"]].resample("7D").mean()
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
F, A = plt.subplots(2, 1, figsize=(3.5, 2.5), sharex=True)
for a, c, t in (
    (A[0], "share", "Nodes in jobs absent from the table (%)"),
    (A[1], "hi", "Unallocated normal samples with high power (%)"),
):
    a.fill_between(w.index, 0, 100 * w[c], color="#1f6fd1", alpha=0.15, lw=0)
    a.plot(w.index, 100 * w[c], color="#1f6fd1", lw=1.4)
    a.set_ylim(0, 100)
    a.set_yticks([0, 50, 100])
    a.set_title(t, fontsize=7.5, loc="left", color="#222222")
    a.grid(axis="y", lw=0.4, color="#dddddd")
    a.set_axisbelow(True)
A[0].axhline(5, color="#666666", lw=0.7, ls=(0, (3, 2)))
A[0].annotate("5% limit", (w.index[2], 5), xytext=(0, 3), textcoords="offset points", fontsize=6.5, color="#444444")
A[1].xaxis.set_major_locator(md.MonthLocator([1, 7]))
A[1].xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
F.tight_layout(h_pad=0.8)
F.savefig("paper/fig_jobs.pdf")
F.savefig("work/fig_jobs.png", dpi=170)
