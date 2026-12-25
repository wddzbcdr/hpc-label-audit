# Figure: median AUC as each easy cue is removed. Values from numbers.tex and lisa_full_oct.json.
import re, json, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = ""
N = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\n", open(P + "paper/numbers.tex").read()))
L = json.load(open(P + "results/lisa_full_oct.json"))
ci = lambda k: tuple(float(x) for x in re.findall(r"[\d.]+", N[k]))
m = lambda k: (float(N[k]), *(ci(k + "CI") if k + "CI" in N else (None, None)))
l = lambda k: tuple(L[k]["node"])
A = [
    (
        "a  Marconi100: detection",
        ["All", "No job", "No job,\nisolated"],
        {
            "Random forest": [m("RqRfAll"), m("RqRfIdle"), m("RqRfIso")],
            "Low power": [m("RqPwAll"), m("RqPwIdle"), m("RqPwIso")],
        },
    ),
    (
        "b  Lisa: detection",
        ["All", "No job", "No job,\nisolated"],
        {
            "Random forest": [l("forest_all"), l("forest_jobless"), l("forest_jobless_unshared")],
            "Low power": [l("power_all"), l("power_jobless"), l("power_jobless_unshared")],
        },
    ),
    (
        "c  Marconi100: 1 h ahead",
        ["All", "Now\nnormal", "In a\njob"],
        {
            "Sensor model": [m("FullAll"), m("FullOnset"), m("AjOneAll")],
            "GRAAFE rerun": [m("GfOneOAll"), m("GbNorm"), m("GbBusy")],
        },
    ),
]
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
F, X = plt.subplots(1, 3, figsize=(5.08, 2.5), sharey=True)
for a, (t, x, S) in zip(X, A):
    a.axhline(0.5, color="#666666", lw=0.7, ls=(0, (3, 2)))
    for j, ((n, v), c, k) in enumerate(zip(S.items(), ("#2a78d6", "#c2570c"), "os")):
        q = [i + (j - 0.5) * 0.16 for i in range(3)]
        a.plot(q, [u[0] for u in v], color=c, lw=1.2, marker=k, ms=5, mec="white", mew=0.8, label=n, zorder=3)
        for i, u in zip(q, v):
            if u[1] is not None:
                a.plot([i, i], u[1:], color=c, lw=1, alpha=0.6, zorder=2)
    a.set_xticks(range(3))
    a.set_xticklabels(x, fontsize=8)
    a.set_xlim(-0.4, 2.4)
    a.set_ylim(0.4, 1.2)
    a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a.set_title(t, fontsize=8, loc="left")
    a.grid(axis="y", lw=0.4, color="#dddddd")
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=8, loc="upper right", handlelength=1.5, borderaxespad=0)
X[0].set_ylabel("Median AUC")
X[0].annotate("chance", (-0.36, 0.5), xytext=(0, -10), textcoords="offset points", fontsize=8, color="#444444")
F.tight_layout(w_pad=1)
F.savefig(P + "paper/fig_steps.pdf")
