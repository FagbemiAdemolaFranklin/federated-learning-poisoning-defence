import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6, "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
GRID = "#e7e7e7"
d = json.load(open("results/parsed.json"))
df = pd.read_csv("results/defence_results_rebuilt.csv")
FED = "FedAvg (no defence)"
RULES = [FED, "trimmed mean (b=3)", "median", "norm clipping", "Krum (f=3)"]
LABEL = {FED: "plain average", "trimmed mean (b=3)": "trimmed mean (b=3)", "median": "median",
         "norm clipping": "norm clipping", "Krum (f=3)": "Krum (f=3)"}
STYLE = {  # categorical slots 1-4 (validated), plain average in neutral ink
    FED:                  dict(color="#191919", ls="--", marker="x", ms=4.5, lw=1.3),
    "trimmed mean (b=3)": dict(color="#257de0", ls="-",  marker="o", ms=3.8, lw=1.3),
    "median":             dict(color="#f47230", ls="-",  marker="s", ms=3.6, lw=1.3),
    "norm clipping":      dict(color="#00b894", ls="-",  marker="^", ms=4.2, lw=1.3),
    "Krum (f=3)":         dict(color="#f2a600", ls="-",  marker="D", ms=3.4, lw=1.3, mec="#191919", mew=0.4),
}
ATT = ["label shift", "sign flip (-1)", "sign flip (-5)"]
ATT_TITLE = {"label shift": "(a) label shift", "sign flip (-1)": "(b) sign flip (-1)", "sign flip (-5)": "(c) sign flip (-5)"}
KS = [0, 1, 2, 3, 4, 5, 6]

def vals(name, attack, k):
    attack = "none" if k == 0 else attack
    return df[(df.defence == name) & (df.attack == attack) & (df.k == k)].acc.values

baseline = vals(FED, "none", 0).mean()

# ---------------- Figure: convergence of honest FedAvg ----------------
fl = np.array(d["fl"]); cen = np.array(d["central"])
fig, ax = plt.subplots(figsize=(3.45, 2.0))
ax.plot(fl[:, 0], fl[:, 2], color="#257de0", marker="o", ms=2.8, lw=1.3)
ax.axhline(cen[-1, 2], color="#666666", ls=":", lw=1)
ax.text(1.2, cen[-1, 2] + 0.18, f"centralised, 40 epochs: {cen[-1, 2]:.2f}%", color="#666666", fontsize=6.5, va="bottom")
ax.annotate(f"{fl[-1, 2]:.2f}%", (fl[-1, 0], fl[-1, 2]), textcoords="offset points", xytext=(-2, -9), ha="right", fontsize=6.5, color="#191919")
ax.set_xlabel("communication round")
ax.set_ylabel("test accuracy (%)")
ax.set_xlim(0.5, 20.5); ax.set_xticks([1, 5, 10, 15, 20])
ax.set_ylim(92, 98.8)
ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(pad=0.4)
fig.savefig("report/figs/fig_convergence.pdf"); fig.savefig("report/figs/fig_convergence.png", dpi=200)
plt.close(fig)

# ---------------- Figure: defences vs number of attackers ----------------
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.65), sharey=True)
for ax, attack in zip(axes, ATT):
    ax.axhline(baseline - 2, color="#9c9c9c", ls=":", lw=0.9)
    ax.axhline(baseline - 5, color="#9c9c9c", ls="-.", lw=0.9)
    for name in RULES:
        m = [vals(name, attack, k).mean() for k in KS]
        ax.plot(KS, m, label=LABEL[name], clip_on=False, **STYLE[name])
    ax.set_title(ATT_TITLE[attack], loc="left", fontsize=7.8)
    ax.set_xlabel("malicious clients $k$ (of 10)")
    ax.set_xticks(KS); ax.set_ylim(0, 100); ax.set_xlim(-0.2, 6.2)
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("final test accuracy (%)")
handles = [Line2D([0], [0], label=LABEL[n], **{k: v for k, v in STYLE[n].items()}) for n in RULES]
handles += [Line2D([0], [0], color="#9c9c9c", ls=":", lw=0.9, label="honest $-$ 2 points"),
            Line2D([0], [0], color="#9c9c9c", ls="-.", lw=0.9, label="honest $-$ 5 points")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handlelength=2.4, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0.01, 0.16, 1, 1), pad=0.4, w_pad=0.8)
fig.savefig("report/figs/fig_defences.pdf"); fig.savefig("report/figs/fig_defences.png", dpi=200)
plt.close(fig)
print("figures written; baseline", round(baseline, 2))
