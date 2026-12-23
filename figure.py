import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stats import per_curve
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
PAIRS = [("assumed_inverse", "keep6", "Inverse,\nassumed capacity"), ("tear_released", "tear_keep6", "TeAR,\n3 trainings each"), ("oracle_capacity", "oracle_keep6", "Inverse,\ntrue capacity")]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
for x, (title, cv) in zip(ax, (("Eight new capacity curves", range(8, 16)), ("The paper's eight capacity curves", range(8)))):
    for i, p in enumerate(PAIRS):
        for d, m, c, name in ((-.2, p[0], "#8a8f98", "Each axis cut at its limit (released)"), (.2, p[1], "#1f5fa8", "All six axes scaled together")):
            v = per_curve(m, cv)
            x.bar(i + d, v.mean(), .37, color=c, label=name if not i else None)
            x.scatter([i + d + (k - 3.5) * .035 for k in range(8)], v, s=6, color="#222", zorder=3, linewidths=0)
            x.text(i + d, 102, f"{v.mean():.0f}%", ha="center", fontsize=9, color="#222")
    b = per_curve("base", cv).mean()
    x.axhline(b, color="#222", lw=1, ls=(0, (4, 3)), zorder=2, label="No correction (mean)")
    x.set_title(title, fontsize=10, pad=14); x.set_xticks(range(3), [p[2] for p in PAIRS]); x.set_ylim(0, 100); x.set_yticks(range(0, 101, 25)); x.tick_params(axis="x", length=0)
ax[0].set_ylabel("Success rate (%)")
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncols=3, fontsize=8.8, handlelength=1.6, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig("figure.png", dpi=300)
