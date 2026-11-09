"""figure: static vs dynamic-UT held-out coverage per method."""
import sys

sys.path.insert(0, "..")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
stat = pd.read_csv("../ablation_study/results/holdout_test_summary.csv").set_index("algo")
dyn = pd.read_csv("results/holdout_test_summary.csv").set_index("algo")
order = ["gadc", "gat-maddpg", "maddpg"]
labels = {
    "gadc": "GADC",
    "gat-maddpg": "GAT-MADDPG",
    "maddpg": "MADDPG\n(no GAT)",
}
x = np.arange(len(order))
w = 0.38
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.bar(
    x - w / 2,
    [stat.loc[a, "served"] for a in order],
    w,
    yerr=[stat.loc[a, "served_sd"] for a in order],
    capsize=4,
    label="Static UTs",
    color="tab:blue",
)
ax.bar(
    x + w / 2,
    [dyn.loc[a, "served"] for a in order],
    w,
    yerr=[dyn.loc[a, "served_sd"] for a in order],
    capsize=4,
    label="Dynamic UTs (moving)",
    color="tab:orange",
)
for i, a in enumerate(order):
    s, d = stat.loc[a, "served"], dyn.loc[a, "served"]
    ax.text(i + w / 2, d + 1.5, f"{(d/s-1)*100:+.1f}%", ha="center", fontsize=8, color="dimgray")
ax.set_xticks(x)
ax.set_xticklabels([labels[a] for a in order])
ax.set_ylabel("Served UTs @ held-out greedy test (/120)")
ax.set_title("Static and mobility-trained policies")
ax.legend()
ax.grid(alpha=0.3, axis="y")
reference = float(stat.loc["ES", "served"])
ax.axhline(reference, ls=":", color="gray", alpha=0.6)
ax.text(
    0.02,
    reference + 1.5,
    "Static sampled-search ref.",
    transform=ax.get_yaxis_transform(),
    fontsize=9,
    color="0.35",
)
ax.set_ylim(0, 120)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(f"fig_dynamic_ut.{ext}", dpi=150, bbox_inches="tight")
print("saved fig_dynamic_ut.png/.pdf")
print("static vs dynamic served:")
for a in order:
    print(
        f'  {a:11s} {stat.loc[a,"served"]:.1f} -> {dyn.loc[a,"served"]:.1f} ({(dyn.loc[a,"served"]/stat.loc[a,"served"]-1)*100:+.1f}%)'
    )
