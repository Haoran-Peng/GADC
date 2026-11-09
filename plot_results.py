"""Plot the ideal-simulator results."""
from pathlib import Path
import glob

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
ABL = ROOT / "ablation_study" / "results"
REPLAY_RESULTS = ROOT / "replay_sampling" / "heldout.csv"


STYLE = {
    "gadc": ("GADC", "tab:blue", "-o"),
    "gat-maddpg": ("GAT-MADDPG", "tab:orange", "-s"),
    "maddpg": ("MADDPG", "tab:red", "-D"),
    "ES": ("ES", "0.35", "--x"),
}


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"saved {FIG / (name + '.pdf')}")


def smooth(series, window):
    return series.rolling(window, min_periods=max(5, window // 10)).mean()


def render_scalability():
    data = pd.read_csv(ABL / "scalability_summary.csv")
    order = ["gadc", "gat-maddpg", "maddpg", "ES"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True)
    for algo in order:
        d = data[data["algo"] == algo].sort_values("n_uavs")
        if d.empty:
            continue
        label, color, marker = STYLE[algo]
        ax[0].errorbar(
            d["n_uavs"],
            d["served"],
            yerr=d["served_sd"],
            fmt=marker,
            color=color,
            lw=1.7,
            ms=4.8,
            capsize=2.8,
            label=label,
        )
        ax[1].errorbar(
            d["n_uavs"],
            d["lifetime"],
            yerr=d["lifetime_sd"],
            fmt=marker,
            color=color,
            lw=1.7,
            ms=4.8,
            capsize=2.8,
            label=label,
        )
    ax[0].axhline(120, color="0.25", ls=":", lw=1)
    ax[0].set_title("(a) Service coverage")
    ax[0].set_xlabel("Number of UAVs")
    ax[0].set_ylabel("Served UTs")
    ax[0].set_ylim(40, 124)
    ax[1].set_title("(b) Network lifetime")
    ax[1].set_xlabel("Number of UAVs")
    ax[1].set_ylabel("Normalized lifetime")
    ax[1].set_ylim(0.82, 1.03)
    for a in ax:
        a.grid(True, alpha=0.28)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=True
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig_latest_scalability")


def render_replay():
    uniform = pd.read_csv(ABL / "holdout_test_summary.csv")
    per = pd.read_csv(REPLAY_RESULTS)
    rows = []
    for algo in ("gadc", "gat-maddpg"):
        u = uniform[uniform["algo"] == algo].iloc[0]
        rows.append(
            {
                "algo": algo,
                "sampler": "Uniform",
                "served": u["served"],
                "served_sd": u["served_sd"],
                "lifetime": u["lifetime"],
                "lifetime_sd": u["lifetime_sd"],
            }
        )
        p = per[per["algo"] == algo]
        rows.append(
            {
                "algo": algo,
                "sampler": "PER",
                "served": p["served"].mean(),
                "served_sd": p["served"].std(ddof=1),
                "lifetime": p["lifetime"].mean(),
                "lifetime_sd": p["lifetime"].std(ddof=1),
            }
        )
    d = pd.DataFrame(rows)

    fig, ax = plt.subplots(1, 2, figsize=(7.05, 2.95))
    algos = ["gadc", "gat-maddpg"]
    x = np.arange(len(algos))
    width = 0.34
    colors = {"Uniform": "tab:blue", "PER": "lightskyblue"}
    for sampler, offset in (("Uniform", -width / 2), ("PER", width / 2)):
        vals, err, life, life_err = [], [], [], []
        for algo in algos:
            r = d[(d["algo"] == algo) & (d["sampler"] == sampler)].iloc[0]
            vals.append(r["served"])
            err.append(r["served_sd"])
            life.append(r["lifetime"])
            life_err.append(r["lifetime_sd"])
        ax[0].bar(
            x + offset, vals, yerr=err, color=colors[sampler], capsize=3, width=width, label=sampler
        )
        ax[1].bar(
            x + offset,
            life,
            yerr=life_err,
            color=colors[sampler],
            capsize=3,
            width=width,
            label=sampler,
        )
    ax[0].set_title("(a) Service coverage")
    ax[0].set_ylabel("Served UTs")
    ax[0].set_ylim(80, 92)
    ax[1].set_title("(b) Network lifetime")
    ax[1].set_ylabel("Normalized lifetime")
    ax[1].set_ylim(0.982, 1.002)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(["GADC", "GAT-MADDPG"])
        a.grid(True, axis="y", alpha=0.28)
        a.legend(loc="best", frameon=True)
    fig.tight_layout()
    save(fig, "fig_latest_replay")


def render_control_sensitivity():
    raw = pd.read_csv(ABL / "robustness_raw.csv")
    g = (
        raw.groupby(["algo", "knob", "knob_value"])
        .agg(
            served=("served", "mean"),
            served_sd=("served", "std"),
            lifetime=("lifetime", "mean"),
            lifetime_sd=("lifetime", "std"),
        )
        .reset_index()
    )
    phi = g[g["algo"] == "gat-maddpg"].sort_values("knob_value")
    eps = g[g["algo"] == "gadc"].sort_values("knob_value")

    def normalize(s):
        return (s - s.min()) / (s.max() - s.min())

    fig, ax = plt.subplots(1, 2, figsize=(7.15, 3.05))
    series = [
        (phi, r"GAT-MADDPG, $\varphi$", "tab:orange", "-s"),
        (eps, r"GADC, $\epsilon$", "tab:blue", "-o"),
    ]
    for d, label, color, marker in series:
        swing = d["served"].max() - d["served"].min()
        ax[0].errorbar(
            normalize(d["knob_value"]),
            d["served"],
            yerr=d["served_sd"],
            fmt=marker,
            color=color,
            lw=1.8,
            ms=5,
            capsize=3,
            label=label + rf", $\Delta={swing:.1f}$",
        )
        ax[1].errorbar(
            normalize(d["knob_value"]),
            d["lifetime"],
            yerr=d["lifetime_sd"],
            fmt=marker,
            color=color,
            lw=1.8,
            ms=5,
            capsize=3,
            label=label,
        )
    ax[0].set_title("(a) Service coverage")
    ax[0].set_xlabel("Normalized control parameter")
    ax[0].set_ylabel("Served UTs")
    ax[0].set_ylim(76, 93)
    ax[1].set_title("(b) Network lifetime")
    ax[1].set_xlabel("Normalized control parameter")
    ax[1].set_ylabel("Normalized lifetime")
    ax[1].set_ylim(0.92, 1.0)
    for a in ax:
        a.grid(True, alpha=0.28)
        a.legend(loc="best", frameon=True)
    fig.tight_layout()
    save(fig, "fig_latest_control_sensitivity")


def collect_training_curves(base, pattern, metric, window):
    curves = []
    for path in sorted(glob.glob(str(base / pattern))):
        d = pd.read_csv(path).set_index("episode")
        curves.append(smooth(d[metric], window))
    if not curves:
        return None
    return pd.concat(curves, axis=1)


def render_ideal_training_curves():
    fig, ax = plt.subplots(1, 2, figsize=(7.25, 3.05), sharex=True)
    for algo in ("gadc", "gat-maddpg", "maddpg"):
        label, color, _ = STYLE[algo]
        cov = collect_training_curves(ABL, f"{algo}_seed*_training.csv", "avg_coverage_ratio", 150)
        life = collect_training_curves(
            ABL, f"{algo}_seed*_training.csv", "normalized_network_lifetime", 150
        )
        if cov is None:
            continue
        ep = cov.index.values
        for data, axis in ((cov, ax[0]), (life, ax[1])):
            mu = data.mean(axis=1).values
            sd = data.std(axis=1).fillna(0).values
            axis.plot(ep, mu, color=color, lw=1.5, label=label)
            axis.fill_between(ep, mu - sd, mu + sd, color=color, alpha=0.15)

    ax[0].set_title("(a) Service coverage")
    ax[0].set_xlabel("Episode")
    ax[0].set_ylabel("Coverage ratio")
    ax[0].set_ylim(0.42, 0.8)
    ax[1].set_title("(b) Network lifetime")
    ax[1].set_xlabel("Episode")
    ax[1].set_ylabel("Normalized lifetime")
    ax[1].set_ylim(0.82, 1.02)
    for axis in ax:
        axis.grid(True, alpha=0.28)
    handles, labels = ax[0].get_legend_handles_labels()
    ax[1].legend(
        handles,
        labels,
        ncol=1,
        loc="lower right",
        frameon=True,
        fontsize=7.5,
        handlelength=1.8,
        borderpad=0.35,
        labelspacing=0.25,
    )
    fig.tight_layout()

    # Export each native axes with its full labels rather than fixed PDF viewports.
    for axis, name in zip(ax, ("fig_ideal_training_coverage", "fig_ideal_training_lifetime")):
        title = axis.get_title()
        axis.set_title("")
        fig.canvas.draw()
        bounds = (
            axis.get_tightbbox(fig.canvas.get_renderer())
            .transformed(fig.dpi_scale_trans.inverted())
            .padded(0.04)
        )
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{name}.{ext}", bbox_inches=bounds, dpi=220)
        axis.set_title(title)
    save(fig, "fig_ideal_training_curves")


if __name__ == "__main__":
    render_scalability()
    render_replay()
    render_control_sensitivity()
    render_ideal_training_curves()
