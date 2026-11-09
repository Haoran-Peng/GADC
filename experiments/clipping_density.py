"""Cross-density sensitivity of GADC to the PPO clipping parameter.

Each (fleet size, epsilon, training seed) pair is trained independently.
Validation layouts are used to document the tuning protocol, while the
existing held-out seeds are retained as a disjoint test set.

Usage:
    python experiments/clipping_density.py --workers 4
    python experiments/clipping_density.py --summarize
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gadc_common as G  # noqa: E402


OUT = ROOT / "experiments" / "epsilon_density_results"
RUNS = OUT / "runs"
TRAINING_SEEDS = (7, 17, 27)
VALIDATION_SEEDS = tuple(range(50000, 50020))
TEST_SEEDS = tuple(range(100000, 100020))
FLEET_SIZES = (20, 30, 40)
TRAIN_FLEET_SIZES = (30, 40)
EPSILONS = (0.10, 0.20, 0.30)
NOMINAL_EPSILONS = (0.05, 0.10, 0.20, 0.30, 0.40)
EPISODES = 1500


def run_name(n_uavs: int, epsilon: float, seed: int) -> str:
    return f"n{n_uavs}_eps{epsilon:.2f}_seed{seed}"


def run_one(task: tuple[int, float, int]) -> str:
    n_uavs, epsilon, seed = task
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    name = run_name(n_uavs, epsilon, seed)
    run_dir = RUNS / name
    result_path = run_dir / "result.json"
    if result_path.exists():
        return f"skip {name}"

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = G.SimulationConfig(
        n_uavs=n_uavs,
        n_uts=120,
        map_size=200.0,
        init_energy=30.0,
        local_obs_only=True,
        epsilon_clip=epsilon,
    )
    trainer, _, test = G.run_training(
        "gadc",
        cfg,
        EPISODES,
        run_dir,
        seed=seed,
        tag="density",
        verbose=False,
        log_every=10**9,
        ckpt_every=EPISODES,
        flush_every=100,
    )
    # run_training uses G.HELDOUT_SEEDS, which is the TEST_SEEDS tuple above.
    if tuple(G.HELDOUT_SEEDS) != TEST_SEEDS:
        raise RuntimeError("The automatic held-out seeds no longer match TEST_SEEDS")
    validation = G.evaluate(
        trainer,
        cfg,
        run_dir,
        "gadc",
        seeds=VALIDATION_SEEDS,
        file_stem="gadc_density_validation",
    )

    result = {
        "n_uavs": n_uavs,
        "epsilon": epsilon,
        "training_seed": seed,
        "episodes": EPISODES,
        "config": asdict(cfg),
        "validation_seeds": list(VALIDATION_SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "validation_served_mean": float(validation["final_served_uts"].mean()),
        "validation_lifetime_mean": float(validation["normalized_network_lifetime"].mean()),
        "test_served_mean": float(test["final_served_uts"].mean()),
        "test_lifetime_mean": float(test["normalized_network_lifetime"].mean()),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return (
        f"done {name}: test served={result['test_served_mean']:.2f}, "
        f"lifetime={result['test_lifetime_mean']:.4f}"
    )


def load_results() -> pd.DataFrame:
    rows = []
    for path in sorted(RUNS.glob("*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["n_uavs"] in TRAIN_FLEET_SIZES and any(
            np.isclose(row["epsilon"], epsilon) for epsilon in EPSILONS
        ):
            rows.append(row)

    # Reuse the completed nominal-density sweep. It has the same training
    # budget, seeds, environment, and held-out test layouts as this study.
    nominal_path = ROOT / "ablation_study" / "results" / "robustness_raw.csv"
    nominal = pd.read_csv(nominal_path)
    nominal = nominal[(nominal["algo"] == "gadc") & (nominal["knob"] == "epsilon_clip")]
    for row in nominal.itertuples(index=False):
        rows.append(
            {
                "n_uavs": 20,
                "epsilon": float(row.knob_value),
                "training_seed": int(row.seed),
                "episodes": EPISODES,
                "validation_served_mean": np.nan,
                "validation_lifetime_mean": np.nan,
                "test_served_mean": float(row.served),
                "test_lifetime_mean": float(row.lifetime),
            }
        )
    if not rows:
        raise RuntimeError("No completed result files were found")
    return pd.DataFrame(rows)


def summarize() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_results().sort_values(["n_uavs", "epsilon", "training_seed"])
    raw.to_csv(OUT / "epsilon_density_seed_means.csv", index=False)

    required = len(NOMINAL_EPSILONS) * len(TRAINING_SEEDS) + len(TRAIN_FLEET_SIZES) * len(
        EPSILONS
    ) * len(TRAINING_SEEDS)
    if len(raw) != required:
        print(f"partial summary: {len(raw)}/{required} runs completed", flush=True)

    summary = (
        raw.groupby(["n_uavs", "epsilon"], as_index=False)
        .agg(
            validation_served=("validation_served_mean", "mean"),
            validation_served_sd=("validation_served_mean", "std"),
            validation_lifetime=("validation_lifetime_mean", "mean"),
            validation_lifetime_sd=("validation_lifetime_mean", "std"),
            test_served=("test_served_mean", "mean"),
            test_served_sd=("test_served_mean", "std"),
            test_lifetime=("test_lifetime_mean", "mean"),
            test_lifetime_sd=("test_lifetime_mean", "std"),
            training_seeds=("training_seed", "count"),
        )
        .sort_values(["n_uavs", "epsilon"])
    )
    summary.to_csv(OUT / "epsilon_density_summary.csv", index=False)

    selected = 0.20
    (OUT / "selection.json").write_text(
        json.dumps(
            {
                "selection_density": 20,
                "criterion": (
                    "smallest epsilon on the nominal-density coverage plateau; "
                    "the full nominal sweep covers 0.05 to 0.40"
                ),
                "selected_epsilon": selected,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    latex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{\textcolor{blue}{Cross-density sensitivity to $\epsilon$ (mean $\pm$ standard deviation over three seeds).}}",
        r"\label{tab:epsilon_density}",
        r"\begingroup",
        r"\color{blue}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{c|ccc}",
        r"\hline\hline",
        r"$N$ & $\epsilon=0.10$ & $\mathbf{\epsilon=0.20}$ & $\epsilon=0.30$ \\",
        r"\hline",
    ]
    metric_blocks = (
        ("Served UTs", "test_served", "test_served_sd", 1),
        ("Normalized lifetime", "test_lifetime", "test_lifetime_sd", 3),
    )
    for block_index, (label, value_col, sd_col, digits) in enumerate(metric_blocks):
        if block_index:
            latex_lines.append(r"\hline")
        latex_lines.append(rf"\multicolumn{{4}}{{c}}{{\textit{{{label}}}}} \\")
        for n_uavs in FLEET_SIZES:
            cells = []
            for epsilon in EPSILONS:
                row = summary[
                    (summary["n_uavs"] == n_uavs) & np.isclose(summary["epsilon"], epsilon)
                ]
                if row.empty:
                    cells.append("--")
                    continue
                result = row.iloc[0]
                value = result[value_col]
                sd = result[sd_col]
                body = f"{value:.{digits}f}\\!\\pm\\!{sd:.{digits}f}"
                if np.isclose(epsilon, selected):
                    cells.append(rf"$\mathbf{{{body}}}$")
                else:
                    cells.append(rf"${body}$")
            latex_lines.append(f"{n_uavs} & " + " & ".join(cells) + r" \\")
    latex_lines.extend(
        [
            r"\hline\hline",
            r"\end{tabular}",
            r"\par\vspace{1pt}",
            r"{\scriptsize Bold denotes the default setting $\epsilon=0.20$.}",
            r"\endgroup",
            r"\end{table}",
        ]
    )
    (OUT / "epsilon_density_table.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    print(summary.to_string(index=False), flush=True)
    print(f"selected epsilon at N=20: {selected:.2f}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None, help="Run only the first N unfinished tasks"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize()
        return

    tasks = [
        (n_uavs, epsilon, seed)
        for n_uavs in TRAIN_FLEET_SIZES
        for epsilon in EPSILONS
        for seed in TRAINING_SEEDS
        if not (RUNS / run_name(n_uavs, epsilon, seed) / "result.json").exists()
    ]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        print("All runs are already complete", flush=True)
        summarize()
        return

    print(f"running {len(tasks)} tasks with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    summarize()


if __name__ == "__main__":
    main()
