"""Held-out generalization test for the ablation study (reads ablation_study/results/)."""
import sys, json, glob, re
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, "..")
import gadc_common as G

N_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 50
START = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
TEST = tuple(range(START, START + N_TEST))
LOADER = {
    "gadc": G.GADCTrainer,
    "gat-maddpg": G.DDPGTrainer,
    "maddpg": G.DDPGTrainer,
}
tmp = Path("results/heldout_rollouts")
tmp.mkdir(parents=True, exist_ok=True)
print(f"Held-out test on {N_TEST} unseen layouts (seeds {START}..{START+N_TEST-1})", flush=True)


def seeds_of(a):
    return sorted(
        int(re.search(rf"{a}_seed(\d+)_model", p).group(1))
        for p in glob.glob(f"results/{a}_seed*_model")
    )


rows = []
for algo, Cls in LOADER.items():
    for s in seeds_of(algo):
        md = Path(f"results/{algo}_seed{s}_model")
        cfg = G.SimulationConfig(**json.loads((md / "metadata.json").read_text())["cfg"])
        tr = Cls.load(md, cfg=cfg)
        ev = G.evaluate(tr, cfg, tmp, algo, seeds=TEST, file_stem="_h")
        rows.append(
            dict(
                algo=algo,
                seed=s,
                served=ev["final_served_uts"].mean(),
                lifetime=ev["normalized_network_lifetime"].mean(),
            )
        )
        print(
            f'  {algo:11s} seed{s}: served {rows[-1]["served"]:.1f} life {rows[-1]["lifetime"]:.3f}',
            flush=True,
        )
# ES upper reference (search-based; observation mode irrelevant)
es = G.run_es(G.SimulationConfig(local_obs_only=True), tmp, seeds=TEST, n_samples=1500)
print(
    f'  ES          : served {es["final_served_uts"].mean():.1f} life {es["normalized_network_lifetime"].mean():.3f}',
    flush=True,
)

d = pd.DataFrame(rows)
d.to_csv("results/holdout_test_raw.csv", index=False)
g = (
    d.groupby("algo")
    .agg(
        served=("served", "mean"),
        served_sd=("served", "std"),
        lifetime=("lifetime", "mean"),
        lifetime_sd=("lifetime", "std"),
    )
    .reset_index()
)
g = pd.concat(
    [
        g,
        pd.DataFrame(
            [
                dict(
                    algo="ES",
                    served=es["final_served_uts"].mean(),
                    served_sd=0.0,
                    lifetime=es["normalized_network_lifetime"].mean(),
                    lifetime_sd=0.0,
                )
            ]
        ),
    ],
    ignore_index=True,
)
g.to_csv("results/holdout_test_summary.csv", index=False)
order = {"gadc": 0, "gat-maddpg": 1, "maddpg": 2, "ES": 3}
g = g.sort_values("algo", key=lambda c: c.map(order))
print("\n=== ABLATION HELD-OUT TEST (mean+-std over 3 seeds, %d unseen layouts) ===" % N_TEST)
print(g.to_string(index=False))
print("saved results/holdout_test_summary.csv")
