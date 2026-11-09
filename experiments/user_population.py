"""Evaluate trained policies at several UT population sizes."""
import sys, json, glob, re

sys.path.insert(0, "..")
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import gadc_common as G

MODELS = Path("../ablation_study/results")
LOADER = {
    "gadc": G.GADCTrainer,
    "gat-maddpg": G.DDPGTrainer,
    "maddpg": G.DDPGTrainer,
}
N_UTS = [120, 180, 240, 300, 360]
EVAL_SEEDS = tuple(range(100000, 100015))  # 15 held-out layouts
tmp = Path("rollouts/user_population")
tmp.mkdir(parents=True, exist_ok=True)


def seeds_of(a):
    return sorted(
        int(re.search(rf"{a}_seed(\d+)_model", p).group(1))
        for p in glob.glob(str(MODELS / f"{a}_seed*_model"))
    )


rows = []
for algo, Cls in LOADER.items():
    for s in seeds_of(algo):
        md = MODELS / f"{algo}_seed{s}_model"
        base = G.SimulationConfig(**json.loads((md / "metadata.json").read_text())["cfg"])
        tr = Cls.load(md, cfg=base)
        for nu in N_UTS:
            cfgN = replace(base, n_uts=nu)
            ev = G.evaluate(tr, cfgN, tmp, algo, seeds=EVAL_SEEDS, file_stem="c")
            rows.append(
                dict(
                    algo=algo,
                    seed=s,
                    n_uts=nu,
                    served=ev["final_served_uts"].mean(),
                    cov_ratio=ev["final_coverage_ratio"].mean(),
                    lifetime=ev["normalized_network_lifetime"].mean(),
                )
            )
    print(f"{algo} done", flush=True)
d = pd.DataFrame(rows)
d.to_csv("user_population_raw.csv", index=False)
g = (
    d.groupby(["algo", "n_uts"])
    .agg(
        served=("served", "mean"),
        served_sd=("served", "std"),
        cov_ratio=("cov_ratio", "mean"),
        lifetime=("lifetime", "mean"),
    )
    .reset_index()
)
g.to_csv("user_population_summary.csv", index=False)
print("\n=== SERVICE CAPACITY (20 UAVs, vary UTs; held-out, 3 seeds) ===")
print("served UTs:")
print(
    g.pivot(index="n_uts", columns="algo", values="served")
    .round(1)[["gadc", "gat-maddpg", "maddpg"]]
    .to_string()
)
print("\ncoverage ratio (served/n_uts):")
print(
    g.pivot(index="n_uts", columns="algo", values="cov_ratio")
    .round(3)[["gadc", "gat-maddpg", "maddpg"]]
    .to_string()
)
print("saved user_population_summary.csv")
