"""Evaluate trained policies with noise in observed UAV positions."""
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
NOISE = [0.0, 2.0, 5.0, 10.0, 20.0]  # std in metres (service radius = 24)
EVAL_SEEDS = tuple(range(100000, 100015))
tmp = Path("rollouts/position_noise")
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
        for sig in NOISE:
            ev = G.evaluate(
                tr, replace(base, obs_pos_noise=sig), tmp, algo, seeds=EVAL_SEEDS, file_stem="g"
            )
            rows.append(
                dict(
                    algo=algo,
                    seed=s,
                    noise=sig,
                    served=ev["final_served_uts"].mean(),
                    lifetime=ev["normalized_network_lifetime"].mean(),
                )
            )
    print(f"{algo} done", flush=True)
d = pd.DataFrame(rows)
d.to_csv("position_noise_raw.csv", index=False)
g = (
    d.groupby(["algo", "noise"])
    .agg(served=("served", "mean"), served_sd=("served", "std"))
    .reset_index()
)
g.to_csv("position_noise_summary.csv", index=False)
print("\n=== GPS NOISE (served UTs vs position-noise std; held-out, 3 seeds) ===")
piv = g.pivot(index="noise", columns="algo", values="served").round(1)[
    ["gadc", "gat-maddpg", "maddpg"]
]
print(piv.to_string())
print("\n% drop from clean (noise=0):")
print((100 * (1 - piv / piv.iloc[0])).round(1).to_string())
print("saved position_noise_summary.csv")
