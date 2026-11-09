"""Evaluate policies trained at 24 m across several horizontal service radii."""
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
RADII = [16, 20, 24, 28, 32]
EVAL_SEEDS = tuple(range(100000, 100015))
tmp = Path("rollouts/service_radius")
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
        for r in RADII:
            ev = G.evaluate(
                tr,
                replace(base, service_radius=float(r)),
                tmp,
                algo,
                seeds=EVAL_SEEDS,
                file_stem="a",
            )
            rows.append(
                dict(
                    algo=algo,
                    seed=s,
                    service_radius=r,
                    served=ev["final_served_uts"].mean(),
                    lifetime=ev["normalized_network_lifetime"].mean(),
                )
            )
    print(f"{algo} done", flush=True)
d = pd.DataFrame(rows)
d.to_csv("service_radius_raw.csv", index=False)
g = (
    d.groupby(["algo", "service_radius"])
    .agg(served=("served", "mean"), lifetime=("lifetime", "mean"))
    .reset_index()
)
g.to_csv("service_radius_summary.csv", index=False)
print("\nService-radius sweep (held-out layouts, 3 training seeds)")
print("served UTs:")
print(
    g.pivot(index="service_radius", columns="algo", values="served")
    .round(1)[["gadc", "gat-maddpg", "maddpg"]]
    .to_string()
)
print("\nnormalized lifetime:")
print(
    g.pivot(index="service_radius", columns="algo", values="lifetime")
    .round(3)[["gadc", "gat-maddpg", "maddpg"]]
    .to_string()
)
print("saved service_radius_summary.csv")
