"""Evaluate trained policies with a neighbor graph refreshed at fixed slot intervals."""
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
EVERY = [1, 2, 5, 10, 20]
EVAL_SEEDS = tuple(range(100000, 100015))
tmp = Path("rollouts/topology_refresh")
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
        for k in EVERY:
            ev = G.evaluate(
                tr, replace(base, comm_every=k), tmp, algo, seeds=EVAL_SEEDS, file_stem="m"
            )
            rows.append(
                dict(
                    algo=algo,
                    seed=s,
                    comm_every=k,
                    served=ev["final_served_uts"].mean(),
                    lifetime=ev["normalized_network_lifetime"].mean(),
                )
            )
    print(f"{algo} done", flush=True)
d = pd.DataFrame(rows)
d.to_csv("topology_refresh_raw.csv", index=False)
g = (
    d.groupby(["algo", "comm_every"])
    .agg(served=("served", "mean"), served_sd=("served", "std"))
    .reset_index()
)
g.to_csv("topology_refresh_summary.csv", index=False)
print(
    "\n=== MESSAGE-PASSING FREQUENCY (served vs comm-graph refresh interval; held-out, 3 seeds) ==="
)
piv = g.pivot(index="comm_every", columns="algo", values="served").round(1)[
    ["gadc", "gat-maddpg", "maddpg"]
]
print(piv.to_string())
print("\n% change from every-slot (comm_every=1):")
print((100 * (piv / piv.iloc[0] - 1)).round(1).to_string())
print("saved topology_refresh_summary.csv")
