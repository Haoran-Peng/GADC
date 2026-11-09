# GADC

Graph Attention-based Decentralized Actor-Critic for Dual-Objective Control of Multi-UAV Networks, by Haoran Peng and Ying-Jun Angela Zhang. GADC uses a shared graph encoder and separate coverage and energy critics to control a fleet of UAV base stations.

The release includes GADC, GAT-MADDPG, MADDPG, and a small-budget sampled-search implementation. It does not include every baseline reported in the paper.

## Setup

The ideal simulator runs on CPU. The release checks were run with Python 3.9 and PyTorch 2.3. Start Jupyter from the repository root and use each notebook's directory as its working directory.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
jupyter lab
```

## Ideal simulator

- `gadc_common.py` contains the environment, replay buffers, policies, training loops, and evaluation metrics.
- `ablation_study/` contains the GADC and baseline notebooks, three trained checkpoints per method, and the saved results. The training notebooks use seeds 7, 17, and 27 and 5,000 episodes per seed. `holdout_test.py` evaluates on separate layout seeds.
- `dynamic_ut/`, `gat_layers/`, `hetero_battery/`, and `replay_sampling/` contain the mobility, GAT depth, battery heterogeneity, and replay experiments.
- `experiments/` contains the service-radius, topology refresh, user-count, observation-noise, timing, and clipping-density experiments. Run the first five scripts from that directory. The clipping-density script also accepts `--summarize` to aggregate the included runs.

```sh
python plot_results.py
python experiments/clipping_density.py --summarize
```

The plotting script reads saved CSVs and writes figures to `figures/`. The holdout scripts use a 1,500-sample search for a faster local comparison. This is not the paper's $10^7$-sample benchmark budget. Run training in a separate working copy to keep the supplied checkpoints and CSVs unchanged.

## Digital twin

For ray tracing, install `requirements-sionna.txt` in a separate Python 3.9 to 3.11 environment. See the [Sionna 0.17 installation notes](https://pypi.org/project/sionna/0.17.0/#installation) for TensorFlow and Mitsuba setup. The ideal simulator and the smoke tests do not require Sionna.

The notebooks in `digital_twin_sionna/` and `digital_twin_maddpg_benchmark/` contain the five-UAV visualization settings. `digital_twin_cross_city_eval/` uses the included Munich checkpoints to evaluate on Munich and Etoile without retraining. Set `ETOILE_SCENE_PATH` to a scene XML if Etoile is unavailable in your Sionna installation. City scene files are not bundled. The separate 10-UAV evaluation is recorded in `results/ray_tracing/` with its saved training configurations and evaluation summaries.

## Citation

Haoran Peng and Ying-Jun Angela Zhang, “Graph Attention-based Decentralized Actor-Critic for Dual-Objective Control of Multi-UAV Networks,” *IEEE Transactions on Communications*.
