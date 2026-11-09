"""Measure GADC action and update times at several fleet sizes."""
import sys, time

sys.path.insert(0, "..")
import numpy as np, pandas as pd
import gadc_common as G

NS = [10, 20, 30, 40, 50]
rows = []
for N in NS:
    cfg = G.SimulationConfig(local_obs_only=True, n_uavs=N, warmup=200)
    env = G.MultiUAVCoverageEnv(cfg, seed=7)
    raw, adj = env.reset(seed=7)
    tr = G.GADCTrainer(cfg, raw.shape[1], G.ACTION_DIM)
    # fill replay past warmup
    while len(tr.replay) < cfg.warmup + cfg.batch_size:
        acts, hi, ho = tr.act(raw, adj, exploration=1.0)
        nraw, nadj, rc, rl, te, tu, _ = env.step(acts)
        tr.store(raw, adj, hi, acts, rc, rl, nraw, nadj, ho, te)
        raw, adj = nraw, nadj
        if te or tu:
            raw, adj = env.reset(seed=7)
    # Warm up before timing inference and the full training update.
    for _ in range(3):
        tr.update()
    t0 = time.perf_counter()
    [tr.act(raw, adj) for _ in range(50)]
    t_act = (time.perf_counter() - t0) / 50 * 1e3
    t0 = time.perf_counter()
    [tr.update() for _ in range(30)]
    t_upd = (time.perf_counter() - t0) / 30 * 1e3
    rows.append(dict(N=N, act_ms=t_act, update_ms=t_upd))
    print(f"N={N}: act {t_act:.2f} ms, update {t_upd:.2f} ms", flush=True)
d = pd.DataFrame(rows)
d.to_csv("timing.csv", index=False)
a, b = np.polyfit(d.N, d.update_ms, 1)
print(
    f"\nupdate time linear fit: {a:.3f}*N + {b:.2f} ms (R^2={np.corrcoef(d.N,d.update_ms)[0,1]**2:.3f})"
)
print(
    f"update_ms ratio N=50 / N=10 = {d.update_ms.iloc[-1]/d.update_ms.iloc[0]:.2f}x  (N ratio = 5x)"
)
print("saved timing.csv")
