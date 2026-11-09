import math
import tempfile
import unittest
from pathlib import Path

import torch

import gadc_common as G
from digital_twin_sionna import sionna_dt_common as DT


ROOT = Path(__file__).resolve().parents[1]


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gadc_training_and_evaluation(self):
        config = G.SimulationConfig(
            n_uavs=3,
            n_uts=8,
            episode_steps=4,
            hidden_dim=16,
            batch_size=2,
            warmup=2,
            local_obs_only=True,
        )
        with tempfile.TemporaryDirectory() as output:
            _, history, evaluation = G.run_training("gadc", config, 2, output, verbose=False)
            self.assertEqual(len(history), 2)
            self.assertTrue(history["q_loss"].map(math.isfinite).all())
            self.assertEqual(len(evaluation), len(G.HELDOUT_SEEDS))
            self.assertTrue(evaluation["normalized_network_lifetime"].between(0, 1).all())
            model = G.GADCTrainer.load(Path(output) / "gadc_model")
            self.assertEqual(model.cfg.n_uavs, 3)

    def test_saved_ideal_policies(self):
        loaders = {
            "gadc": G.GADCTrainer,
            "gat-maddpg": G.DDPGTrainer,
            "maddpg": G.DDPGTrainer,
        }
        for method, loader in loaders.items():
            for seed in (7, 17, 27):
                with self.subTest(method=method, seed=seed):
                    folder = ROOT / "ablation_study" / "results" / f"{method}_seed{seed}_model"
                    model = loader.load(folder)
                    raw, adj = G.MultiUAVCoverageEnv(model.cfg).reset(seed=100000)
                    actions = model.greedy_actions(raw, adj)
                    self.assertEqual(actions.shape, (model.cfg.n_uavs,))
                    self.assertTrue(((actions >= 0) & (actions < G.ACTION_DIM)).all())

    def test_digital_twin_free_space(self):
        config = DT.DigitalTwinConfig(channel_backend="free_space", n_uavs=3, n_uts=8)
        env = DT.SionnaDigitalTwinEnv(config, seed=7)
        raw, adj = env.reset(seed=7)
        model = G.make_trainer("gadc", config, raw.shape[1], G.ACTION_DIM)
        next_raw, next_adj, _, _, _, _, info = env.step(model.greedy_actions(raw, adj))
        self.assertEqual(next_raw.shape, raw.shape)
        self.assertEqual(next_adj.shape, adj.shape)
        self.assertGreaterEqual(info["covered_count"], 0)
        self.assertLessEqual(info["covered_count"], config.n_uts)


if __name__ == "__main__":
    unittest.main()
