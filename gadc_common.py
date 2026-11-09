"""Ideal simulator, policies, replay buffers, and evaluation routines."""
import json
import math
import random
from collections import deque
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cpu")

HELDOUT_SEEDS = tuple(range(100000, 100020))  # 20 unseen layouts for greedy evaluation


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pairwise_dist(a, b):
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


# Configuration (shared by all algorithms)
@dataclass
class SimulationConfig:
    map_size: float = 200.0
    n_uavs: int = 20
    n_uts: int = 120
    episode_steps: int = 60
    comm_radius: float = 50.0
    service_radius: float = 24.0
    observation_radius: float = 55.0
    move_step: float = 5.0
    init_energy: float = 35.0
    nav_energy_per_unit: float = 0.04
    service_energy_per_ut: float = 0.05
    comm_energy_per_link: float = 0.02
    hover_energy: float = 0.08
    slot_duration: float = 1.0
    # RL
    gamma: float = 0.95
    hidden_dim: int = 128
    gat_heads: int = 4
    gat_layers: int = 2
    replay_capacity: int = 20_000
    batch_size: int = 64
    warmup: int = 2000
    update_every: int = 2
    lr_main: float = 1e-3
    lr_life: float = 1e-4
    tau: float = 0.01
    epsilon_clip: float = 0.2
    ppo_epochs: int = 3
    cov_ent_coef: float = 0.0  # optional entropy bonus on the GADC coverage actor (exploration)
    exploration_start: float = 0.5
    exploration_end: float = 0.02
    seed: int = 7
    # coverage reward: 'local' = per-agent c_n (default), 'global' = paper r^c = sum_n c_n
    coverage_reward: str = "local"
    # Coverage weight in the baseline reward.
    phi: float = 0.5
    # Exclude handcrafted neighbor summaries from local observations.
    local_obs_only: bool = False
    # Users follow a bounded random walk around their initial positions.
    ut_mobility: bool = False
    ut_move_radius: float = 15.0  # a UT never strays more than this from its home position
    ut_move_step: float = 5.0  # max displacement per move
    ut_move_every: int = 5  # move every this many slots (low frequency)
    # Standard deviation of position observation noise, in metres.
    obs_pos_noise: float = 0.0
    # message-passing frequency: the inter-UAV communication graph is refreshed every this many
    # slots; in between, the GAT aggregates over the last-known (stale) topology. 1 = every slot.
    comm_every: int = 1
    # Relative half-width of the initial battery distribution.
    energy_heterogeneity: float = 0.0
    # experience-replay sampling: 'uniform' (default) or 'prioritized' (PER) for the value-based
    # critics (GADC / GAT-MADDPG). per_alpha = priority exponent, per_beta = importance-sampling exponent.
    replay_kind: str = "uniform"
    per_alpha: float = 0.6
    per_beta: float = 0.4


ACTIONS = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
ACTION_NAMES = ["hover", "north", "south", "west", "east"]
ACTION_DIM = len(ACTIONS)


# Environment (identical for every algorithm)
class MultiUAVCoverageEnv:
    def __init__(self, cfg: SimulationConfig, seed=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed if seed is None else seed)
        self.t = 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.t = 0
        self.uav_pos = self.rng.uniform(0.0, c.map_size, size=(c.n_uavs, 2))
        self.ut_pos = self.rng.uniform(0.0, c.map_size, size=(c.n_uts, 2))
        self.ut_home = self.ut_pos.copy()  # anchor for the bounded random walk (if ut_mobility)
        if c.energy_heterogeneity > 0.0:  # heterogeneous initial battery
            self.energy = c.init_energy * self.rng.uniform(
                1 - c.energy_heterogeneity, 1 + c.energy_heterogeneity, size=c.n_uavs
            )
        else:
            self.energy = np.full(c.n_uavs, c.init_energy, dtype=float)
        self._adj = self._compute_adj()  # fresh comm graph at episode start
        self.served_by, self.load = self._assign()
        return self.observations(), self.adjacency()

    def _compute_adj(self):
        d = pairwise_dist(self.uav_pos, self.uav_pos)
        adj = d <= self.cfg.comm_radius
        np.fill_diagonal(adj, True)
        return adj.astype(np.float32)

    def adjacency(self):  # returns the (possibly stale) cached comm graph
        if getattr(self, "_adj", None) is None:
            self._adj = self._compute_adj()
        return self._adj

    def _assign(self):
        c = self.cfg
        d = pairwise_dist(self.ut_pos, self.uav_pos)
        cand = (d <= c.service_radius) & (self.energy[None, :] > 0.0)
        served = np.full(c.n_uts, -1, dtype=int)
        if cand.any():
            score = np.where(cand, -d, -1e9)
            best = np.argmax(score, axis=1)
            valid = cand[np.arange(c.n_uts), best]
            served[valid] = best[valid]
        load = np.bincount(served[served >= 0], minlength=c.n_uavs).astype(float)
        return served, load

    def observations(self):
        c = self.cfg
        adj = self.adjacency()
        up, tp = self.uav_pos, self.ut_pos  # positions seen by the sensors (may be noisy)
        if c.obs_pos_noise > 0.0:  # GPS/state-estimation error: perturb the OBSERVED positions only
            up = self.uav_pos + self.rng.normal(0.0, c.obs_pos_noise, size=self.uav_pos.shape)
            tp = self.ut_pos + self.rng.normal(0.0, c.obs_pos_noise, size=self.ut_pos.shape)
        d = pairwise_dist(tp, up)
        rows = []
        for i in range(c.n_uavs):
            pos = up[i]
            svc = d[:, i] <= c.service_radius
            obs = d[:, i] <= c.observation_radius
            nb = adj[i].astype(bool).copy()
            nb[i] = False

            def centroid_offset(mask, pts):
                return (pts[mask].mean(axis=0) - pos) / c.map_size if mask.any() else np.zeros(2)

            nearest = tp[np.argmin(d[:, i])] if c.n_uts > 0 else pos
            nb_off = (up[nb].mean(axis=0) - pos) / c.map_size if nb.any() else np.zeros(2)
            nb_e = (self.energy[nb] / c.init_energy).mean() if nb.any() else 0.0
            feats = [  # PURELY LOCAL features (own state + UT sensing)
                pos / c.map_size,
                [self.energy[i] / c.init_energy],
                [self.load[i] / max(c.n_uts, 1)],
                [svc.mean()],
                [obs.mean()],
                centroid_offset(svc, tp),
                centroid_offset(obs, tp),
                (nearest - pos) / c.map_size,
            ]
            if not c.local_obs_only:  # hand-coded neighbour summary (legacy; bypasses the GAT)
                feats += [[nb.sum() / max(c.n_uavs - 1, 1)], nb_off, [nb_e]]
            rows.append(np.concatenate(feats))
        return np.asarray(rows, dtype=np.float32)

    def _rewards(self, covered):
        c = self.cfg
        if c.coverage_reward == "global":
            r_cov = np.full(c.n_uavs, covered / max(c.n_uts, 1), dtype=np.float32)
        else:
            r_cov = (self.load * c.n_uavs / max(c.n_uts, 1)).astype(np.float32)
        r_life = np.full(c.n_uavs, self.energy.min() / c.init_energy, dtype=np.float32)
        return r_cov, r_life

    def _move_uts(self):
        c = self.cfg  # small bounded random walk around each UT's home
        d = self.rng.uniform(-1.0, 1.0, size=(c.n_uts, 2))
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        step = self.rng.uniform(0.0, c.ut_move_step, size=(c.n_uts, 1))
        new = self.ut_pos + d * step
        off = new - self.ut_home  # clamp back inside the home-centred disc
        dist = np.linalg.norm(off, axis=1, keepdims=True)
        far = (dist > c.ut_move_radius).ravel()
        new[far] = self.ut_home[far] + off[far] / dist[far] * c.ut_move_radius
        self.ut_pos = np.clip(new, 0.0, c.map_size)

    def step(self, actions):
        c = self.cfg
        if (
            c.ut_mobility and self.t % c.ut_move_every == 0
        ):  # UTs drift before UAVs act/serve this slot
            self._move_uts()
        actions = np.asarray(actions, dtype=int)
        alive = self.energy > 0.0
        move = ACTIONS[actions] * c.move_step
        move[~alive] = 0.0
        old = self.uav_pos.copy()
        self.uav_pos = np.clip(self.uav_pos + move, 0.0, c.map_size)
        disp = np.linalg.norm(self.uav_pos - old, axis=1)
        self.served_by, self.load = self._assign()
        if self.t % c.comm_every == 0:  # refresh the comm graph every comm_every slots (else stale)
            self._adj = self._compute_adj()
        adj = self.adjacency()
        degree = adj.sum(axis=1) - 1
        e = (
            c.nav_energy_per_unit * disp
            + c.slot_duration * c.service_energy_per_ut * self.load
            + c.comm_energy_per_link * degree
            + c.hover_energy
        )
        e[~alive] = 0.0
        self.energy = np.maximum(self.energy - e, 0.0)
        self.t += 1
        covered = int(np.sum(self.served_by >= 0))
        r_cov, r_life = self._rewards(covered)
        terminated = bool(self.energy.min() <= 0.0)
        truncated = bool(self.t >= c.episode_steps)
        return (
            self.observations(),
            adj,
            r_cov,
            r_life,
            terminated,
            truncated,
            self._info(covered, adj),
        )

    def _info(self, covered, adj):
        c = self.cfg
        return {
            "covered_count": covered,
            "coverage_ratio": covered / max(c.n_uts, 1),
            "min_energy_norm": float(self.energy.min() / c.init_energy),
            "mean_energy_norm": float(self.energy.mean() / c.init_energy),
            "min_energy": float(self.energy.min()),
            "mean_energy": float(self.energy.mean()),
            "service_load": self.load.copy(),
            "served_by": self.served_by.copy(),
            "adjacency": adj.copy(),
            "uav_pos": self.uav_pos.copy(),
            "ut_pos": self.ut_pos.copy(),
            "energy": self.energy.copy(),
        }

    def snapshot(self):
        self.served_by, self.load = self._assign()
        return self._info(int(np.sum(self.served_by >= 0)), self.adjacency())

    def score_candidates(self, cand_actions):
        """Vectorized immediate reward for K candidate JOINT actions (used by ES). Non-mutating.

        cand_actions: [K, N] int. Returns coverage_ratio[K], min_energy_norm_after[K].
        """
        c = self.cfg
        K = cand_actions.shape[0]
        alive = self.energy > 0.0
        move = ACTIONS[cand_actions] * c.move_step  # [K,N,2]
        move[:, ~alive, :] = 0.0
        pos = np.clip(self.uav_pos[None] + move, 0.0, c.map_size)  # [K,N,2]
        disp = np.linalg.norm(pos - self.uav_pos[None], axis=2)  # [K,N]
        # coverage: UT served if within service_radius of any UAV
        diff = pos[:, None, :, :] - self.ut_pos[None, :, None, :]  # [K,M,N,2]
        d = np.linalg.norm(diff, axis=3)  # [K,M,N]
        in_range = (d <= c.service_radius) & alive[None, None, :]
        served = in_range.any(axis=2)  # [K,M]
        coverage = served.mean(axis=1)  # [K]
        # nearest-UAV load for energy (approx): assign each served UT to nearest UAV
        nearest = np.argmin(np.where(in_range, d, 1e9), axis=2)  # [K,M]
        load = np.zeros((K, c.n_uavs))
        for k in range(K):
            sel = served[k]
            if sel.any():
                np.add.at(load[k], nearest[k][sel], 1.0)
        degree = (
            np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=3) <= c.comm_radius
        ).sum(axis=2) - 1
        e = (
            c.nav_energy_per_unit * disp
            + c.slot_duration * c.service_energy_per_ut * load
            + c.comm_energy_per_link * degree
            + c.hover_energy
        )
        e[:, ~alive] = 0.0
        energy_after = np.maximum(self.energy[None] - e, 0.0)  # [K,N]
        return coverage, energy_after.min(axis=1) / c.init_energy


# Network trunks
class GATTrunk(nn.Module):
    """Shared adjacency-masked graph attention and recurrent encoder."""

    def __init__(self, cfg, raw_dim):
        super().__init__()
        H, J = cfg.hidden_dim, cfg.gat_heads
        assert H % J == 0
        self.H, self.J, self.hd, self.layers = H, J, H // J, cfg.gat_layers
        self.enc = nn.Linear(raw_dim, H)
        self.Wq = nn.ModuleList([nn.Linear(H, H) for _ in range(self.layers)])
        self.Wk = nn.ModuleList([nn.Linear(H, H) for _ in range(self.layers)])
        self.Wv = nn.ModuleList([nn.Linear(H, H) for _ in range(self.layers)])
        self.concat = nn.Linear(2 * H, H)
        self.gru = nn.GRUCell(H, H)
        self.post = nn.Linear(H, H)

    def forward(self, raw, adj, h):
        B, N, _ = raw.shape
        H, J, hd = self.H, self.J, self.hd
        mu = torch.tanh(self.enc(raw))
        x = mu
        no_edge = (adj < 0.5).unsqueeze(1)
        for l in range(self.layers):
            q = self.Wq[l](x).view(B, N, J, hd)
            k = self.Wk[l](x).view(B, N, J, hd)
            v = self.Wv[l](x).view(B, N, J, hd)
            scores = torch.einsum("bnjd,bijd->bjni", q, k) / math.sqrt(hd)
            scores = F.relu(scores).masked_fill(no_edge, -1e9)
            alpha = torch.softmax(scores, dim=-1)
            head = torch.einsum("bjni,bijd->bnjd", alpha, v).reshape(B, N, H)
            x = torch.tanh(head) + x
        comb = torch.relu(self.concat(torch.cat([mu, x], dim=-1)))
        h_new = self.gru(comb.reshape(B * N, H), h.reshape(B * N, H)).view(B, N, H)
        return torch.tanh(self.post(h_new)), h_new


class MLPTrunk(nn.Module):
    """Per-agent MLP encoder, NO graph aggregation and NO recurrence (traditional MADDPG)."""

    def __init__(self, cfg, raw_dim):
        super().__init__()
        H = cfg.hidden_dim
        self.H = H
        self.net = nn.Sequential(nn.Linear(raw_dim, H), nn.ReLU(), nn.Linear(H, H), nn.Tanh())

    def forward(self, raw, adj, h):
        return self.net(raw), h  # hidden passed through unused (keeps a uniform interface)


def make_trunk(kind, cfg, raw_dim):
    return GATTrunk(cfg, raw_dim) if kind == "gat" else MLPTrunk(cfg, raw_dim)


# Replay
class Replay:
    def __init__(self, capacity):
        self.buf = deque(maxlen=int(capacity))

    def add(self, *transition):
        self.buf.append(transition)

    def __len__(self):
        return len(self.buf)

    def stack(self, idx, j, device, dtype=np.float32):
        return torch.as_tensor(np.stack([self.buf[i][j] for i in idx]).astype(dtype), device=device)


class PrioritizedReplay:
    """Ring buffer with proportional priorities and importance-sampling weights."""

    def __init__(self, capacity, alpha=0.6):
        self.capacity = int(capacity)
        self.alpha = alpha
        self.buf = [None] * self.capacity
        self.prio = np.zeros(self.capacity, dtype=np.float64)
        self.pos = 0
        self.size = 0
        self.max_p = 1.0

    def add(self, *transition):
        self.buf[self.pos] = transition
        self.prio[self.pos] = self.max_p  # new transitions get max priority
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, n, beta=0.4):
        p = self.prio[: self.size] ** self.alpha
        p = p / p.sum()
        idx = np.random.choice(self.size, n, p=p)
        w = (self.size * p[idx]) ** (-beta)
        w = w / w.max()  # IS weights, normalized
        return idx, w.astype(np.float32)

    def update_priorities(self, idx, td):
        td = np.abs(td) + 1e-5
        self.prio[idx] = td
        self.max_p = max(self.max_p, float(td.max()))

    def stack(self, idx, j, device, dtype=np.float32):
        return torch.as_tensor(np.stack([self.buf[i][j] for i in idx]).astype(dtype), device=device)


# Transition layout (index): 0 raw, 1 adj, 2 h_in, 3 acts, 4 r_cov, 5 r_life,
#                            6 nraw, 7 nadj, 8 h_out, 9 terminated


# Networks
class GADCNet(nn.Module):
    def __init__(self, cfg, raw_dim, action_dim, trunk="gat"):
        super().__init__()
        self.trunk = make_trunk(trunk, cfg, raw_dim)
        H = cfg.hidden_dim
        self.actor = nn.Linear(H, action_dim)
        self.qc = nn.Linear(H, action_dim)  # primary coverage critic (DDPG)
        self.vf = nn.Linear(H, 1)  # secondary lifetime critic


class DDPGNet(nn.Module):
    def __init__(self, cfg, raw_dim, action_dim, trunk="gat"):
        super().__init__()
        self.trunk = make_trunk(trunk, cfg, raw_dim)
        H = cfg.hidden_dim
        self.actor = nn.Linear(H, action_dim)
        self.q = nn.Linear(H, action_dim)  # single critic on weighted-sum reward


# Trainers (shared interface)
class _Base:
    name = "base"

    def __init__(self, cfg, raw_dim, action_dim, device=DEVICE):
        self.cfg = cfg
        self.device = device
        self.raw_dim = int(raw_dim)
        self.action_dim = int(action_dim)
        self.replay = (
            PrioritizedReplay(cfg.replay_capacity, cfg.per_alpha)
            if cfg.replay_kind == "prioritized"
            else Replay(cfg.replay_capacity)
        )
        self._per_idx = None
        self._per_w = None  # set by _batch when PER is active
        self.reset_memories()

    def reset_memories(self):
        self.h = torch.zeros(1, self.cfg.n_uavs, self.cfg.hidden_dim, device=self.device)

    def store(self, *t):
        self.replay.add(*t)

    def buffer_size(self):
        return len(self.replay)

    def _r_weighted(self, r_cov, r_life):
        return self.cfg.phi * r_cov + (1.0 - self.cfg.phi) * r_life

    @torch.no_grad()
    def _trunk_forward(self, net, raw, adj):
        r = torch.as_tensor(raw, device=self.device).unsqueeze(0)
        a = torch.as_tensor(adj, device=self.device).unsqueeze(0)
        og, h_new = net.trunk(r, a, self.h)
        return og, h_new

    @torch.no_grad()
    def act(self, raw, adj, exploration=0.0):
        og, h_new = self._trunk_forward(self.net, raw, adj)
        probs = torch.softmax(self.net.actor(og)[0], dim=-1)
        if not torch.isfinite(probs).all():  # safety net: never crash on a diverged policy
            probs = torch.full_like(probs, 1.0 / probs.shape[-1])
        acts = torch.multinomial(probs, 1).squeeze(1)
        if exploration > 0:
            rand = torch.rand(acts.shape, device=self.device) < exploration
            acts = torch.where(
                rand, torch.randint(0, self.action_dim, acts.shape, device=self.device), acts
            )
        h_in = self.h
        self.h = h_new
        return acts.cpu().numpy(), h_in[0].cpu().numpy(), h_new[0].cpu().numpy()

    @torch.no_grad()
    def greedy_actions(self, raw, adj):
        og, h_new = self._trunk_forward(self.net, raw, adj)
        acts = self.net.actor(og)[0].argmax(dim=-1)
        self.h = h_new
        return acts.cpu().numpy()

    def _batch(self, idx=None):
        c = self.cfg
        if idx is None:
            if c.replay_kind == "prioritized":  # PER: priority sampling + IS weights
                idx, w = self.replay.sample(c.batch_size, c.per_beta)
                self._per_idx = idx
                self._per_w = torch.as_tensor(w, device=self.device)
            else:
                idx = np.random.choice(len(self.replay), c.batch_size, replace=False)
                self._per_w = None
        S = self.replay.stack
        d = self.device
        return dict(
            raw=S(idx, 0, d),
            adj=S(idx, 1, d),
            h_in=S(idx, 2, d),
            acts=S(idx, 3, d, np.int64).long(),
            r_cov=S(idx, 4, d),
            r_life=S(idx, 5, d),
            nraw=S(idx, 6, d),
            nadj=S(idx, 7, d),
            h_out=S(idx, 8, d),
            term=S(idx, 9, d).view(-1, 1),
        )

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "model.pt")
        meta = {
            "algo": self.name,
            "raw_dim": self.raw_dim,
            "action_dim": self.action_dim,
            "trunk": getattr(self, "trunk_kind", None),
            "cfg": asdict(self.cfg),
        }
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return folder

    @classmethod
    def load(cls, folder, cfg=None, device=DEVICE):
        import inspect

        folder = Path(folder)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if cfg is None:
            cfg = SimulationConfig(**meta["cfg"])
        kwargs = {}
        if "trunk" in inspect.signature(cls.__init__).parameters and meta.get("trunk"):
            kwargs["trunk"] = meta["trunk"]
        obj = cls(cfg, meta["raw_dim"], meta["action_dim"], device=device, **kwargs)
        state = torch.load(folder / "model.pt", map_location=device)
        obj.net.load_state_dict(state, strict=False)
        obj.tgt.load_state_dict(state, strict=False)
        return obj


class GADCTrainer(_Base):
    name = "GADC"

    def __init__(self, cfg, raw_dim, action_dim, device=DEVICE):
        super().__init__(cfg, raw_dim, action_dim, device)
        self.net = GADCNet(cfg, raw_dim, action_dim, trunk="gat").to(device)
        self.tgt = GADCNet(cfg, raw_dim, action_dim, trunk="gat").to(device)
        self.tgt.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr_main)
        self.opt_life = torch.optim.Adam(self.net.actor.parameters(), lr=cfg.lr_life)

    def update(self):
        c = self.cfg
        if len(self.replay) < c.warmup:
            return {}
        b = self._batch()
        ai = b["acts"].unsqueeze(-1)
        og_s, _ = self.net.trunk(b["raw"], b["adj"], b["h_in"])
        with torch.no_grad():  # Coverage and energy TD targets.
            og_n, _ = self.tgt.trunk(b["nraw"], b["nadj"], b["h_out"])
            exp_q_next = (torch.softmax(self.tgt.actor(og_n), -1) * self.tgt.qc(og_n)).sum(-1)
            y_c = b["r_cov"] + c.gamma * (1 - b["term"]) * exp_q_next
            v_next = self.tgt.vf(og_n).squeeze(-1)
            y_f = b["r_life"] + c.gamma * (1 - b["term"]) * v_next
        qc_all = self.net.qc(og_s)
        pred_c = qc_all.gather(-1, ai).squeeze(-1)
        if self._per_w is not None:  # PER: IS-weighted loss + priority update
            td_c = pred_c - y_c
            L_c = (self._per_w.unsqueeze(-1) * td_c.pow(2)).mean()
            self.replay.update_priorities(
                self._per_idx, td_c.detach().abs().mean(dim=1).cpu().numpy()
            )
        else:
            L_c = F.mse_loss(pred_c, y_c)
        L_f = F.mse_loss(self.net.vf(og_s).squeeze(-1), y_f)
        probs_c = torch.softmax(self.net.actor(og_s), -1)
        J_c = (
            (probs_c * qc_all.detach()).sum(-1).mean()
        )  # Expected coverage Q under the discrete policy.
        ent_c = -(probs_c * torch.log(probs_c + 1e-8)).sum(-1).mean()
        self.opt.zero_grad()
        (L_c + L_f - J_c - c.cov_ent_coef * ent_c).backward()
        self.opt.step()
        with torch.no_grad():
            for tp, p in zip(self.tgt.parameters(), self.net.parameters()):
                tp.mul_(1 - c.tau).add_(c.tau * p)  # soft target update
        og_d = og_s.detach()  # Keep the encoded observations fixed during refinement.
        with torch.no_grad():
            adv = b["r_life"] + c.gamma * (1 - b["term"]) * v_next - self.net.vf(og_d).squeeze(-1)
            adv = torch.clamp(adv, -1.0, 1.0)
            anchor = torch.log_softmax(self.net.actor(og_d), -1).gather(-1, ai).squeeze(-1)
        for _ in range(c.ppo_epochs):
            logp = torch.log_softmax(self.net.actor(og_d), -1).gather(-1, ai).squeeze(-1)
            ratio = torch.exp(logp - anchor)
            clip = torch.clamp(ratio, 1 - c.epsilon_clip, 1 + c.epsilon_clip)
            self.opt_life.zero_grad()
            (-(torch.min(ratio * adv, clip * adv)).mean()).backward()
            self.opt_life.step()
        return {
            "q_loss": float(L_c),
            "value_loss": float(L_f),
            "mean_life_advantage": float(adv.mean()),
        }


class DDPGTrainer(_Base):
    """Multi-agent DDPG on the weighted-sum reward with a single critic. trunk='mlp' -> MADDPG,
    trunk='gat' -> GAT-MADDPG (same GAT+memory as GADC, but single weighted critic)."""

    name = "MADDPG"

    def __init__(self, cfg, raw_dim, action_dim, device=DEVICE, trunk="mlp"):
        super().__init__(cfg, raw_dim, action_dim, device)
        self.trunk_kind = trunk
        self.net = DDPGNet(cfg, raw_dim, action_dim, trunk=trunk).to(device)
        self.tgt = DDPGNet(cfg, raw_dim, action_dim, trunk=trunk).to(device)
        self.tgt.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr_main)

    def update(self):
        c = self.cfg
        if len(self.replay) < c.warmup:
            return {}
        b = self._batch()
        ai = b["acts"].unsqueeze(-1)
        r = self._r_weighted(b["r_cov"], b["r_life"])
        og_s, _ = self.net.trunk(b["raw"], b["adj"], b["h_in"])
        with torch.no_grad():
            og_n, _ = self.tgt.trunk(b["nraw"], b["nadj"], b["h_out"])
            exp_q_next = (torch.softmax(self.tgt.actor(og_n), -1) * self.tgt.q(og_n)).sum(-1)
            y = r + c.gamma * (1 - b["term"]) * exp_q_next
        q_all = self.net.q(og_s)
        pred_q = q_all.gather(-1, ai).squeeze(-1)
        if self._per_w is not None:  # PER: IS-weighted loss + priority update
            td_q = pred_q - y
            L_q = (self._per_w.unsqueeze(-1) * td_q.pow(2)).mean()
            self.replay.update_priorities(
                self._per_idx, td_q.detach().abs().mean(dim=1).cpu().numpy()
            )
        else:
            L_q = F.mse_loss(pred_q, y)
        J = (torch.softmax(self.net.actor(og_s), -1) * q_all.detach()).sum(-1).mean()
        self.opt.zero_grad()
        (L_q - J).backward()
        self.opt.step()
        with torch.no_grad():
            for tp, p in zip(self.tgt.parameters(), self.net.parameters()):
                tp.mul_(1 - c.tau).add_(c.tau * p)
        return {"q_loss": float(L_q), "actor_obj": float(J)}


def make_trainer(algo, cfg, raw_dim, action_dim, device=DEVICE):
    algo = algo.lower()
    if algo == "gadc":
        return GADCTrainer(cfg, raw_dim, action_dim, device)
    if algo == "maddpg":
        return DDPGTrainer(cfg, raw_dim, action_dim, device, trunk="mlp")
    if algo == "gat-maddpg":
        return DDPGTrainer(cfg, raw_dim, action_dim, device, trunk="gat")
    raise ValueError(f"unknown algo {algo}")


# Metrics + CSV logging
def episode_row(
    ep,
    eps,
    steps,
    cov_list,
    life_list,
    served_list,
    links_list,
    load_std_list,
    reward,
    info,
    buffer_size,
    cfg,
    losses,
):
    row = {
        "episode": ep,
        "steps": steps,
        "exploration": float(eps),
        "avg_coverage_ratio": float(np.mean(cov_list)),
        "final_coverage_ratio": float(cov_list[-1]),
        "avg_served_uts": float(np.mean(served_list)),
        "final_served_uts": int(info["covered_count"]),
        "final_unserved_uts": int(cfg.n_uts - info["covered_count"]),
        "avg_min_energy_norm": float(np.mean(life_list)),
        "final_min_energy_norm": float(life_list[-1]),
        "network_lifetime_steps": int(steps),
        "normalized_network_lifetime": float(steps / cfg.episode_steps),
        "episode_reward": float(reward),
        "cumulative_served_uts": int(np.sum(served_list)),
        "avg_active_comm_links": float(np.mean(links_list)),
        "final_active_comm_links": int(links_list[-1]),
        "avg_service_load_std": float(np.mean(load_std_list)),
        "final_service_load_std": float(load_std_list[-1]),
        "buffer_size": int(buffer_size),
    }
    row.update({k: float(v) for k, v in losses.items()})
    return row


def linear_exploration(ep, total, cfg):
    if total <= 1:
        return cfg.exploration_end
    return cfg.exploration_start + ep / (total - 1) * (cfg.exploration_end - cfg.exploration_start)


def run_training(
    algo,
    cfg,
    episodes,
    out_dir,
    seed=None,
    verbose=True,
    log_every=25,
    ckpt_every=1000,
    flush_every=25,
    fixed_layout=False,
    tag=None,
):
    """Train `algo`, periodically rewrite the per-episode metrics CSV (consistent schema, so partial
    runs are always valid), checkpoint the model, then run greedy eval. Returns the history df.

    `tag` (e.g. 'seed7') is appended to all output names so multiple runs (e.g. different seeds)
    coexist: results/<algo>_<tag>_training.csv, results/<algo>_<tag>_model/, etc."""
    seed = cfg.seed if seed is None else seed
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = algo if not tag else f"{algo}_{tag}"
    csv_path = out_dir / f"{stem}_training.csv"
    model_dir = out_dir / f"{stem}_model"

    env = MultiUAVCoverageEnv(cfg, seed=seed)
    raw, adj = env.reset(seed=seed)
    trainer = make_trainer(algo, cfg, raw.shape[1], ACTION_DIM)
    history = []

    for ep in range(episodes):
        raw, adj = env.reset(seed=seed if fixed_layout else seed + ep)
        trainer.reset_memories()
        eps = linear_exploration(ep, episodes, cfg)
        cov, life, served, links, load_std = [], [], [], [], []
        reward = 0.0
        loss_accum = []
        for step in range(cfg.episode_steps):
            acts, h_in, h_out = trainer.act(raw, adj, exploration=eps)
            nraw, nadj, r_cov, r_life, term, trunc, info = env.step(acts)
            trainer.store(raw, adj, h_in, acts, r_cov, r_life, nraw, nadj, h_out, term)
            if step % cfg.update_every == 0:
                ls = trainer.update()
                if ls:
                    loss_accum.append(ls)
            raw, adj = nraw, nadj
            cov.append(info["coverage_ratio"])
            life.append(info["min_energy_norm"])
            served.append(info["covered_count"])
            links.append(int(np.triu(info["adjacency"], k=1).sum()))
            load_std.append(float(np.std(info["service_load"])))
            reward += info["coverage_ratio"] + info["min_energy_norm"]
            if term or trunc:
                break
        losses = {}
        if loss_accum:
            for k in loss_accum[0]:
                losses[k] = float(np.mean([x[k] for x in loss_accum]))
        row = episode_row(
            ep + 1,
            eps,
            step + 1,
            cov,
            life,
            served,
            links,
            load_std,
            reward,
            info,
            trainer.buffer_size(),
            cfg,
            losses,
        )
        history.append(row)
        # rewrite the whole CSV periodically: one consistent schema (union of columns, NaN-filled),
        # so the file is always valid for plotting even if the run is interrupted.
        if (ep + 1) % flush_every == 0 or (ep + 1) == episodes:
            pd.DataFrame(history).to_csv(csv_path, index=False)
        if (ep + 1) % ckpt_every == 0:
            trainer.save(model_dir)
        if verbose and ((ep + 1) == 1 or (ep + 1) % log_every == 0 or (ep + 1) == episodes):
            print(
                f"[{algo}] ep {ep+1:05d}/{episodes} | cov {row['final_coverage_ratio']:.3f} "
                f"({row['final_served_uts']}/{cfg.n_uts}) | min_e {row['final_min_energy_norm']:.3f} "
                f"| life {row['normalized_network_lifetime']:.3f} | buf {row['buffer_size']}",
                flush=True,
            )
    trainer.save(model_dir)
    eval_log = evaluate(trainer, cfg, out_dir, algo, seeds=HELDOUT_SEEDS, file_stem=stem)
    pd.DataFrame(history).to_csv(out_dir / f"{stem}_training_full.csv", index=False)
    return trainer, pd.DataFrame(history), eval_log


def evaluate(trainer, cfg, out_dir, algo, seeds=HELDOUT_SEEDS, greedy=True, file_stem=None):
    """Greedy eval over several held-out seeds; write per-step trajectory CSV + summary CSV.
    The 'algo' column always stays `algo`; `file_stem` (default algo) controls the filenames."""
    out_dir = Path(out_dir)
    file_stem = file_stem or algo
    step_rows, summaries = [], []
    for sd in seeds:
        env = MultiUAVCoverageEnv(cfg, seed=sd)
        raw, adj = env.reset(seed=sd)
        trainer.reset_memories()
        cum = 0.0
        info = env.snapshot()
        for step in range(cfg.episode_steps):
            acts = trainer.greedy_actions(raw, adj) if greedy else trainer.act(raw, adj, 0.0)[0]
            raw, adj, r_cov, r_life, term, trunc, info = env.step(acts)
            cum += info["coverage_ratio"] + info["min_energy_norm"]
            step_rows.append(
                {
                    "algo": algo,
                    "test_seed": sd,
                    "step": step + 1,
                    "coverage_ratio": info["coverage_ratio"],
                    "served_uts": info["covered_count"],
                    "min_energy_norm": info["min_energy_norm"],
                    "mean_energy_norm": info["mean_energy_norm"],
                    "active_comm_links": int(np.triu(info["adjacency"], k=1).sum()),
                }
            )
            if term or trunc:
                break
        summaries.append(
            {
                "algo": algo,
                "test_seed": sd,
                "steps": step + 1,
                "final_coverage_ratio": info["coverage_ratio"],
                "final_served_uts": info["covered_count"],
                "final_min_energy_norm": info["min_energy_norm"],
                "normalized_network_lifetime": (step + 1) / cfg.episode_steps,
                "episode_reward": cum,
            }
        )
    pd.DataFrame(step_rows).to_csv(out_dir / f"{file_stem}_eval_steps.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / f"{file_stem}_eval_summary.csv", index=False)
    return pd.DataFrame(summaries)


def run_multiseed(algo, cfg, episodes, out_dir, seeds=(7, 17, 27), verbose=True, **kw):
    """Train `algo` once per seed -> results/<algo>_seed<S>_{training.csv,model,eval_summary.csv}.
    Returns a dict {seed: eval_summary_df}."""
    out = {}
    for s in seeds:
        if verbose:
            print(f"\n=== {algo} | seed {s} ===", flush=True)
        _, _, ev = run_training(
            algo, cfg, episodes, out_dir, seed=s, tag=f"seed{s}", verbose=verbose, **kw
        )
        out[s] = ev
    return out


# Exhaustive Search (random shooting) baseline -- evaluation only, no learning
def run_es(cfg, out_dir, seeds=HELDOUT_SEEDS, n_samples=2000, seed=7):
    """At each step, sample n_samples random joint actions, keep the one with the best weighted
    reward (paper uses 1e7; we use a tractable sample budget). Eval only; writes CSV, no model."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    step_rows, summaries = [], []
    for sd in seeds:
        env = MultiUAVCoverageEnv(cfg, seed=sd)
        env.reset(seed=sd)
        cum = 0.0
        info = env.snapshot()
        for step in range(cfg.episode_steps):
            cand = rng.integers(0, ACTION_DIM, size=(n_samples, cfg.n_uavs))
            cov_c, mine_c = env.score_candidates(cand)
            score = cfg.phi * cov_c + (1.0 - cfg.phi) * mine_c
            best = cand[int(np.argmax(score))]
            _, adj, r_cov, r_life, term, trunc, info = env.step(best)
            cum += info["coverage_ratio"] + info["min_energy_norm"]
            step_rows.append(
                {
                    "algo": "ES",
                    "test_seed": sd,
                    "step": step + 1,
                    "coverage_ratio": info["coverage_ratio"],
                    "served_uts": info["covered_count"],
                    "min_energy_norm": info["min_energy_norm"],
                    "mean_energy_norm": info["mean_energy_norm"],
                    "active_comm_links": int(np.triu(info["adjacency"], k=1).sum()),
                }
            )
            if term or trunc:
                break
        summaries.append(
            {
                "algo": "ES",
                "test_seed": sd,
                "steps": step + 1,
                "final_coverage_ratio": info["coverage_ratio"],
                "final_served_uts": info["covered_count"],
                "final_min_energy_norm": info["min_energy_norm"],
                "normalized_network_lifetime": (step + 1) / cfg.episode_steps,
                "episode_reward": cum,
            }
        )
    pd.DataFrame(step_rows).to_csv(out_dir / "ES_eval_steps.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "ES_eval_summary.csv", index=False)
    return pd.DataFrame(summaries)
