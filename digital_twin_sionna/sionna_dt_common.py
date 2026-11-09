"""Sionna digital-twin environment for the GADC paper experiments.

This module is intentionally isolated from the ideal simulator in ``gadc_common.py``.
It reuses the same trainer objects (especially ``GADCTrainer.update``) and only
replaces the environment's coverage/observation model with ray-traced link metrics.
"""

from __future__ import annotations

import importlib
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gadc_common as G  # noqa: E402


LIGHT_SPEED = 299_792_458.0
DEFAULT_DT_HELDOUT_SEEDS = tuple(range(200000, 200010))
REGION_PRESETS = {
    # Sionna's Munich example scene covers the Frauenkirche/Marienplatz area.
    # The official coverage-map example points a transmitter at [40, 80, 1.5],
    # which falls in the open plaza-like region used for the paper's Fig. 11.
    "munich_open_plaza": dict(
        scene_name="munich", xy_center_x=40.0, xy_center_y=80.0, xy_span_x=120.0, xy_span_y=120.0
    ),
    "munich_open_plaza_small": dict(
        scene_name="munich", xy_center_x=40.0, xy_center_y=80.0, xy_span_x=80.0, xy_span_y=80.0
    ),
    # Wider core-area deployment: UTs/UAVs are spread over adjacent streets and
    # plazas instead of being concentrated in the same open square. This reduces
    # the artificial all-LoS all-UAV interference pattern of the single-plaza setup.
    "munich_scattered_core": dict(
        scene_name="munich", xy_center_x=40.0, xy_center_y=80.0, xy_span_x=300.0, xy_span_y=240.0
    ),
    "munich_core": dict(
        scene_name="munich", xy_center_x=0.0, xy_center_y=0.0, xy_span_x=200.0, xy_span_y=200.0
    ),
}


def dbm_to_w(dbm: float) -> float:
    return 10.0 ** ((float(dbm) - 30.0) / 10.0)


def lin_to_db(x, floor: float = 1e-30):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=float), floor))


def w_to_dbm(x, floor: float = 1e-30):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=float), floor)) + 30.0


def pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def apply_region_preset(cfg):
    region = getattr(cfg, "deployment_region", None)
    if not region:
        return cfg
    if region not in REGION_PRESETS:
        known = ", ".join(sorted(REGION_PRESETS))
        raise ValueError(f"Unknown deployment_region={region!r}. Known presets: {known}")
    return replace(cfg, **REGION_PRESETS[region])


@dataclass
class DigitalTwinConfig(G.SimulationConfig):
    """Ray-tracing and mobility settings for the digital-twin simulator."""

    n_uavs: int = 5
    n_uts: int = 40
    episode_steps: int = 60
    comm_radius: float = 120.0
    move_step: float = 10.0
    local_obs_only: bool = True
    warmup: int = 500
    batch_size: int = 64

    # Sionna scene and geometry.
    channel_backend: str = "sionna"  # "sionna" for experiments, "free_space" for local smoke tests.
    scene_name: str = "munich"
    scene_path: Optional[str] = None
    deployment_region: Optional[str] = None
    xy_center_x: float = 0.0
    xy_center_y: float = 0.0
    xy_span_x: float = 200.0
    xy_span_y: float = 200.0
    uav_init_mode: str = "uniform"  # "uniform" or "separated_from_uts"
    uav_init_margin_m: float = 12.0
    uav_init_spacing_m: float = 45.0
    uav_ut_min_distance_m: float = 120.0
    ut_avoid_exclusion_zone: bool = False
    ut_exclusion_center_x: float = 40.0
    ut_exclusion_center_y: float = 80.0
    ut_exclusion_span_x: float = 120.0
    ut_exclusion_span_y: float = 120.0
    ut_distribution: str = "uniform"  # "uniform" or "clustered"
    n_ut_clusters: int = 4
    ut_cluster_std_m: float = 18.0
    ut_cluster_min_separation_m: float = 55.0
    ut_cluster_zone: str = "full"  # "full", "east", "west", "north", or "south"
    ut_cluster_zone_fraction: float = 0.45
    uav_altitude_m: float = 100.0
    ut_height_m: float = 1.5

    # Link budget and ray-tracing settings.
    carrier_frequency_hz: float = 3.5e9
    bandwidth_hz: float = 20e6
    fft_size: int = 64
    tx_power_dbm: float = 30.0
    noise_density_dbm_hz: float = -174.0
    noise_figure_db: float = 0.0
    coverage_metric: str = "sinr"  # "sinr", "snr", or "rx_power"
    sinr_threshold_db: float = 10.0
    observation_sinr_threshold_db: float = 0.0
    rx_power_threshold_dbm: float = -95.0
    observation_rx_power_threshold_dbm: float = -105.0
    launch_rays: int = 1_000_000
    max_reflection_depth: int = 3
    max_diffraction_depth: int = 3
    normalize_delays: bool = True
    raytrace_seed: int = 41
    channel_refresh_every: int = 1

    # Sionna antenna/path options. Omnidirectional antennas avoid adding an
    # unreported beam-control assumption to the navigation experiment.
    tx_pattern: str = "iso"
    rx_pattern: str = "iso"
    tx_polarization: str = "V"
    rx_polarization: str = "V"
    synthetic_array: bool = True
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = True
    diffraction: bool = True
    edge_diffraction: bool = False

    # UT mobility is inherited but left disabled by default for the paper's
    # static-layout digital-twin comparison.
    ut_mobility: bool = False
    # Cross-episode layout continuity. If positive, UTs are sampled randomly
    # only for the first episode and then jittered within this radius at reset.
    # This keeps each episode static while avoiding a fully new UT map every ep.
    inter_episode_ut_jitter_m: float = 0.0
    # Lifetime reward credit assignment. "global_min" preserves the paper-style
    # network lifetime signal; "mixed" adds each UAV's own residual energy so
    # the lifetime branch can identify which agent is spending too much energy.
    lifetime_reward_mode: str = "global_min"  # "global_min", "local_energy", or "mixed"
    lifetime_local_weight: float = 0.35
    observation_profile: str = "graph_rich"  # "basic_local" or "graph_rich"
    include_channel_obs: bool = True
    channel_obs_top_k: int = 5
    channel_obs_db_scale: float = 30.0


def ut_exclusion_bounds(cfg: DigitalTwinConfig):
    if not getattr(cfg, "ut_avoid_exclusion_zone", False):
        return None
    sx = max(float(getattr(cfg, "ut_exclusion_span_x", 0.0)), 0.0)
    sy = max(float(getattr(cfg, "ut_exclusion_span_y", 0.0)), 0.0)
    if sx <= 0.0 or sy <= 0.0:
        return None
    cx = float(getattr(cfg, "ut_exclusion_center_x", 0.0))
    cy = float(getattr(cfg, "ut_exclusion_center_y", 0.0))
    return (cx - sx / 2.0, cx + sx / 2.0, cy - sy / 2.0, cy + sy / 2.0)


def ut_exclusion_mask(xy: np.ndarray, cfg: DigitalTwinConfig) -> np.ndarray:
    bounds = ut_exclusion_bounds(cfg)
    xy = np.asarray(xy)
    if bounds is None:
        return np.zeros(xy.shape[0], dtype=bool)
    xmin, xmax, ymin, ymax = bounds
    return (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)


def ut_distribution(cfg: DigitalTwinConfig) -> str:
    dist = str(getattr(cfg, "ut_distribution", "uniform")).lower()
    aliases = {
        "cluster": "clustered",
        "clusters": "clustered",
        "hotspot": "clustered",
        "hotspots": "clustered",
    }
    dist = aliases.get(dist, dist)
    if dist not in {"uniform", "clustered"}:
        raise ValueError("ut_distribution must be 'uniform' or 'clustered'.")
    return dist


def observation_profile(cfg: DigitalTwinConfig) -> str:
    profile = str(getattr(cfg, "observation_profile", "graph_rich")).lower()
    aliases = {
        "minimal": "basic_local",
        "local_minimal": "basic_local",
        "maddpg_local_minimal": "basic_local",
        "rich": "graph_rich",
        "rich_local": "graph_rich",
        "gadc_graph_rich": "graph_rich",
    }
    profile = aliases.get(profile, profile)
    if profile not in {"basic_local", "graph_rich"}:
        raise ValueError("observation_profile must be 'basic_local' or 'graph_rich'.")
    return profile


def uses_channel_observation_features(cfg: DigitalTwinConfig) -> bool:
    return observation_profile(cfg) == "graph_rich" and bool(
        getattr(cfg, "include_channel_obs", True)
    )


def observation_feature_names(cfg: DigitalTwinConfig) -> Sequence[str]:
    if observation_profile(cfg) == "basic_local":
        return [
            "uav_x_norm",
            "uav_y_norm",
            "energy_norm",
            "load_frac",
            "nearest_ut_dx_norm",
            "nearest_ut_dy_norm",
        ]
    names = [
        "uav_x_norm",
        "uav_y_norm",
        "energy_norm",
        "load_frac",
        "served_frac_by_this_uav",
        "observable_frac_sinr_ge_obs_threshold",
        "served_centroid_dx_norm",
        "served_centroid_dy_norm",
        "observable_centroid_dx_norm",
        "observable_centroid_dy_norm",
        "nearest_ut_dx_norm",
        "nearest_ut_dy_norm",
    ]
    if uses_channel_observation_features(cfg):
        names += [
            "serviceable_frac_sinr_ge_threshold",
            "unserved_serviceable_frac",
            "serviceable_centroid_dx_norm",
            "serviceable_centroid_dy_norm",
            "unserved_serviceable_centroid_dx_norm",
            "unserved_serviceable_centroid_dy_norm",
            "best_link_margin_norm",
            "topk_link_margin_norm",
            "mean_observable_link_margin_norm",
            "best_signal_dominance_norm",
            "topk_signal_dominance_norm",
            "mean_observable_interference_dbm_norm",
        ]
    if not getattr(cfg, "local_obs_only", False):
        names += [
            "neighbor_degree_frac",
            "neighbor_centroid_dx_norm",
            "neighbor_centroid_dy_norm",
            "neighbor_energy_mean_norm",
        ]
    return names


class FreeSpaceChannel:
    """Tiny analytic channel used only for syntax/smoke tests without Sionna."""

    def __init__(self, cfg: DigitalTwinConfig):
        self.cfg = cfg

    def compute_gain(
        self, uav_xyz: np.ndarray, ut_xyz: np.ndarray, seed: Optional[int] = None
    ) -> np.ndarray:
        del seed
        d = pairwise_dist(ut_xyz, uav_xyz)
        wavelength = LIGHT_SPEED / self.cfg.carrier_frequency_hz
        gain = (wavelength / (4.0 * math.pi * np.maximum(d, 1.0))) ** 2
        return gain.astype(np.float64)


class SionnaRTChannel:
    """Version-tolerant wrapper around Sionna RT.

    Newer Sionna RT uses ``PathSolver``. Sionna 0.18 exposes similar components
    and commonly computes paths through ``scene.compute_paths``. The wrapper
    tries the new path first and falls back to the legacy scene method.
    """

    def __init__(self, cfg: DigitalTwinConfig):
        self.cfg = cfg
        self.sionna = importlib.import_module("sionna")
        self.rt = importlib.import_module("sionna.rt")
        self.scene = self._load_scene()
        self._set_frequency()
        self._configure_arrays()
        self.path_solver = self.rt.PathSolver() if hasattr(self.rt, "PathSolver") else None
        self.tx_objs = []
        self.rx_objs = []

    def _load_scene(self):
        scene_ref = self.cfg.scene_path
        if scene_ref is None:
            scene_pkg = getattr(self.rt, "scene", None)
            scene_ref = (
                getattr(scene_pkg, self.cfg.scene_name, self.cfg.scene_name)
                if scene_pkg
                else self.cfg.scene_name
            )
        try:
            return self.rt.load_scene(scene_ref, merge_shapes=True)
        except TypeError:
            return self.rt.load_scene(scene_ref)

    def _set_frequency(self):
        try:
            self.scene.frequency = self.cfg.carrier_frequency_hz
        except Exception:
            pass

    def _configure_arrays(self):
        pa = self.rt.PlanarArray
        common = dict(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5)
        try:
            self.scene.tx_array = pa(
                pattern=self.cfg.tx_pattern, polarization=self.cfg.tx_polarization, **common
            )
            self.scene.rx_array = pa(
                pattern=self.cfg.rx_pattern, polarization=self.cfg.rx_polarization, **common
            )
        except TypeError:
            self.scene.tx_array = pa(num_rows=1, num_cols=1, pattern=self.cfg.tx_pattern)
            self.scene.rx_array = pa(num_rows=1, num_cols=1, pattern=self.cfg.rx_pattern)

    def _remove_devices(self):
        for obj in [*self.tx_objs, *self.rx_objs]:
            try:
                self.scene.remove(obj.name)
            except Exception:
                pass
        self.tx_objs = []
        self.rx_objs = []

    def _make_point(self, xyz: Sequence[float]):
        point = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        if not hasattr(self.rt, "PathSolver"):
            return point
        try:
            mi = importlib.import_module("mitsuba")
            return mi.Point3f(*point)
        except Exception:
            return point

    def _ensure_devices(self, n_uavs: int, n_uts: int):
        if len(self.tx_objs) == n_uavs and len(self.rx_objs) == n_uts:
            return
        self._remove_devices()
        tx_cls, rx_cls = self.rt.Transmitter, self.rt.Receiver
        for i in range(n_uavs):
            name = f"uav_tx_{i}"
            kwargs = dict(name=name, position=self._make_point((0.0, 0.0, self.cfg.uav_altitude_m)))
            try:
                tx = tx_cls(display_radius=2.0, **kwargs)
            except TypeError:
                tx = tx_cls(**kwargs)
            self.scene.add(tx)
            self.tx_objs.append(tx)
        for m in range(n_uts):
            name = f"ut_rx_{m}"
            kwargs = dict(name=name, position=self._make_point((0.0, 0.0, self.cfg.ut_height_m)))
            try:
                rx = rx_cls(display_radius=1.0, **kwargs)
            except TypeError:
                rx = rx_cls(**kwargs)
            self.scene.add(rx)
            self.rx_objs.append(rx)

    def _update_positions(self, uav_xyz: np.ndarray, ut_xyz: np.ndarray):
        self._ensure_devices(uav_xyz.shape[0], ut_xyz.shape[0])
        for obj, xyz in zip(self.tx_objs, uav_xyz):
            obj.position = self._make_point(xyz)
            try:
                obj.look_at(self._make_point((xyz[0], xyz[1], self.cfg.ut_height_m)))
            except Exception:
                pass
        for obj, xyz in zip(self.rx_objs, ut_xyz):
            obj.position = self._make_point(xyz)

    def _solve_paths_new(self, seed: int):
        kwargs = dict(
            scene=self.scene,
            max_depth=max(self.cfg.max_reflection_depth, self.cfg.max_diffraction_depth),
            max_num_paths_per_src=self.cfg.launch_rays,
            samples_per_src=self.cfg.launch_rays,
            synthetic_array=self.cfg.synthetic_array,
            los=self.cfg.los,
            specular_reflection=self.cfg.specular_reflection,
            diffuse_reflection=self.cfg.diffuse_reflection,
            refraction=self.cfg.refraction,
            diffraction=self.cfg.diffraction,
            edge_diffraction=self.cfg.edge_diffraction,
            seed=seed,
        )
        try:
            return self.path_solver(**kwargs)
        except TypeError:
            for key in (
                "edge_diffraction",
                "diffraction",
                "samples_per_src",
                "max_num_paths_per_src",
            ):
                kwargs.pop(key, None)
            return self.path_solver(**kwargs)

    def _solve_paths_legacy(self, seed: int):
        kwargs = dict(
            max_depth=max(self.cfg.max_reflection_depth, self.cfg.max_diffraction_depth),
            num_samples=self.cfg.launch_rays,
            los=self.cfg.los,
            reflection=self.cfg.specular_reflection,
            diffraction=self.cfg.diffraction,
            scattering=self.cfg.diffuse_reflection,
            method="fibonacci",
            seed=seed,
        )
        variants = [
            kwargs,
            {k: v for k, v in kwargs.items() if k not in ("method",)},
            {k: v for k, v in kwargs.items() if k not in ("method", "seed")},
            dict(max_depth=kwargs["max_depth"]),
        ]
        last = None
        for kw in variants:
            try:
                return self.scene.compute_paths(**kw)
            except TypeError as exc:
                last = exc
        raise last

    def _solve_paths(self, seed: int):
        if self.path_solver is not None:
            return self._solve_paths_new(seed)
        if not hasattr(self.scene, "compute_paths"):
            raise RuntimeError(
                "This Sionna RT installation exposes neither PathSolver nor scene.compute_paths()."
            )
        return self._solve_paths_legacy(seed)

    def _subcarrier_frequencies(self):
        scs = self.cfg.bandwidth_hz / self.cfg.fft_size
        if hasattr(self.rt, "subcarrier_frequencies"):
            return self.rt.subcarrier_frequencies(self.cfg.fft_size, scs)
        try:
            ofdm_utils = importlib.import_module("sionna.ofdm")
            if hasattr(ofdm_utils, "subcarrier_frequencies"):
                return ofdm_utils.subcarrier_frequencies(self.cfg.fft_size, scs)
        except Exception:
            pass
        return (np.arange(self.cfg.fft_size) - self.cfg.fft_size // 2) * scs

    @staticmethod
    def _to_numpy(x):
        return x.numpy() if hasattr(x, "numpy") else np.asarray(x)

    @staticmethod
    def _reduce_power_to_links(p: np.ndarray) -> np.ndarray:
        """Reduce Sionna path/CFR power tensors to [num_rx, num_tx]."""

        p = np.asarray(p)
        if p.ndim == 7:  # Sionna 0.17 CIR: [batch, rx, rx_ant, tx, tx_ant, path, time]
            keep = (1, 3)
        elif p.ndim == 6:  # Newer CIR/CFR: [rx, rx_ant, tx, tx_ant, path/time, time/subcarrier]
            keep = (0, 2)
        elif p.ndim == 5:  # [rx, rx_ant, tx, tx_ant, path] or similar
            keep = (0, 2)
        elif p.ndim == 4:  # [rx, tx, path, time]
            keep = (0, 1)
        elif p.ndim == 3:  # [rx, tx, path]
            keep = (0, 1)
        elif p.ndim == 2:
            return p
        else:
            raise ValueError(
                f"Unsupported Sionna channel tensor rank {p.ndim} with shape {p.shape}"
            )
        axes = tuple(ax for ax in range(p.ndim) if ax not in keep)
        return p.sum(axis=axes)

    def _gain_from_paths(self, paths) -> np.ndarray:
        if self.cfg.fft_size > 1 and hasattr(paths, "cfr"):
            freqs = self._subcarrier_frequencies()
            try:
                h = paths.cfr(
                    frequencies=freqs,
                    normalize=False,
                    normalize_delays=self.cfg.normalize_delays,
                    out_type="numpy",
                )
                return self._reduce_power_to_links(np.abs(np.asarray(h)) ** 2)
            except Exception:
                pass
        try:
            a, _ = paths.cir(normalize_delays=self.cfg.normalize_delays, out_type="numpy")
        except TypeError:
            a, _ = paths.cir(
                los=self.cfg.los,
                reflection=self.cfg.specular_reflection,
                diffraction=self.cfg.diffraction,
                scattering=self.cfg.diffuse_reflection,
            )
        return self._reduce_power_to_links(np.abs(self._to_numpy(a)) ** 2)

    def compute_gain(
        self, uav_xyz: np.ndarray, ut_xyz: np.ndarray, seed: Optional[int] = None
    ) -> np.ndarray:
        self._update_positions(uav_xyz, ut_xyz)
        paths = self._solve_paths(self.cfg.raytrace_seed if seed is None else seed)
        gain = np.asarray(self._gain_from_paths(paths), dtype=np.float64)
        n_uts, n_uavs = ut_xyz.shape[0], uav_xyz.shape[0]
        if gain.shape == (n_uavs, n_uts):
            gain = gain.T
        if gain.shape != (n_uts, n_uavs):
            gain = np.reshape(gain, (n_uts, n_uavs))
        gain[~np.isfinite(gain)] = 0.0
        return np.maximum(gain, 0.0)


class SionnaDigitalTwinEnv:
    """Multi-UAV environment with Sionna ray-traced UAV-UT links."""

    def __init__(self, cfg: DigitalTwinConfig, seed: Optional[int] = None):
        self.cfg = apply_region_preset(cfg)
        self.rng = np.random.default_rng(cfg.seed if seed is None else seed)
        self.t = 0
        backend = self.cfg.channel_backend.lower()
        self.channel = (
            FreeSpaceChannel(self.cfg) if backend == "free_space" else SionnaRTChannel(self.cfg)
        )
        self._adj = None

    @property
    def x_min(self):
        return self.cfg.xy_center_x - self.cfg.xy_span_x / 2.0

    @property
    def x_max(self):
        return self.cfg.xy_center_x + self.cfg.xy_span_x / 2.0

    @property
    def y_min(self):
        return self.cfg.xy_center_y - self.cfg.xy_span_y / 2.0

    @property
    def y_max(self):
        return self.cfg.xy_center_y + self.cfg.xy_span_y / 2.0

    def _random_xy(self, n: int) -> np.ndarray:
        x = self.rng.uniform(self.x_min, self.x_max, size=n)
        y = self.rng.uniform(self.y_min, self.y_max, size=n)
        return np.stack([x, y], axis=1)

    def _random_xy_in_bounds(
        self, n: int, xmin: float, xmax: float, ymin: float, ymax: float
    ) -> np.ndarray:
        x = self.rng.uniform(xmin, xmax, size=n)
        y = self.rng.uniform(ymin, ymax, size=n)
        return np.stack([x, y], axis=1)

    def _ut_cluster_zone(self) -> str:
        zone = str(getattr(self.cfg, "ut_cluster_zone", "full")).lower()
        aliases = {
            "all": "full",
            "whole": "full",
            "right": "east",
            "left": "west",
            "top": "north",
            "bottom": "south",
        }
        zone = aliases.get(zone, zone)
        if zone not in {"full", "east", "west", "north", "south"}:
            raise ValueError(
                "ut_cluster_zone must be one of 'full', 'east', 'west', 'north', or 'south'."
            )
        return zone

    def _random_cluster_center_xy(self, n: int) -> np.ndarray:
        zone = self._ut_cluster_zone()
        if zone == "full":
            return self._random_uniform_ut_xy(n)

        frac = float(getattr(self.cfg, "ut_cluster_zone_fraction", 0.45))
        frac = min(max(frac, 0.10), 1.0)
        xmin, xmax = self.x_min, self.x_max
        ymin, ymax = self.y_min, self.y_max
        if zone == "east":
            xmin = self.x_max - frac * (self.x_max - self.x_min)
        elif zone == "west":
            xmax = self.x_min + frac * (self.x_max - self.x_min)
        elif zone == "north":
            ymin = self.y_max - frac * (self.y_max - self.y_min)
        elif zone == "south":
            ymax = self.y_min + frac * (self.y_max - self.y_min)

        xy = self._random_xy_in_bounds(n, xmin, xmax, ymin, ymax)
        bad = ut_exclusion_mask(xy, self.cfg)
        attempts = 0
        while bad.any() and attempts < 100:
            xy[bad] = self._random_xy_in_bounds(int(bad.sum()), xmin, xmax, ymin, ymax)
            bad = ut_exclusion_mask(xy, self.cfg)
            attempts += 1
        if bad.any():
            xy[bad] = self._random_uniform_ut_xy(int(bad.sum()))
        return xy

    def _uav_init_mode(self) -> str:
        mode = str(getattr(self.cfg, "uav_init_mode", "uniform")).lower()
        aliases = {
            "random": "uniform",
            "separate": "separated_from_uts",
            "separated": "separated_from_uts",
            "far": "separated_from_uts",
            "far_from_uts": "separated_from_uts",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"uniform", "separated_from_uts"}:
            raise ValueError("uav_init_mode must be 'uniform' or 'separated_from_uts'.")
        return mode

    def _line_uav_candidate(
        self, side: str, center: float, spacing: float, margin: float
    ) -> np.ndarray:
        idx = np.arange(self.cfg.n_uavs, dtype=float) - (self.cfg.n_uavs - 1) / 2.0
        if side in {"west", "east"}:
            x = self.x_min + margin if side == "west" else self.x_max - margin
            y = np.clip(center + idx * spacing, self.y_min + margin, self.y_max - margin)
            return np.stack([np.full(self.cfg.n_uavs, x), y], axis=1)
        y = self.y_min + margin if side == "south" else self.y_max - margin
        x = np.clip(center + idx * spacing, self.x_min + margin, self.x_max - margin)
        return np.stack([x, np.full(self.cfg.n_uavs, y)], axis=1)

    def _random_separated_uav_xy(self, n: int) -> np.ndarray:
        if n != self.cfg.n_uavs:
            return self._random_xy(n)
        if not hasattr(self, "ut_pos") or self.ut_pos is None or len(self.ut_pos) == 0:
            return self._random_xy(n)

        margin = max(float(getattr(self.cfg, "uav_init_margin_m", 12.0)), 0.0)
        margin = min(
            margin,
            max((self.x_max - self.x_min) / 2.0 - 1e-3, 0.0),
            max((self.y_max - self.y_min) / 2.0 - 1e-3, 0.0),
        )
        spacing = max(float(getattr(self.cfg, "uav_init_spacing_m", 45.0)), 1.0)
        if getattr(self.cfg, "comm_radius", 0.0) > 0.0:
            spacing = min(spacing, 0.65 * float(self.cfg.comm_radius))
        x_usable = max((self.x_max - self.x_min) - 2.0 * margin, 1.0)
        y_usable = max((self.y_max - self.y_min) - 2.0 * margin, 1.0)
        denom = max(n - 1, 1)
        x_spacing = min(spacing, x_usable / denom)
        y_spacing = min(spacing, y_usable / denom)

        def feasible_centers(lo: float, hi: float, spacing_value: float) -> np.ndarray:
            half_span = denom * spacing_value / 2.0
            c_min, c_max = lo + margin + half_span, hi - margin - half_span
            if c_min > c_max:
                return np.asarray([(lo + hi) / 2.0], dtype=float)
            return np.linspace(c_min, c_max, num=7)

        x_centers = feasible_centers(self.x_min, self.x_max, x_spacing)
        y_centers = feasible_centers(self.y_min, self.y_max, y_spacing)
        candidates = []
        for y in y_centers:
            candidates.append(self._line_uav_candidate("west", float(y), y_spacing, margin))
            candidates.append(self._line_uav_candidate("east", float(y), y_spacing, margin))
        for x in x_centers:
            candidates.append(self._line_uav_candidate("south", float(x), x_spacing, margin))
            candidates.append(self._line_uav_candidate("north", float(x), x_spacing, margin))

        best_xy, best_score = None, -np.inf
        min_required = max(float(getattr(self.cfg, "uav_ut_min_distance_m", 0.0)), 0.0)
        for xy in candidates:
            d_ut = pairwise_dist(xy, self.ut_pos)
            min_ut = float(d_ut.min())
            mean_ut = float(d_ut.mean())
            d_uav = pairwise_dist(xy, xy)
            d_uav = d_uav + np.eye(n) * 1e9
            nearest_neighbor = float(d_uav.min(axis=1).mean()) if n > 1 else 0.0
            shortfall = max(0.0, min_required - min_ut)
            score = min_ut + 0.05 * mean_ut + 0.01 * nearest_neighbor - 2.0 * shortfall
            if score > best_score:
                best_xy, best_score = xy, score
        return np.asarray(best_xy, dtype=float)

    def _random_uav_xy(self, n: int) -> np.ndarray:
        if self._uav_init_mode() == "separated_from_uts":
            return self._random_separated_uav_xy(n)
        return self._random_xy(n)

    def _random_ut_xy(self, n: int) -> np.ndarray:
        if ut_distribution(self.cfg) == "clustered":
            return self._random_clustered_ut_xy(n)
        return self._random_uniform_ut_xy(n)

    def _random_uniform_ut_xy(self, n: int) -> np.ndarray:
        xy = self._random_xy(n)
        bad = ut_exclusion_mask(xy, self.cfg)
        attempts = 0
        while bad.any() and attempts < 100:
            xy[bad] = self._random_xy(int(bad.sum()))
            bad = ut_exclusion_mask(xy, self.cfg)
            attempts += 1
        if bad.any():
            # Extremely unlikely for the Munich presets. Push remaining points
            # through the nearest exclusion boundary instead of leaving them in
            # the open plaza.
            xmin, xmax, ymin, ymax = ut_exclusion_bounds(self.cfg)
            pts = xy[bad]
            dist = np.stack(
                [pts[:, 0] - xmin, xmax - pts[:, 0], pts[:, 1] - ymin, ymax - pts[:, 1]], axis=1
            )
            side = np.argmin(dist, axis=1)
            eps = 1e-3
            pts[side == 0, 0] = xmin - eps
            pts[side == 1, 0] = xmax + eps
            pts[side == 2, 1] = ymin - eps
            pts[side == 3, 1] = ymax + eps
            pts[:, 0] = np.clip(pts[:, 0], self.x_min, self.x_max)
            pts[:, 1] = np.clip(pts[:, 1], self.y_min, self.y_max)
            xy[bad] = pts
        return xy

    def _random_cluster_centers(self, k: int) -> np.ndarray:
        k = max(1, int(k))
        min_sep = max(float(getattr(self.cfg, "ut_cluster_min_separation_m", 0.0)), 0.0)
        centers = []
        attempts = 0
        while len(centers) < k and attempts < 500:
            cand = self._random_cluster_center_xy(1)[0]
            if not centers:
                centers.append(cand)
            else:
                d = np.linalg.norm(np.asarray(centers) - cand[None, :], axis=1)
                if float(d.min()) >= min_sep:
                    centers.append(cand)
            attempts += 1
        while len(centers) < k:
            centers.append(self._random_uniform_ut_xy(1)[0])
        return np.asarray(centers, dtype=float)

    def _cluster_labels(self, n: int, k: int) -> np.ndarray:
        k = max(1, min(int(k), max(int(n), 1)))
        counts = np.full(k, n // k, dtype=int)
        counts[: n % k] += 1
        labels = np.repeat(np.arange(k), counts)
        self.rng.shuffle(labels)
        return labels.astype(int)

    def _sample_clustered_uts(self, centers: np.ndarray, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels, dtype=int)
        centers = np.asarray(centers, dtype=float)
        std = max(float(getattr(self.cfg, "ut_cluster_std_m", 18.0)), 1e-3)
        xy = centers[labels] + self.rng.normal(0.0, std, size=(labels.shape[0], 2))
        xy[:, 0] = np.clip(xy[:, 0], self.x_min, self.x_max)
        xy[:, 1] = np.clip(xy[:, 1], self.y_min, self.y_max)
        bad = ut_exclusion_mask(xy, self.cfg)
        attempts = 0
        while bad.any() and attempts < 50:
            xy[bad] = centers[labels[bad]] + self.rng.normal(0.0, std, size=(int(bad.sum()), 2))
            xy[:, 0] = np.clip(xy[:, 0], self.x_min, self.x_max)
            xy[:, 1] = np.clip(xy[:, 1], self.y_min, self.y_max)
            bad = ut_exclusion_mask(xy, self.cfg)
            attempts += 1
        if bad.any():
            xy[bad] = self._random_uniform_ut_xy(int(bad.sum()))
        return xy

    def _random_clustered_ut_xy(self, n: int) -> np.ndarray:
        k = max(1, min(int(getattr(self.cfg, "n_ut_clusters", 4)), max(int(n), 1)))
        centers = self._random_cluster_centers(k)
        labels = self._cluster_labels(n, k)
        self.ut_cluster_centers = centers
        self.ut_cluster_labels = labels
        return self._sample_clustered_uts(centers, labels)

    def _jitter_xy(self, xy: np.ndarray, max_radius: float) -> np.ndarray:
        if max_radius <= 0.0:
            return xy.copy()
        theta = self.rng.uniform(0.0, 2.0 * math.pi, size=xy.shape[0])
        radius = max_radius * np.sqrt(self.rng.uniform(0.0, 1.0, size=xy.shape[0]))
        delta = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
        out = xy + delta
        out[:, 0] = np.clip(out[:, 0], self.x_min, self.x_max)
        out[:, 1] = np.clip(out[:, 1], self.y_min, self.y_max)
        return out

    def _jitter_ut_xy(self, xy: np.ndarray, max_radius: float) -> np.ndarray:
        out = self._jitter_xy(xy, max_radius)
        bad = ut_exclusion_mask(out, self.cfg)
        if bad.any():
            out[bad] = xy[bad]
        bad = ut_exclusion_mask(out, self.cfg)
        if bad.any():
            out[bad] = self._random_uniform_ut_xy(int(bad.sum()))
        return out

    def _jitter_clustered_ut_xy(self, max_radius: float) -> np.ndarray:
        centers = np.asarray(self.ut_cluster_centers, dtype=float)
        labels = np.asarray(self.ut_cluster_labels, dtype=int)
        old_centers = centers.copy()
        centers = self._jitter_ut_xy(centers, max_radius)
        center_delta = centers[labels] - old_centers[labels]
        out = self._jitter_ut_xy(self.ut_pos + center_delta, max_radius)
        bad = ut_exclusion_mask(out, self.cfg)
        if bad.any():
            out[bad] = self._sample_clustered_uts(centers, labels)[bad]
        self.ut_cluster_centers = centers
        return out

    def _uav_xyz(self) -> np.ndarray:
        z = np.full((self.cfg.n_uavs, 1), self.cfg.uav_altitude_m)
        return np.concatenate([self.uav_pos, z], axis=1)

    def _ut_xyz(self) -> np.ndarray:
        z = np.full((self.cfg.n_uts, 1), self.cfg.ut_height_m)
        return np.concatenate([self.ut_pos, z], axis=1)

    def reset(self, seed: Optional[int] = None, allow_inter_episode_jitter: bool = True):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.t = 0
        separated_uavs = self._uav_init_mode() == "separated_from_uts"
        if not separated_uavs:
            self.uav_pos = self._random_uav_xy(c.n_uavs)
        jitter_uts = (
            allow_inter_episode_jitter
            and c.inter_episode_ut_jitter_m > 0.0
            and hasattr(self, "ut_pos")
            and self.ut_pos.shape == (c.n_uts, 2)
        )
        jitter_clusters = (
            jitter_uts
            and ut_distribution(c) == "clustered"
            and hasattr(self, "ut_cluster_centers")
            and hasattr(self, "ut_cluster_labels")
            and self.ut_cluster_labels.shape[0] == c.n_uts
        )
        if jitter_clusters:
            self.ut_pos = self._jitter_clustered_ut_xy(c.inter_episode_ut_jitter_m)
        elif jitter_uts:
            self.ut_pos = self._jitter_ut_xy(self.ut_pos, c.inter_episode_ut_jitter_m)
        else:
            self.ut_pos = self._random_ut_xy(c.n_uts)
        self.ut_home = self.ut_pos.copy()
        if separated_uavs:
            self.uav_pos = self._random_uav_xy(c.n_uavs)
        if c.energy_heterogeneity > 0.0:
            self.energy = c.init_energy * self.rng.uniform(
                1 - c.energy_heterogeneity, 1 + c.energy_heterogeneity, size=c.n_uavs
            )
        else:
            self.energy = np.full(c.n_uavs, c.init_energy, dtype=float)
        self._adj = self._compute_adj()
        self._refresh_channel(force=True)
        return self.observations(), self.adjacency()

    def _compute_adj(self):
        d = pairwise_dist(self.uav_pos, self.uav_pos)
        adj = d <= self.cfg.comm_radius
        np.fill_diagonal(adj, True)
        return adj.astype(np.float32)

    def adjacency(self):
        if self._adj is None:
            self._adj = self._compute_adj()
        return self._adj

    def _noise_w(self) -> float:
        noise_dbm = (
            self.cfg.noise_density_dbm_hz
            + 10.0 * math.log10(self.cfg.bandwidth_hz)
            + self.cfg.noise_figure_db
        )
        return dbm_to_w(noise_dbm)

    def _coverage_metric(self):
        metric = str(getattr(self.cfg, "coverage_metric", "sinr")).lower()
        if metric not in {"sinr", "snr", "rx_power"}:
            raise ValueError("coverage_metric must be one of 'sinr', 'snr', or 'rx_power'.")
        return metric

    def _link_metric_db(self) -> np.ndarray:
        metric = self._coverage_metric()
        if metric == "sinr":
            return self.sinr_db
        if metric == "snr":
            return self.snr_db
        return self.rx_power_dbm

    def _service_threshold_db(self) -> float:
        return (
            self.cfg.rx_power_threshold_dbm
            if self._coverage_metric() == "rx_power"
            else self.cfg.sinr_threshold_db
        )

    def _observation_threshold_db(self) -> float:
        return (
            self.cfg.observation_rx_power_threshold_dbm
            if self._coverage_metric() == "rx_power"
            else self.cfg.observation_sinr_threshold_db
        )

    def _refresh_channel(self, force: bool = False):
        if not force and self.t % max(int(self.cfg.channel_refresh_every), 1) != 0:
            return
        seed = self.cfg.raytrace_seed + self.t
        self.channel_gain = self.channel.compute_gain(self._uav_xyz(), self._ut_xyz(), seed=seed)
        tx_power = dbm_to_w(self.cfg.tx_power_dbm)
        self.rx_power_w = tx_power * self.channel_gain
        noise_w = self._noise_w()
        interference = self.rx_power_w.sum(axis=1, keepdims=True) - self.rx_power_w
        self.sinr = self.rx_power_w / np.maximum(interference + noise_w, 1e-30)
        self.snr = self.rx_power_w / np.maximum(noise_w, 1e-30)
        self.sinr_db = lin_to_db(self.sinr)
        self.snr_db = lin_to_db(self.snr)
        self.rx_power_dbm = w_to_dbm(self.rx_power_w)
        self.link_metric_db = self._link_metric_db()
        self.served_by, self.load = self._assign()

    def _assign(self):
        alive = self.energy > 0.0
        metric_db = self._link_metric_db()
        cand = (metric_db >= self._service_threshold_db()) & alive[None, :]
        served = np.full(self.cfg.n_uts, -1, dtype=int)
        if cand.any():
            energy_bonus = 0.25 * (self.energy / max(self.cfg.init_energy, 1e-9))
            score = np.where(cand, metric_db + energy_bonus[None, :], -1e12)
            best = np.argmax(score, axis=1)
            valid = cand[np.arange(self.cfg.n_uts), best]
            served[valid] = best[valid]
        load = np.bincount(served[served >= 0], minlength=self.cfg.n_uavs).astype(float)
        return served, load

    def _move_uts(self):
        c = self.cfg
        d = self.rng.uniform(-1.0, 1.0, size=(c.n_uts, 2))
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        step = self.rng.uniform(0.0, c.ut_move_step, size=(c.n_uts, 1))
        new = self.ut_pos + d * step
        off = new - self.ut_home
        dist = np.linalg.norm(off, axis=1, keepdims=True)
        far = (dist > c.ut_move_radius).ravel()
        new[far] = self.ut_home[far] + off[far] / dist[far] * c.ut_move_radius
        self.ut_pos[:, 0] = np.clip(new[:, 0], self.x_min, self.x_max)
        self.ut_pos[:, 1] = np.clip(new[:, 1], self.y_min, self.y_max)
        bad = ut_exclusion_mask(self.ut_pos, c)
        if bad.any():
            self.ut_pos[bad] = self.ut_home[bad]

    def _norm_xy(self, xy: np.ndarray) -> np.ndarray:
        span = np.array([self.cfg.xy_span_x, self.cfg.xy_span_y], dtype=float)
        lo = np.array([self.x_min, self.y_min], dtype=float)
        return (xy - lo) / span

    def _norm_db_feature(self, value: float) -> float:
        scale = max(float(self.cfg.channel_obs_db_scale), 1e-6)
        return float(np.clip(value / scale, -2.0, 2.0))

    @staticmethod
    def _topk_mean(values: np.ndarray, k: int) -> float:
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return 0.0
        k = max(1, min(int(k), values.size))
        return float(np.partition(values, -k)[-k:].mean())

    @staticmethod
    def _norm_dbm_feature(value_dbm: float, lo: float = -130.0, hi: float = -40.0) -> float:
        clipped = float(np.clip(value_dbm, lo, hi))
        return 2.0 * (clipped - lo) / (hi - lo) - 1.0

    def observations(self):
        c = self.cfg
        adj = self.adjacency()
        up, tp = self.uav_pos, self.ut_pos
        if c.obs_pos_noise > 0.0:
            up = self.uav_pos + self.rng.normal(0.0, c.obs_pos_noise, size=self.uav_pos.shape)
            tp = self.ut_pos + self.rng.normal(0.0, c.obs_pos_noise, size=self.ut_pos.shape)
        d = pairwise_dist(tp, up)
        rows = []
        profile = observation_profile(c)
        use_channel_obs = uses_channel_observation_features(c)
        link_metric_db = self._link_metric_db()
        service_threshold_db = self._service_threshold_db()
        observation_threshold_db = self._observation_threshold_db()
        for i in range(c.n_uavs):
            pos = up[i]
            svc = self.served_by == i
            obs = link_metric_db[:, i] >= observation_threshold_db
            nb = adj[i].astype(bool).copy()
            nb[i] = False

            def centroid_offset(mask, pts):
                span = np.array([c.xy_span_x, c.xy_span_y], dtype=float)
                return (pts[mask].mean(axis=0) - pos) / span if mask.any() else np.zeros(2)

            nearest = tp[np.argmin(d[:, i])] if c.n_uts > 0 else pos
            nearest_offset = (nearest - pos) / np.array([c.xy_span_x, c.xy_span_y])
            if profile == "basic_local":
                feats = [
                    self._norm_xy(pos),
                    [self.energy[i] / c.init_energy],
                    [self.load[i] / max(c.n_uts, 1)],
                    nearest_offset,
                ]
                rows.append(np.concatenate(feats))
                continue

            nb_off = (
                (up[nb].mean(axis=0) - pos) / np.array([c.xy_span_x, c.xy_span_y])
                if nb.any()
                else np.zeros(2)
            )
            nb_e = (self.energy[nb] / c.init_energy).mean() if nb.any() else 0.0
            serviceable = link_metric_db[:, i] >= service_threshold_db
            unserved_serviceable = serviceable & (self.served_by < 0)
            feats = [
                self._norm_xy(pos),
                [self.energy[i] / c.init_energy],
                [self.load[i] / max(c.n_uts, 1)],
                [svc.mean()],
                [obs.mean()],
                centroid_offset(svc, tp),
                centroid_offset(obs, tp),
                nearest_offset,
            ]
            if use_channel_obs:
                link_margin = link_metric_db[:, i] - service_threshold_db
                other_power = (
                    np.delete(self.rx_power_w, i, axis=1)
                    if c.n_uavs > 1
                    else np.zeros((c.n_uts, 0))
                )
                best_other_w = other_power.max(axis=1) if other_power.size else np.zeros(c.n_uts)
                dominance_db = w_to_dbm(self.rx_power_w[:, i]) - w_to_dbm(best_other_w)
                interference_w = (
                    self.rx_power_w.sum(axis=1) - self.rx_power_w[:, i] + self._noise_w()
                )
                interference_dbm = w_to_dbm(interference_w)
                top_k = max(int(c.channel_obs_top_k), 1)
                feats += [
                    [serviceable.mean()],
                    [unserved_serviceable.mean()],
                    centroid_offset(serviceable, tp),
                    centroid_offset(unserved_serviceable, tp),
                    [self._norm_db_feature(float(np.max(link_margin)))],
                    [self._norm_db_feature(self._topk_mean(link_margin, top_k))],
                    [self._norm_db_feature(float(link_margin[obs].mean()) if obs.any() else 0.0)],
                    [self._norm_db_feature(float(np.max(dominance_db)))],
                    [self._norm_db_feature(self._topk_mean(dominance_db, top_k))],
                    [
                        self._norm_dbm_feature(
                            float(interference_dbm[obs].mean())
                            if obs.any()
                            else float(w_to_dbm(self._noise_w()))
                        )
                    ],
                ]
            if not c.local_obs_only:
                feats += [[nb.sum() / max(c.n_uavs - 1, 1)], nb_off, [nb_e]]
            rows.append(np.concatenate(feats))
        return np.asarray(rows, dtype=np.float32)

    def _rewards(self, covered: int):
        c = self.cfg
        if c.coverage_reward == "global":
            r_cov = np.full(c.n_uavs, covered / max(c.n_uts, 1), dtype=np.float32)
        else:
            r_cov = (self.load * c.n_uavs / max(c.n_uts, 1)).astype(np.float32)
        r_life = self._life_rewards()
        return r_cov, r_life

    def _life_rewards(self):
        c = self.cfg
        init_energy = max(float(c.init_energy), 1e-9)
        own_energy = (self.energy / init_energy).astype(np.float32)
        min_energy = float(self.energy.min() / init_energy)
        mode = str(getattr(c, "lifetime_reward_mode", "global_min")).lower()
        if mode in {"global_min", "global", "min"}:
            return np.full(c.n_uavs, min_energy, dtype=np.float32)
        if mode in {"local_energy", "local", "own_energy", "own"}:
            return own_energy
        if mode == "mixed":
            local_weight = float(np.clip(getattr(c, "lifetime_local_weight", 0.35), 0.0, 1.0))
            return ((1.0 - local_weight) * min_energy + local_weight * own_energy).astype(
                np.float32
            )
        raise ValueError("lifetime_reward_mode must be 'global_min', 'local_energy', or 'mixed'.")

    def step(self, actions):
        c = self.cfg
        if c.ut_mobility and self.t % c.ut_move_every == 0:
            self._move_uts()
        actions = np.asarray(actions, dtype=int)
        alive = self.energy > 0.0
        move = G.ACTIONS[actions] * c.move_step
        move[~alive] = 0.0
        old = self.uav_pos.copy()
        self.uav_pos[:, 0] = np.clip(self.uav_pos[:, 0] + move[:, 0], self.x_min, self.x_max)
        self.uav_pos[:, 1] = np.clip(self.uav_pos[:, 1] + move[:, 1], self.y_min, self.y_max)
        disp = np.linalg.norm(self.uav_pos - old, axis=1)
        if self.t % c.comm_every == 0:
            self._adj = self._compute_adj()
        self._refresh_channel(force=False)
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

    def _info(self, covered: int, adj: np.ndarray) -> Dict:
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
            "sinr_db": self.sinr_db.copy(),
            "snr_db": self.snr_db.copy(),
            "rx_power_dbm": self.rx_power_dbm.copy(),
            "link_metric_db": self.link_metric_db.copy(),
            "coverage_metric": self._coverage_metric(),
            "lifetime_reward_mode": c.lifetime_reward_mode,
            "lifetime_local_weight": float(c.lifetime_local_weight),
            "ut_distribution": ut_distribution(c),
            "ut_cluster_zone": self._ut_cluster_zone(),
            "uav_init_mode": self._uav_init_mode(),
            "uav_ut_min_distance_m": float(pairwise_dist(self.uav_pos, self.ut_pos).min()),
            "ut_cluster_centers": (
                self.ut_cluster_centers.copy() if hasattr(self, "ut_cluster_centers") else None
            ),
            "observation_profile": observation_profile(c),
            "channel_gain": self.channel_gain.copy(),
            "rx_power_w": self.rx_power_w.copy(),
        }

    def snapshot(self):
        self.served_by, self.load = self._assign()
        return self._info(int(np.sum(self.served_by >= 0)), self.adjacency())


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def linear_exploration(ep: int, total: int, cfg: DigitalTwinConfig) -> float:
    return G.linear_exploration(ep, total, cfg)


def save_digital_twin_model(trainer, cfg: DigitalTwinConfig, folder, raw_dim: int, action_dim: int):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.net.state_dict(), folder / "model.pt")
    meta = {
        "algo": trainer.name,
        "raw_dim": int(raw_dim),
        "action_dim": int(action_dim),
        "cfg": asdict(cfg),
        "note": "Load with load_digital_twin_model(); cfg has Sionna-specific fields.",
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def load_digital_twin_model(folder, device=G.DEVICE):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    cfg = DigitalTwinConfig(**meta["cfg"])
    trainer = G.make_trainer(meta["algo"], cfg, meta["raw_dim"], meta["action_dim"], device=device)
    state = torch.load(folder / "model.pt", map_location=device)
    trainer.net.load_state_dict(state, strict=False)
    trainer.tgt.load_state_dict(state, strict=False)
    return trainer, cfg, meta


def clone_trainer_for_config(
    trainer, algo: str, cfg: DigitalTwinConfig, raw_dim: Optional[int] = None, device=G.DEVICE
):
    """Copy learned weights into a trainer whose config may have a different N/M.

    GADC's shared network weights are independent of the number of UAV nodes, but
    the trainer's recurrent hidden-state tensor is sized from ``cfg.n_uavs``.
    This helper is for the paper's 5-UAV training to 10-UAV testing transfer.
    """

    cfg = apply_region_preset(cfg)
    raw_dim = trainer.raw_dim if raw_dim is None else int(raw_dim)
    cloned = G.make_trainer(algo, cfg, raw_dim, trainer.action_dim, device=device)
    cloned.net.load_state_dict(trainer.net.state_dict(), strict=False)
    cloned.tgt.load_state_dict(trainer.tgt.state_dict(), strict=False)
    return cloned


def run_training(
    algo: str,
    cfg: DigitalTwinConfig,
    episodes: int,
    out_dir,
    seed: Optional[int] = None,
    verbose: bool = True,
    log_every: int = 25,
    ckpt_every: int = 100,
    flush_every: int = 10,
    fixed_layout: bool = False,
    tag: Optional[str] = None,
    eval_seeds: Sequence[int] = DEFAULT_DT_HELDOUT_SEEDS,
    eval_cfg: Optional[DigitalTwinConfig] = None,
):
    """Train a ``gadc_common`` trainer on the Sionna digital-twin environment.

    ``cfg`` controls the training environment. Pass ``eval_cfg`` to train with a
    faster ray-tracing setup and run the final held-out evaluation with a
    higher-fidelity Sionna configuration.
    """

    cfg = apply_region_preset(cfg)
    seed = cfg.seed if seed is None else seed
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = algo if not tag else f"{algo}_{tag}"
    csv_path = out_dir / f"{stem}_training.csv"
    model_dir = out_dir / f"{stem}_model"

    env = SionnaDigitalTwinEnv(cfg, seed=seed)
    raw, adj = env.reset(seed=seed, allow_inter_episode_jitter=False)
    trainer = G.make_trainer(algo, cfg, raw.shape[1], G.ACTION_DIM)
    history = []

    for ep in range(episodes):
        if ep > 0:
            raw, adj = env.reset(
                seed=seed if fixed_layout else seed + ep,
                allow_inter_episode_jitter=not fixed_layout,
            )
        trainer.reset_memories()
        eps = linear_exploration(ep, episodes, cfg)
        cov, life, served, links, load_std = [], [], [], [], []
        reward = 0.0
        loss_accum = []
        info = env.snapshot()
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
        row = G.episode_row(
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
        if (ep + 1) % flush_every == 0 or (ep + 1) == episodes:
            pd.DataFrame(history).to_csv(csv_path, index=False)
        if (ep + 1) % ckpt_every == 0:
            save_digital_twin_model(trainer, cfg, model_dir, raw.shape[1], G.ACTION_DIM)
        if verbose and ((ep + 1) == 1 or (ep + 1) % log_every == 0 or (ep + 1) == episodes):
            print(
                f"[{algo}/sionna] ep {ep+1:05d}/{episodes} | eps {eps:.3f} "
                f"| avg_cov {row['avg_coverage_ratio']:.3f} ({row['avg_served_uts']:.1f}/{cfg.n_uts}) "
                f"| final_cov {row['final_coverage_ratio']:.3f} ({row['final_served_uts']}/{cfg.n_uts}) "
                f"| min_e {row['final_min_energy_norm']:.3f} | life {row['normalized_network_lifetime']:.3f} "
                f"| buf {row['buffer_size']}",
                flush=True,
            )
    save_digital_twin_model(trainer, cfg, model_dir, raw.shape[1], G.ACTION_DIM)
    final_eval_cfg = cfg if eval_cfg is None else apply_region_preset(eval_cfg)
    eval_log = evaluate(trainer, final_eval_cfg, out_dir, algo, seeds=eval_seeds, file_stem=stem)
    pd.DataFrame(history).to_csv(out_dir / f"{stem}_training_full.csv", index=False)
    return trainer, pd.DataFrame(history), eval_log


def evaluate(
    trainer,
    cfg: DigitalTwinConfig,
    out_dir,
    algo: str,
    seeds: Iterable[int] = DEFAULT_DT_HELDOUT_SEEDS,
    greedy: bool = True,
    file_stem: Optional[str] = None,
):
    cfg = apply_region_preset(cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    file_stem = file_stem or algo
    step_rows, summaries = [], []
    for sd in seeds:
        env = SionnaDigitalTwinEnv(cfg, seed=sd)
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


def run_multiseed(
    algo: str,
    cfg: DigitalTwinConfig,
    episodes: int,
    out_dir,
    seeds: Sequence[int] = (7, 17),
    verbose: bool = True,
    **kw,
):
    cfg = apply_region_preset(cfg)
    out = {}
    for s in seeds:
        if verbose:
            print(f"\n=== {algo} Sionna digital twin | seed {s} ===", flush=True)
        _, _, ev = run_training(
            algo, cfg, episodes, out_dir, seed=s, tag=f"seed{s}", verbose=verbose, **kw
        )
        out[s] = ev
    return out


def plot_deployment(
    info: Dict, cfg: DigitalTwinConfig, ax=None, title: str = "Sionna digital twin deployment"
):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    cfg = apply_region_preset(cfg)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 5.6))
    ut = info["ut_pos"]
    uav = info["uav_pos"]
    served = info["served_by"] >= 0
    adj = info["adjacency"]
    ax.scatter(ut[~served, 0], ut[~served, 1], s=18, c="tab:red", label="unserved UT", alpha=0.8)
    ax.scatter(ut[served, 0], ut[served, 1], s=18, c="tab:green", label="served UT", alpha=0.8)
    centers = info.get("ut_cluster_centers")
    if centers is not None:
        centers = np.asarray(centers)
        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            s=130,
            marker="x",
            c="black",
            linewidths=2.0,
            label="UT hotspot center",
        )
    ax.scatter(
        uav[:, 0],
        uav[:, 1],
        s=86,
        marker="^",
        c="tab:blue",
        edgecolors="white",
        linewidths=0.8,
        label="UAV",
    )
    for i in range(cfg.n_uavs):
        for j in range(i + 1, cfg.n_uavs):
            if adj[i, j] > 0.5:
                ax.plot(
                    [uav[i, 0], uav[j, 0]],
                    [uav[i, 1], uav[j, 1]],
                    color="tab:red",
                    alpha=0.35,
                    linewidth=1.0,
                )
    bounds = ut_exclusion_bounds(cfg)
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
        ax.add_patch(
            Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                fill=True,
                facecolor="tab:orange",
                alpha=0.08,
                edgecolor="tab:orange",
                linestyle="--",
                linewidth=1.5,
                label="UT excluded plaza",
            )
        )
    ax.set_xlim(cfg.xy_center_x - cfg.xy_span_x / 2, cfg.xy_center_x + cfg.xy_span_x / 2)
    ax.set_ylim(cfg.xy_center_y - cfg.xy_span_y / 2, cfg.xy_center_y + cfg.xy_span_y / 2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="best")
    return ax


def _read_ply_xy(path: Path) -> Optional[np.ndarray]:
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                return None
            text = line.decode("latin1").strip()
            header.append(text)
            if text == "end_header":
                break
        if not any("binary_little_endian" in h for h in header):
            return None
        vertex_lines = [h for h in header if h.startswith("element vertex")]
        if not vertex_lines:
            return None
        n_vertices = int(vertex_lines[0].split()[-1])
        props = []
        in_vertex = False
        for h in header:
            if h.startswith("element vertex"):
                in_vertex = True
                continue
            if h.startswith("element face"):
                in_vertex = False
                continue
            if in_vertex and h.startswith("property"):
                props.append(h.split()[1])
        n_float = sum(1 for p in props if p == "float")
        if n_float < 3:
            return None
        data = f.read(n_vertices * n_float * 4)
    arr = np.frombuffer(data, dtype="<f4", count=n_vertices * n_float).reshape(n_vertices, n_float)
    return arr[:, :2].astype(np.float32)


@lru_cache(maxsize=2)
def _munich_mesh_xy(mesh_dir: str) -> np.ndarray:
    pieces = []
    for path in Path(mesh_dir).glob("*.ply"):
        xy = _read_ply_xy(path)
        if xy is not None and len(xy):
            pieces.append(xy)
    if not pieces:
        raise FileNotFoundError(f"No readable Munich PLY meshes found under {mesh_dir}")
    return np.concatenate(pieces, axis=0)


def plot_munich_region(cfg: DigitalTwinConfig, ax=None, sample_points: int = 250_000):
    """Top-view sanity plot for the selected Munich deployment window."""

    import matplotlib.pyplot as plt
    import sionna.rt as rt
    from matplotlib.patches import Rectangle

    cfg = apply_region_preset(cfg)
    scene_ref = Path(getattr(rt.scene, "munich")).resolve()
    mesh_dir = scene_ref.parent / "meshes"
    xy = _munich_mesh_xy(str(mesh_dir))
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 6.6))
    if len(xy) > sample_points:
        rng = np.random.default_rng(0)
        xy_plot = xy[rng.choice(len(xy), size=sample_points, replace=False)]
    else:
        xy_plot = xy
    ax.scatter(xy_plot[:, 0], xy_plot[:, 1], s=0.08, c="0.2", alpha=0.25)
    rect = Rectangle(
        (cfg.xy_center_x - cfg.xy_span_x / 2.0, cfg.xy_center_y - cfg.xy_span_y / 2.0),
        cfg.xy_span_x,
        cfg.xy_span_y,
        fill=False,
        edgecolor="tab:red",
        linewidth=2.0,
        label=f"{cfg.deployment_region or 'custom'} window",
    )
    ax.add_patch(rect)
    bounds = ut_exclusion_bounds(cfg)
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
        ax.add_patch(
            Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                fill=True,
                facecolor="tab:orange",
                alpha=0.10,
                edgecolor="tab:orange",
                linestyle="--",
                linewidth=1.8,
                label="UT excluded plaza",
            )
        )
    ax.plot(cfg.xy_center_x, cfg.xy_center_y, marker="x", color="tab:red", markersize=9, mew=2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Sionna Munich top view and deployment window")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="best")
    return ax


def region_camera(
    cfg: DigitalTwinConfig,
    name: str = "region_camera",
    distance: Optional[float] = None,
    height: Optional[float] = None,
):
    """Create an oblique Sionna camera aimed at the selected deployment window."""

    import sionna.rt as rt

    cfg = apply_region_preset(cfg)
    max_span = max(cfg.xy_span_x, cfg.xy_span_y)
    distance = max(220.0, 1.15 * max_span) if distance is None else distance
    height = max(220.0, 0.90 * max_span) if height is None else height
    look_at = (cfg.xy_center_x, cfg.xy_center_y, 20.0)
    position = (cfg.xy_center_x - distance, cfg.xy_center_y - 0.85 * distance, height)
    return rt.Camera(name=name, position=position, look_at=look_at)


def render_3d_scene(
    env: SionnaDigitalTwinEnv,
    cfg: Optional[DigitalTwinConfig] = None,
    num_samples: int = 64,
    resolution: Tuple[int, int] = (900, 650),
    show_devices: bool = True,
):
    """Render a static 3D view of the Sionna scene with current UAV/UT devices."""

    if not isinstance(env.channel, SionnaRTChannel):
        raise ValueError("3D rendering requires channel_backend='sionna'.")
    cfg = env.cfg if cfg is None else apply_region_preset(cfg)
    cam = region_camera(cfg)
    return env.channel.scene.render(
        camera=cam,
        show_devices=show_devices,
        num_samples=num_samples,
        resolution=resolution,
        fov=45,
    )


def save_3d_scene(
    env: SionnaDigitalTwinEnv,
    filename,
    cfg: Optional[DigitalTwinConfig] = None,
    num_samples: int = 64,
    resolution: Tuple[int, int] = (1200, 800),
    show_devices: bool = True,
):
    """Save a static 3D render of the current Sionna scene."""

    if not isinstance(env.channel, SionnaRTChannel):
        raise ValueError("3D rendering requires channel_backend='sionna'.")
    cfg = env.cfg if cfg is None else apply_region_preset(cfg)
    cam = region_camera(cfg)
    env.channel.scene.render_to_file(
        camera=cam,
        filename=str(filename),
        show_devices=show_devices,
        num_samples=num_samples,
        resolution=resolution,
        fov=45,
    )
    return Path(filename)


def preview_3d_scene(
    env: SionnaDigitalTwinEnv,
    resolution: Tuple[int, int] = (900, 650),
    show_devices: bool = True,
    show_orientations: bool = False,
    clip_at: Optional[float] = None,
):
    """Open Sionna's interactive 3D viewer for the current scene.

    In a Jupyter cell, make the returned object the last expression so the
    widget is displayed.
    """

    if not isinstance(env.channel, SionnaRTChannel):
        raise ValueError("3D preview requires channel_backend='sionna'.")
    return env.channel.scene.preview(
        show_devices=show_devices,
        show_orientations=show_orientations,
        resolution=resolution,
        clip_at=clip_at,
        fov=45,
    )
