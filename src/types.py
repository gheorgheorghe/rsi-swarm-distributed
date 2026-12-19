"""Frozen dataclasses, types, and physical constants for Project B.

Matches docs/interfaces.md verbatim so baselines, falsify-oracle, and sweep-runner
plug in cleanly with zero API drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol
import numpy as np

RegimeId = Literal[
    "R1_nominal_connected",
    "R2_bursty_wind_downwash",
    "R3_extreme_blackout_attrition",
    "R4_adversarial_gust_partition",
]


@dataclass(frozen=True)
class SimConfig:
    # RF & array constants (inherited from Paper #2)
    f0_hz: float = 1.5e9
    c0_ms: float = 299_792_458.0
    n_drones: int = 24
    n_drop: int = 8
    attrit_step: int = 30
    n_steps: int = 120
    dt_s: float = 0.05
    n_substeps: int = 5
    box_xy_half_m: float = 8.0
    box_z_half_m: float = 3.0
    target_range_m: float = 80.0
    target_snr_lin: float = 10.0
    n_jammers: int = 3
    jammer_inr_lin: float = 1000.0
    sigma_pos_m: float = 0.0045
    sigma_vel_ms: float = 0.03
    sigma_base_rad: float = 0.04363323129985824   # rad(2.5 deg)
    sigma_hop_rad: float = 0.061086523819801536   # rad(3.5 deg)
    diag_load_sigma2: float = 0.5
    cmt_sigma_u: float = 0.008

    # Quadrotor 6-DOF & Leishman downwash
    mass_kg: float = 1.8
    gravity_ms2: float = 9.81
    a_max_ms2: float = 6.0
    drag_coeff_s1: float = 0.15
    air_rho_kgm3: float = 1.225
    rotor_disk_area_m2: float = 0.203
    rotor_fm: float = 0.72
    inertia_diag_kgm2: tuple[float, float, float] = (0.029, 0.029, 0.055)
    att_kp: float = 4.2
    att_kd: float = 0.65
    ant_lever_body_m: tuple[float, float, float] = (0.0, 0.0, -0.06)
    d_xy_m: float = 1.50
    d_z_m: float = 2.60
    r_prox_m: float = 4.00
    prox_sigma_pos_m: float = 0.02
    prox_sigma_vel_ms: float = 0.05
    downwash_r0_m: float = 0.35
    downwash_cexp: float = 0.14
    downwash_s0_m: float = 1.20
    downwash_k_m1: float = 0.049
    downwash_enabled: bool = True

    # Comms, wind & sync
    comm_range_m: float = 4.50
    ge_p_gb: float = 0.08
    packet_drop_prob: float = 0.20
    directed_loss: bool = False
    wind_corr_len_m: float = 12.0
    wind_phi: float = 0.90
    wind_amp_ms2: float = 2.0
    w_max_ms2: float = 2.5
    gust_spike_mult: float = 0.0          # >0 in R4 (e.g., 2.5 * w_max)
    force_partition_step: int | None = None  # e.g., 60 in R4

    # ISSf-HOCBF-QP
    hocbf_alpha1: float = 2.6
    hocbf_alpha2: float = 3.2
    coop_timeout_steps: int = 3
    safety_cache_ttl_steps: int = 16
    cohesion_cache_ttl_steps: int = 4

    # ADMM / Push-Sum Gossip
    admm_basis: Literal["taylor6", "nystrom6", "ruze_mvdr"] = "taylor6"
    admm_mode: Literal["dual_admm", "cheb_gossip", "push_sum_gossip", "hybrid"] = "push_sum_gossip"
    admm_rounds: int = 40
    admm_rho: float = 0.0714  # tuned to sqrt(mu_min*mu_max)/(N*sqrt(lam2*lam_max)) for dual_admm
    regime_id: RegimeId = "R2_bursty_wind_downwash"


@dataclass
class SwarmState6DOF:
    pos: np.ndarray          # (N, 3) float64, CG position (m)
    vel: np.ndarray          # (N, 3) float64, CG velocity (m/s)
    quat: np.ndarray         # (N, 4) float64, scalar-first Hamilton [qw,qx,qy,qz]
    omega: np.ndarray        # (N, 3) float64, body angular rate (rad/s)
    alive: np.ndarray        # (N,) bool
    thrust_n: np.ndarray     # (N,) float64, last rotor thrust (N)
    downwash_acc: np.ndarray # (N, 3) float64, last downwash perturbation (m/s^2)


@dataclass
class ControllerOutput:
    a_cmd: np.ndarray           # (N_alive, 3) float64, safe acceleration (m/s^2)
    qp_feasible: np.ndarray     # (N_alive,) bool, True iff slackless hard QP feasible
    qp_infeasible_count: int    # count of agents falling back to elastic slack
    max_slack: float            # max slack violation (0.0 if all hard feasible)
    prox_active_count: int      # number of neighbor pairs using r_prox fallback
    ctrl_time_ms: float         # wall-clock ms for this step


@dataclass
class BeamformerOutput:
    weights: np.ndarray         # (N_alive,) complex128, w^H a_s = 1
    bytes_exchanged: int        # total 1-hop payload bytes across all edges this step
    rounds_run: int
    consensus_residual: float   # max_i ||y_i - y_bar||_2 (or 0.0 for centralized)
    sinr_gap_vs_oracle_db: float | None  # optional diagnostic populated in runner
    bf_time_ms: float


@dataclass
class StepTelemetry:
    step: int
    t_s: float
    sinr_db: float
    min_euclid_m: float
    min_ellip_m: float
    max_quat_norm_err: float
    max_tilt_deg: float
    max_downwash_ms2: float
    sync_conn_frac: float
    avg_max_hop: float
    graph_lambda2: float
    qp_infeasible_count: int
    prox_active_count: int
    rotor_power_w: float
    bytes_exchanged: int
    consensus_residual: float
    pos_alive: np.ndarray       # (N_alive, 3) optional snapshot for viz
    pos_ant_alive: np.ndarray   # (N_alive, 3) optional snapshot for viz


@dataclass
class RolloutResult:
    method: str
    regime_id: RegimeId
    seed: int
    sinr_post_mean_db: float
    sinr_post_p10_db: float
    sinr_vs_oracle_gap_db: float
    min_euclid_m: float
    min_ellip_m: float
    safe_euclid: bool           # min_euclid_m >= 1.50
    safe_ellip: bool            # min_ellip_m >= 1.50
    qp_infeasible_total: int
    prox_activations_total: int
    sync_conn_pct: float
    avg_max_hop: float
    max_quat_norm_err: float
    rotor_energy_kj: float
    maneuver_effort: float
    nyquist_q_psl_dbc: float
    nyquist_a_psl_dbc: float
    beamwidth_deg: float
    aperture_d_m: float
    mean_bytes_per_step: float
    mean_ctrl_ms: float
    mean_bf_ms: float
    peak_mem_mb: float
    telemetry: list[StepTelemetry] = field(default_factory=list)


class FlightController(Protocol):
    def compute(
        self,
        *,
        step: int,
        state: SwarmState6DOF,
        idx_alive: np.ndarray,
        pos_init: np.ndarray,
        hops: np.ndarray,
        local_cache: list[dict[int, tuple[np.ndarray, np.ndarray, int, int]]],
        prox_neighbors: list[list[tuple[np.ndarray, np.ndarray]]],
        cfg: SimConfig,
    ) -> ControllerOutput: ...


class Beamformer(Protocol):
    def compute(
        self,
        *,
        p_ant: np.ndarray,
        z_axes: np.ndarray,
        hops: np.ndarray,
        parent: np.ndarray,
        adj_lossy: np.ndarray,
        target_uv: tuple[float, float],
        jammers_est: list[tuple[float, float]],
        cfg: SimConfig,
        rng_comms: np.random.Generator | None = None,
    ) -> BeamformerOutput: ...
