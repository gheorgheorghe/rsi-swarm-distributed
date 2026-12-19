# Project B Frozen Interfaces & Benchmark Contract

**Status:** Frozen Wave 1 Contract (`projb-lit-physics`)  
**Repository:** `/home/gheorghe/.gemini/antigravity/scratch/rsi-swarm-distributed/`  
**Physics Charter:** [physics_charter.md](file:///home/gheorghe/.gemini/antigravity/scratch/rsi-swarm-distributed/docs/physics_charter.md)

---

## 1. Frozen Repository Layout & Worker Ownership

```
rsi-swarm-distributed/
├── docs/
│   ├── physics_charter.md           # [projb-lit-physics] Governing equations & theorems
│   └── interfaces.md                # [projb-lit-physics] This contract
├── src/
│   ├── __init__.py                  # [sim-core]
│   ├── types.py                     # [sim-core] Frozen dataclasses & constants
│   ├── quadrotor_6dof.py            # [sim-core] 6-DOF quaternion + SO(3) + Leishman downwash
│   ├── comm_channel.py              # [sim-core] Gilbert-Elliott, Cholesky wind, LCA sync tree
│   ├── issf_hocbf_qp.py             # [sim-core] Certified ISSf-HOCBF-QP + r_prox fallback
│   ├── admm_beamformer.py           # [sim-core] Dual Consensus ADMM & Push-Sum Gossip MVDR+CMT
│   └── runner.py                    # [sim-core] Coupled 120-step rollout loop (RNG-separated)
├── baselines/
│   ├── __init__.py                  # [baselines]
│   └── controllers.py               # [baselines] 4 strongest fair baselines
├── tests/
│   └── test_falsification_oracle.py # [falsify-oracle] Independent analytical & breakdown tests
├── benchmarks/
│   └── run_sweeps.py                # [sweep-runner] 4 regimes x n=30 paired seeds -> metrics.json
├── results/
│   └── metrics.json                 # [sweep-runner] Canonical reproducible receipt
└── reports/
    ├── build_report.py              # [viz-report] Carbon Graphite Plotly HTML generator
    └── distributed_admm_issf_report.html  # [viz-report] Self-contained interactive study
```

---

## 2. RNG Separation Contract

To guarantee paired variance reduction and prevent cross-subsystem RNG pollution when comparing algorithms on the same seed `s`, `runner.py` MUST derive three independent child generators via `np.random.SeedSequence`:

```python
ss = np.random.SeedSequence(seed)
ss_flight, ss_rf, ss_comms = ss.spawn(3)
rng_flight = np.random.default_rng(ss_flight)  # init formation, attrition anchor, spatial wind, gust spikes
rng_rf     = np.random.default_rng(ss_rf)      # target/jammer trajectories, 4 Hz DOA noise, LCA clock phases, RTK pos noise
rng_comms  = np.random.default_rng(ss_comms)   # Gilbert-Elliott transitions, directed link flips, gossip schedule noise
```

- Baseline and proposed methods running on `(regime_id, seed)` MUST receive identical initial positions, attrition IDs, target/jammer paths, wind draws, and link loss traces.
- Controller/beamformer internals must be deterministic given observed packets (zero unseeded `np.random` globals).

---

## 3. Core Dataclasses (`src/types.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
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
```

---

## 4. Module API Signatures

### 4.1 `src/quadrotor_6dof.py`
```python
def quat_to_rotmat(q: np.ndarray) -> np.ndarray: ...         # (..., 4) -> (..., 3, 3)
def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray: ... # Hamilton scalar-first
def quat_exp_integrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray: ...
def accel_to_desired_attitude(a_cmd: np.ndarray, mass_kg: float, g: float) -> tuple[np.ndarray, float]:
    """Returns (R_des (3,3), thrust_cmd_n clamped to [0, 2*m*g])."""
def antenna_positions_and_axes(state: SwarmState6DOF, lever_body: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (p_ant (N,3), z_body_world (N,3))."""
def compute_downwash_accel(state: SwarmState6DOF, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Returns (f_dw (N,3) m/s^2, tau_dw (N,3) N*m) using Leishman momentum-theory wake."""
def step_quadrotor_6dof(
    state: SwarmState6DOF,
    a_cmd_alive: np.ndarray,
    wind_alive: np.ndarray,
    cfg: SimConfig,
) -> tuple[SwarmState6DOF, float, float, float]:
    """Integrates n_substeps with exact quat exp-map; returns (state, step_energy_j, min_euclid, min_ellip)."""
def exact_steering_vec_6dof(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    uv: tuple[float, float],
    range_m: float | None,
    k0: float,
) -> np.ndarray: ...
def compute_nyquist_psl_db(
    p_ant: np.ndarray,
    w_vec: np.ndarray,
    target_uv: tuple[float, float],
    k0: float,
    lambda_m: float,
    grid_n: int = 141,
) -> tuple[float, float, float]:
    """Returns (quiescent_psl_dbc, adaptive_psl_dbc, beamwidth_deg)."""
```

### 4.2 `src/comm_channel.py`
```python
def update_gilbert_elliott(
    ge_bad: np.ndarray, p_drop: float, p_gb: float, directed: bool, rng: np.random.Generator
) -> np.ndarray: ...
def step_spatial_wind_cholesky(
    wind_state: np.ndarray, pos_alive: np.ndarray, cfg: SimConfig, step: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact K_ij = exp(-||p_i-p_j||/L_c) Cholesky OU step + Regime 4 gust spike if configured."""
def build_lossy_graph_and_sync_tree(
    pos_alive: np.ndarray, ge_bad_alive: np.ndarray, cfg: SimConfig, step: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Returns (adj_lossy (Na,Na), hops (Na,), parent (Na,), root_idx, lambda2_L)."""
def sample_lca_clock_phases(
    hops: np.ndarray, parent: np.ndarray, cfg: SimConfig, rng: np.random.Generator
) -> np.ndarray: ...
def make_isotropic_3d_template(n: int, radius_xy: float = 4.5, z_half: float = 1.85, d_xy: float = 1.50, d_z: float = 2.60, seed: int = 0) -> np.ndarray: ...
```

### 4.3 `src/issf_hocbf_qp.py`
```python
def solve_issf_hocbf_qp_agent(
    p_i: np.ndarray,
    v_i: np.ndarray,
    a_nom_i: np.ndarray,
    nbr_packets: list[tuple[np.ndarray, np.ndarray, int, bool]],  # (p_j, v_j, age_steps, prox_active)
    cfg: SimConfig,
) -> tuple[np.ndarray, bool, float, int]:
    """Returns (a_safe (3,), hard_feasible, max_slack, prox_active_count)."""
def compute_local_flock_nominal(
    p_i: np.ndarray, v_i: np.ndarray, z_init_i: float, nbrs_cohesion: list[tuple[np.ndarray, np.ndarray, int]], cfg: SimConfig
) -> np.ndarray: ...
```

### 4.4 `src/admm_beamformer.py`
```python
def build_local_cmt_factors(
    p_ant: np.ndarray,
    hops: np.ndarray,
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (U (Na, R_tot), d_diag (Na,), c_coh (Na,)) computed strictly row-locally (zero N x N)."""
def solve_consensus_admm_mvdr(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    hops: np.ndarray,
    adj_lossy: np.ndarray,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
    rng_comms: np.random.Generator | None = None,
) -> BeamformerOutput:
    """Zero global N x N assembly. Supports admm_mode in {'dual_admm','cheb_gossip','push_sum_gossip','hybrid'}."""
```

### 4.5 `baselines/controllers.py` (4 Strongest Fair Baselines)
All baselines expose a unified method factory returning `(ControllerOutput, BeamformerOutput)` using the **exact same** 6-DOF plant, downwash, spatial wind, clock error, and paired RNG streams:

| Method Key | Control / Safety Filter | Beamformer | Role in Study |
| :--- | :--- | :--- | :--- |
| `"proposed_admm_issf"` | Local Flock + **Certified ISSf-HOCBF-QP** + `r_prox = 4.0 m` | **One-Hop Consensus ADMM / Push-Sum MVDR+CMT** | Project B proposed solution |
| `"CentralizedOracleMVDR"` | Centralized CM/DM + **Certified ISSf-HOCBF-QP** (true state) | Centralized exact `N x N` Ruze-Exact MVDR+CMT | Upper-bound RF oracle (shows `< 1e-3 dB` gap!) |
| `"Paper2NonISSfHOCBF"` | Local Flock + **Paper #2 4-pass alternating non-ISSf HOCBF** (no `r_prox`) | Centralized Ruze-Exact MVDR+CMT | Direct reproduction of Paper #2 `6–16%` collision tail |
| `"StaticMatchedFilter"` | Position-hold to initial 3D template + ISSf-HOCBF-QP | Matched-filter (`w = a_s / ||a_s||^2`, zero jammer nulling) | Fair quiescent RF & static-safety baseline |
| `"LocalDiagonalBeamformer"` | Local Flock + ISSf-HOCBF-QP + `r_prox` | Strictly local diagonal-only weighting (`R_ii = d_i`, zero comms) | Ablation isolating benefit of 1-hop ADMM consensus |

### 4.6 `src/runner.py`
```python
def make_regime_config(regime_id: RegimeId, overrides: dict | None = None) -> SimConfig: ...
def run_rollout(
    method: str,
    regime_id: RegimeId,
    seed: int,
    cfg: SimConfig | None = None,
    keep_telemetry: bool = False,
) -> RolloutResult: ...
```

---

## 5. Four Canonical Benchmark Regimes (`n = 30` Paired Seeds Each)

All regimes share `N = 24`, `dt = 0.05 s`, `120` steps (`6.0 s`), `R = 80.0 m`, `M = 3` figure-eight weaving jammers, `4 Hz` noisy DOA (`0.25°` std) + causal 3-point quadratic predictor, `L_c = 12 m` Cholesky wind, and 6-DOF quaternion + lever-arm dynamics.

| Regime ID | `packet_drop_prob` | `directed_loss` | `n_drop` | `wind_amp_ms2` | `downwash_enabled` | Special Stress | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`R1_nominal_connected`** | `0.00` | `False` | `0` | `1.0` | `True` | — | Verify ADMM `< 1e-3 dB` parity vs. oracle & `100%` safety |
| **`R2_bursty_wind_downwash`** | `0.20` | `False` | `8` (33%) | `2.0` | `True` | Paper #2 core | Prove elimination of `6–16%` collision tail & zero central fusion |
| **`R3_extreme_blackout_attrition`** | `0.35` | `True` | `8` (33%) | `2.2` | `True` | Directed bursts | Stress `r_prox = 4.0 m` fallback & Push-Sum gossip |
| **`R4_adversarial_gust_partition`** | `0.25` | `False` | `8` (33%) | `2.0` | `True` | Gust `2.5 * w_max` (steps 45–55) + hard graph partition `lambda_2 = 0` (steps 60–90) | Explicitly expose ISSf breakdown & partition SINR envelope |

*Recommended seed range:* `seeds = [12000 + i for i in range(30)]` (completely fresh relative to Paper #2's `8000..8049`).

---

## 6. Output Receipt Schema (`results/metrics.json`)

```json
{
  "provenance": {
    "study": "project_b_distributed_admm_issf_hocbf_6dof",
    "data_provenance": "simulated_6dof_physics_rollouts",
    "timestamp_utc": "ISO-8601",
    "git_sha": "short-sha",
    "command": "exact CLI invocation",
    "python": "sys.version",
    "n_seeds_per_regime": 30,
    "seeds": [12000, "..."]
  },
  "regimes": {
    "<regime_id>": {
      "config": { "...": "SimConfig as dict" },
      "methods": {
        "<method_key>": {
          "n_rollouts": 30,
          "sinr_db_mean": 0.0,
          "sinr_db_std": 0.0,
          "sinr_db_p05": 0.0,
          "sinr_db_p95": 0.0,
          "sinr_db_ci95": [0.0, 0.0],
          "sinr_gap_vs_oracle_mean_db": 0.0,
          "safe_euclid_pct": 0.0,
          "safe_ellip_pct": 0.0,
          "safe_euclid_cp95_lower_pct": 0.0,
          "d_min_euclid_worst": 0.0,
          "d_min_euclid_p05": 0.0,
          "d_min_ellip_worst": 0.0,
          "d_min_ellip_p05": 0.0,
          "qp_infeasible_rate_pct": 0.0,
          "prox_activations_mean": 0.0,
          "sync_conn_pct_mean": 0.0,
          "max_quat_norm_err": 0.0,
          "rotor_energy_kj_mean": 0.0,
          "bytes_per_step_mean": 0.0,
          "ctrl_ms_mean": 0.0,
          "bf_ms_mean": 0.0,
          "peak_mem_mb_mean": 0.0,
          "nyquist_q_psl_dbc_mean": 0.0,
          "nyquist_a_psl_dbc_mean": 0.0,
          "beamwidth_deg_mean": 0.0,
          "raw_seeds": [ { "seed": 12000, "sinr_db": 0.0, "min_euclid_m": 0.0, "min_ellip_m": 0.0, "qp_infeasible_total": 0 } ]
        }
      },
      "paired_tests": {
        "proposed_vs_paper2_safety_mcnemar_p": 0.0,
        "proposed_vs_oracle_sinr_wilcoxon_p": 0.0,
        "proposed_vs_localdiag_sinr_wilcoxon_p": 0.0,
        "proposed_vs_static_sinr_wilcoxon_p": 0.0,
        "holm_bonferroni_adjusted": {}
      }
    }
  },
  "spot_checks": {
    "representative_telemetry": {
      "<regime_id>": { "...": "compact time-series for proposed & key baseline (seed=12000)" }
    },
    "admm_convergence_curve": {
      "rounds": [],
      "gap_db_connected": [],
      "gap_db_lossy": [],
      "gap_db_partitioned": []
    }
  }
}
```

### Reporting Requirements for `reports/build_report.py`
- Carbon Graphite dark theme (`#0D0E10` bg, `#15171A` surface, `#111316` plot, `#272B31` border, `#ECEEF2` ink, colorblind-safe series palette) + synced Observatory Light toggle.
- Interactive Plotly.js (`2.35.2`) charts covering: (1) 4-regime SINR & gap-vs-oracle comparison with 95% CI, (2) min ellipsoidal/Euclidean clearance ECDFs vs. `d_xy = 1.50 m` (highlighting Paper #2's `6–16%` tail vs. ISSf-HOCBF), (3) ADMM & Push-Sum convergence curves (connected, lossy, partitioned), (4) representative 3D swarm trajectory + downwash wake + `r_prox` events + 6-DOF attitude tilt/quaternion error & wind gust time series, (5) Pareto frontier of SINR vs. bytes/step and serial runtime/memory footprint table, (6) Nyquist 2D hemisphere array-factor heatmap in Parula colorscale (`#352A87 → #F9FB0E`, noise-floor-anchored dynamic range).
- Narrative prose compliant with plain-English prose & voice gate (`≤ 3` numbers/sentence, `≤ 14%` numeric density, `≤ 44` words/sentence, zero AI-copywriter tropes).
