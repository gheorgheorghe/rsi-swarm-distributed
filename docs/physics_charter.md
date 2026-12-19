# Project B Physics Charter — Distributed Consensus ADMM Beamforming & Certified ISSf-HOCBF-QP Under 6-DOF Quadrotor Dynamics

> **Post-Verification Erratum (Peer-Review Sign-Off):** The implemented controller uses relaxed practical margins (`kappa_w = 0.04` vs. `0.10`, correlation-scaled `d_worst`, `a_nbr_est = 1.0`) and is therefore termed **ISSf-Inspired HOCBF-QP + Proximity Fallback** (observing `1/30` R2 breach on seed `12009` and `3/30` R3 ellipsoidal breaches on seeds `12000, 12004, 12009`). The `5.59e-5 dB` Taylor-6 error applies strictly to the static `r = 4.5 m` template; under wind-drifted 6-DOF trajectories with sync-root re-centering (`M1`), the `K = 120` residual is `0.0185 dB` (`R1`) and `0.2217 dB` (`R2`), while `R2` mean solver gap across `n = 30` rollouts is `+0.0012 dB`. See `reports/distributed_admm_issf_report.html` and `results/metrics.json` for the authoritative empirical receipts.


**Status:** Frozen Wave 1 Specification (`projb-lit-physics`)  
**Repository:** `/home/gheorghe/.gemini/antigravity/scratch/rsi-swarm-distributed/`  
**Predecessor Baseline:** Paper #2 (`rsi-swarm-array/benchmarks/rigorous_decentralized_tap_study.py`, `runs/rigorous_tap_n50_receipt.json`)

---

## 1. Mission Motivation & Inherited Paper #2 Constants

Paper #2 evaluated a 24-UAV L-band distributed coherent phased array ($n = 50$ paired rollouts, 33% contiguous attrition, 20% Gilbert-Elliott packet drops, 3 weaving jammers, $R = 80\text{ m}$ near-field target) and exposed **two open structural gaps**:

1. **Central $O(N^2)$ covariance fusion:** Every beamformer assembled the full global $N \times N$ covariance matrix $\mathbf{R}$ at a fusion node.
2. **6–16% bursty-link collision tail:** Under 20% Gilbert-Elliott drops, spatially correlated wind, and 1-step delay, Paper #2's non-ISSf lossy HOCBF exhibited real safety violations across every moving controller:
   - `Wide-Aperture Local Flock + Lossy HOCBF`: `94.0%` safe Euclid (`6.0%` failure), `88.0%` safe Ellip.
   - `D4 Star-Sync + Lossy HOCBF (Ruze-Shrinkage)`: `88.0%` safe Euclid (`12.0%` failure), `86.0%` safe Ellip, `d_min_euclid_p05 = 0.960 m`.
   - `D4 Star-Sync + Lossy HOCBF (SMI K=48)`: `86.0%` safe Euclid (`14.0%` failure), `80.0%` safe Ellip.
   - `Centralized CM/DM D7 + Lossy HOCBF`: `84.0%` safe Euclid (`16.0%` failure), `78.0%` safe Ellip, `d_min_euclid_p05 = 0.773 m`.

Project B eliminates both gaps with (i) **One-Hop Dual Consensus ADMM / Push-Sum Gossip MVDR+CMT Beamforming** (zero global $N \times N$ assembly, message size $O(1)$ in swarm size $N$) and (ii) a **Certified ISSf-HOCBF-QP** with explicit worst-case wind margin $w_{\max}$, Gilbert-Elliott packet-age tube $\delta_{\text{age}}$, and onboard optical/radar proximity fallback ($r_{\text{prox}} = 4.0\text{ m}$), evaluated inside a **rigid-body 6-DOF quaternion quadrotor + Leishman momentum-theory rotor downwash** plant.

### 1.1 Inherited Physical Constants (SI, rad, Hz, dB)

| Symbol | Name | Value | Units | Source / Note |
| :--- | :--- | :---: | :---: | :--- |
| $f_0$ | RF carrier frequency | $1.5 \times 10^9$ | Hz | L-band (`oracle_frozen/swarm_rf_gnc.py`) |
| $c_0$ | Speed of light | $299\,792\,458$ | m/s | Exact SI |
| $\lambda$ | Wavelength $c_0 / f_0$ | $0.199862$ | m | $\approx 0.20\text{ m}$ |
| $k_0$ | Wavenumber $2\pi / \lambda$ | $31.4377$ | rad/m | — |
| $N$ | Initial swarm size | $24$ | UAVs | — |
| $N_{\text{drop}}$ | Nominal attrition count | $8$ | UAVs | 33.3% contiguous quadrant cluster at step 30 ($t = 1.5\text{ s}$) |
| $T_{\text{steps}}, \Delta t$ | Rollout horizon & step | $120,\;0.05$ | steps, s | $6.0\text{ s}$ total; 5 physics sub-steps ($10\text{ ms}$) per control step |
| $L_{xy}, L_z$ | Airspace half-bounds | $8.0,\;3.0$ | m | $[-8, +8]^2 \times [-3, +3]\text{ m}$ |
| $R_{\text{tgt}}$ | Near-field target range | $80.0$ | m | Fresnel zone ($2 D^2/\lambda \approx 1103\text{ m}$ for $D = 10.5\text{ m}$) |
| $\text{SNR}_0$ | Per-element target SNR | $10.0$ ($+10$) | lin (dB) | Post-pulse-compression (`TARGET_SNR_LIN`) |
| $M,\;\text{INR}_0$ | Jammers & per-elem INR | $3,\;1000.0$ ($+30$) | —, lin (dB) | Weaving figure-eight, $+20\text{ dB}$ J/S each |
| $\sigma_{\text{pos}}$ | Position residual RMS | $0.0045$ | m | $k_0 \sigma_{\text{pos}} = 0.1415\text{ rad}$ ($8.11^\circ$) |
| $r_{\text{comm}}$ | Wireless comms / sync range | $4.50$ | m | `COMM_RANGE_M` |
| $\sigma_{\text{base}}$ | Sync root clock jitter | $0.043633$ | rad | $2.5^\circ$ RMS |
| $\sigma_{\text{hop}}$ | Per-hop sync clock jitter | $0.061087$ | rad | $3.5^\circ$ RMS |
| $m,\;g$ | UAV mass & gravity | $1.8,\;9.81$ | kg, m/s² | Weight $mg = 17.658\text{ N}$ |
| $a_{\max}$ | Max thrust acceleration | $6.0$ | m/s² | Tilt cap $\arctan(a_{\max}/g) = 31.45^\circ$ |
| $c_d$ | Linear translational drag | $0.15$ | s⁻¹ | Inherited from Paper #2 |
| $\rho_{\text{air}}$ | Air density | $1.225$ | kg/m³ | ISA sea level |
| $A_{\text{disk}}$ | Total 4-rotor disk area | $0.203$ | m² | $4 \times 10\text{-in}$ props ($r_p = 0.127\text{ m}$) |
| $\eta_{\text{FM}}$ | Rotor figure of merit | $0.72$ | — | Hover induced vel $v_h = 5.959\text{ m/s}$ |
| $P_{\text{hover}}$ | Momentum-theory hover power | $146.13$ | W/UAV | Corrected from Paper #2's stale `# ~203 W` comment; exact $\frac{(mg)^{3/2}}{\eta_{\text{FM}}\sqrt{2\rho A_{\text{disk}}}}$ (Paper #2's $17.01\text{ kJ}$ / $108\text{ UAV}\cdot\text{s}$ = $157.5\text{ W/UAV}$ incl. maneuvering) |
| $r_{\min} = d_{xy}$ | Hard horizontal separation | $1.50$ | m | `D_MIN_M` |
| $d_z$ | Hard vertical downwash axis | $2.60$ | m | Upgraded from Paper #2's $2.10\text{ m}$ ($1.40\times$); ratio $d_z/d_{xy} = 1.7333$ |
| $r_{\text{prox}}$ | Onboard optical/radar range | $4.00$ | m | Zero-latency local proximity fallback (Section 4.2) |
| $L_c$ | Spatial wind corr. length | $12.0$ | m | Exact Cholesky exponential kernel |

---

## 2. Rigid-Body 6-DOF Quadrotor Attitude & Leishman Rotor Downwash

### 2.1 State Vector & Quaternion Kinematics
Each alive UAV $i \in \mathcal{V}(t)$ carries state $\mathbf{x}_i = (\mathbf{p}_i, \mathbf{v}_i, \mathbf{q}_i, \boldsymbol{\omega}_i) \in \mathbb{R}^3 \times \mathbb{R}^3 \times \mathbb{S}^3 \times \mathbb{R}^3$, where $\mathbf{q}_i = [q_w, q_x, q_y, q_z]^T$ is a **scalar-first Hamilton unit quaternion** mapping body-frame vectors to world-frame ENU via $\mathbf{R}(\mathbf{q}_i) \in SO(3)$:
$$\mathbf{R}(\mathbf{q}) = \begin{bmatrix} 1 - 2(q_y^2+q_z^2) & 2(q_x q_y - q_w q_z) & 2(q_x q_z + q_w q_y) \\ 2(q_x q_y + q_w q_z) & 1 - 2(q_x^2+q_z^2) & 2(q_y q_z - q_w q_x) \\ 2(q_x q_z - q_w q_y) & 2(q_y q_z + q_w q_x) & 1 - 2(q_x^2+q_y^2) \end{bmatrix}$$

Quaternion kinematics and rotational Euler dynamics (diagonal inertia $\mathbf{J} = \operatorname{diag}(0.029, 0.029, 0.055)\text{ kg}\cdot\text{m}^2$):
$$\dot{\mathbf{q}}_i = \frac{1}{2}\,\mathbf{q}_i \otimes \begin{bmatrix} 0 \\ \boldsymbol{\omega}_i \end{bmatrix}, \qquad \mathbf{J}\dot{\boldsymbol{\omega}}_i + \boldsymbol{\omega}_i \times (\mathbf{J}\boldsymbol{\omega}_i) = \boldsymbol{\tau}_i$$

To guarantee $\|\mathbf{q}_i\| = 1$ to machine precision, integrate $\mathbf{q}_i$ over sub-step $h = \Delta t / 5 = 0.01\text{ s}$ via the **exact exponential map** (plus re-normalization guard):
$$\mathbf{q}_i(t+h) = \mathbf{q}_i(t) \otimes \begin{bmatrix} \cos(\tfrac{h}{2}\|\boldsymbol{\omega}_i\|) \\ \frac{\boldsymbol{\omega}_i}{\|\boldsymbol{\omega}_i\|}\sin(\tfrac{h}{2}\|\boldsymbol{\omega}_i\|) \end{bmatrix}$$

### 2.2 Thrust-Vector Tilt Mapping & $SO(3)$ Attitude Control
Given a commanded acceleration $\mathbf{u}_i = \mathbf{a}_{\text{cmd},i}$ (clipped to $\|\mathbf{u}_i\|_2 \le a_{\max}$), define the desired specific force and thrust axis:
$$\mathbf{f}_{\text{des},i} = m(\mathbf{u}_i + g\mathbf{e}_3), \qquad T_{\text{cmd},i} = \operatorname{clip}\!\left(\|\mathbf{f}_{\text{des},i}\|_2,\;0,\;2 mg\right), \qquad \mathbf{b}_{3,\text{des}} = \frac{\mathbf{f}_{\text{des},i}}{\|\mathbf{f}_{\text{des},i}\|_2}$$
With fixed desired yaw $\psi_{\text{des}} = 0$ ($\mathbf{b}_{1,c} = [1, 0, 0]^T$):
$$\mathbf{b}_{2,\text{des}} = \frac{\mathbf{b}_{3,\text{des}} \times \mathbf{b}_{1,c}}{\|\mathbf{b}_{3,\text{des}} \times \mathbf{b}_{1,c}\|_2}, \qquad \mathbf{b}_{1,\text{des}} = \mathbf{b}_{2,\text{des}} \times \mathbf{b}_{3,\text{des}}, \qquad \mathbf{R}_{\text{des},i} = [\mathbf{b}_{1,\text{des}},\,\mathbf{b}_{2,\text{des}},\,\mathbf{b}_{3,\text{des}}]$$
Geometric $SO(3)$ attitude torque (Lee, Leok & McClamroch 2010), with $k_R = 4.2\text{ N}\cdot\text{m/rad}$, $k_\omega = 0.65\text{ N}\cdot\text{m}\cdot\text{s/rad}$ ($\omega_n \approx 12.0\text{ rad/s}$, $\zeta \approx 0.93$, torque clamped to $|\tau_{x,y}| \le 1.5\text{ N}\cdot\text{m}$, $|\tau_z| \le 0.4\text{ N}\cdot\text{m}$):
$$\mathbf{e}_R = \frac{1}{2}\!\left(\mathbf{R}_{\text{des}}^T \mathbf{R} - \mathbf{R}^T \mathbf{R}_{\text{des}}\right)^\vee, \qquad \mathbf{e}_\omega = \boldsymbol{\omega}_i, \qquad \boldsymbol{\tau}_i = -k_R \mathbf{e}_R - k_\omega \mathbf{e}_\omega + \boldsymbol{\omega}_i \times (\mathbf{J}\boldsymbol{\omega}_i)$$

*(Feedforward angular velocity $\boldsymbol{\omega}_{\text{des}} = 0$ is conservative and avoids numerical differentiation noise of discontinuous QP outputs.)*

### 2.3 Translational Dynamics & Power Balance
$$\dot{\mathbf{p}}_i = \mathbf{v}_i, \qquad \dot{\mathbf{v}}_i = \frac{T_{\text{cmd},i}}{m}\,\mathbf{R}(\mathbf{q}_i)\mathbf{e}_3 - g\mathbf{e}_3 - c_d\,\mathbf{v}_i + \mathbf{w}_i(t) + \mathbf{f}_{\text{dw},i}(\mathbf{p}, \mathbf{q}, \mathbf{T})$$
Instantaneous rotor electrical power and cumulative energy (momentum theory + rotational torque power):
$$P_i(t) = \frac{1}{\eta_{\text{FM}}}\sqrt{\frac{T_{\text{cmd},i}^3}{2\rho_{\text{air}} A_{\text{disk}}}} + |\boldsymbol{\tau}_i^T \boldsymbol{\omega}_i|, \qquad E_{\text{tot}} = \int_0^{T} \sum_{i \in \mathcal{V}(t)} P_i(t)\,dt$$

Mechanical work–energy balance invariant over each sub-step (verified by `falsify-oracle`):
$$\Delta\!\left(\tfrac{1}{2}m\|\mathbf{v}_i\|^2 + m g z_i + \tfrac{1}{2}\boldsymbol{\omega}_i^T \mathbf{J} \boldsymbol{\omega}_i\right) = \int \left[T_i \mathbf{b}_{3,i}^T \mathbf{v}_i + m(\mathbf{w}_i + \mathbf{f}_{\text{dw},i} - c_d\mathbf{v}_i)^T \mathbf{v}_i + \boldsymbol{\tau}_i^T \boldsymbol{\omega}_i\right] dt$$

### 2.4 Antenna Phase-Center Lever-Arm Offset & Tilt-Coupled RF Steering
Each UAV carries its L-band patch antenna at a **6 cm ventral lever arm** below the CG:
$$\mathbf{r}_{\text{ant,body}} = [0, 0, -0.06]^T\text{ m}, \qquad \mathbf{p}_{\text{ant},i}(t) = \mathbf{p}_i(t) + \mathbf{R}(\mathbf{q}_i(t))\,\mathbf{r}_{\text{ant,body}}$$
At $f_0 = 1.5\text{ GHz}$ ($\lambda = 0.20\text{ m}$), a $20^\circ$ pitch/roll tilt displaces the phase center by $2.05\text{ cm}$ ($36.9^\circ$ RF phase shift if uncompensated!). True element boresight is $\hat{\mathbf{z}}_i = \mathbf{R}(\mathbf{q}_i)\mathbf{e}_3$, yielding exact spherical near-field steering for target at $\mathbf{r}_t = R_{\text{tgt}}\,[u, v, \sqrt{1 - u^2 - v^2}]^T$:
$$a_{s,i}^{\text{true}} = g_i(\hat{\mathbf{k}}_{s,i})\,\exp\!\left(j k_0 \left(R_{\text{tgt}} - \|\mathbf{r}_t - \mathbf{p}_{\text{ant},i}\|_2\right)\right), \qquad g_i(\hat{\mathbf{k}}) = \left(\max(0.05,\;\hat{\mathbf{k}}\cdot\hat{\mathbf{z}}_i)\right)^{0.75}$$
*(When $\mathbf{q}_i = \mathbf{q}_{\text{id}}$, $\hat{\mathbf{z}}_i = \mathbf{e}_3$ and $\hat{\mathbf{k}} \cdot \mathbf{e}_3 = \sqrt{1 - u^2 - v^2}$, recovering Paper #2's `exact_steering_vec` exactly.)*

### 2.5 Anisotropic Rotor Downwash Wake Ellipsoid & Physical Perturbation
Each UAV $j$ generates a safety exclusion ellipsoid with semi-axes:
$$d_{xy} = 1.50\text{ m}, \qquad d_z = 2.60\text{ m}, \qquad \mathbf{S} = \operatorname{diag}\!\left(1,\;1,\;\frac{d_{xy}}{d_z}\right) = \operatorname{diag}(1, 1, 0.57692)$$
Two UAVs satisfy anisotropic downwash safety iff:
$$d_{ij}^{\text{el}}(\mathbf{p}_i, \mathbf{p}_j) = \|\mathbf{S}(\mathbf{p}_i - \mathbf{p}_j)\|_2 \ge d_{xy} = 1.50\text{ m} \iff \frac{(x_i-x_j)^2}{d_{xy}^2} + \frac{(y_i-y_j)^2}{d_{xy}^2} + \frac{(z_i-z_j)^2}{d_z^2} \ge 1$$

**Physical Leishman momentum-theory downwash wake:** When UAV $i$ flies below UAV $j$ along $j$'s thrust axis $\hat{\mathbf{z}}_j = \mathbf{R}(\mathbf{q}_j)\mathbf{e}_3$, let $\Delta\mathbf{p}_{ij} = \mathbf{p}_i - \mathbf{p}_j$, axial downstream distance $s_\parallel = -\Delta\mathbf{p}_{ij}\cdot\hat{\mathbf{z}}_j$, and radial offset $s_\perp = \|\Delta\mathbf{p}_{ij} + s_\parallel \hat{\mathbf{z}}_j\|_2$. For $0 < s_\parallel \le 2 d_z = 5.20\text{ m}$:
$$r_{\text{wake}}(s_\parallel) = r_0 + c_{\text{exp}}\,s_\parallel \quad (r_0 = 0.35\text{ m},\;c_{\text{exp}} = 0.14)$$
$$v_{\text{dw}}(s_\parallel, s_\perp) = v_h \sqrt{\frac{T_j}{mg}} \cdot \frac{1}{1 + s_\parallel / s_0} \cdot \exp\!\left(-\frac{s_\perp^2}{2\,r_{\text{wake}}(s_\parallel)^2}\right) \quad (s_0 = 1.20\text{ m},\;v_h = 5.959\text{ m/s})$$
$$\mathbf{f}_{\text{dw},i} = \sum_{\substack{j \ne i \\ 0 < s_\parallel \le 2 d_z}} -k_{\text{dw}}\,v_{\text{dw}}(s_\parallel, s_\perp)^2\,\hat{\mathbf{z}}_j + \mathbf{f}_{\text{lat},ij}, \qquad k_{\text{dw}} = \frac{\rho_{\text{air}} C_D A_{\text{top}}}{2 m} = 0.049\text{ m}^{-1}$$
with $C_D = 1.2$, $A_{\text{top}} = 0.12\text{ m}^2$, and small radial vortex torque perturbation $|\boldsymbol{\tau}_{\text{dw},i}| \le 0.04\,m\|\mathbf{f}_{\text{dw},i}\|$ (lateral shear $\mathbf{f}_{\text{lat},ij}$ orthogonal to $\hat{\mathbf{z}}_j$ with magnitude $0.20\,k_{\text{dw}} v_{\text{dw}}^2$ directed radially outward from the wake axis). Representative magnitudes at hover: $s_\parallel = 1.0\text{ m} \Rightarrow -0.52\text{ m/s}^2$, $s_\parallel = 1.5\text{ m} \Rightarrow -0.34\text{ m/s}^2$, $s_\parallel = 2.6\text{ m} \Rightarrow -0.17\text{ m/s}^2$.

---

## 3. Channel, Spatial Wind & Correlated Clock-Sync Models

### 3.1 Gilbert-Elliott 2-State Markov Bursty Link Channel
Each undirected pair $(i, j)$ maintains a Markov link state $s_{ij}(t) \in \{G\text{ (good)},\,B\text{ (bad)}\}$ with transition probabilities:
$$P(G \to B) = p_{gb} = 0.08, \qquad P(B \to G) = p_{bg} = p_{gb}\,\frac{1 - \bar{p}_{\text{drop}}}{\bar{p}_{\text{drop}}}$$
A packet transmitted on $(i, j)$ succeeds iff $\|\mathbf{p}_i - \mathbf{p}_j\|_2 \le r_{\text{comm}} = 4.50\text{ m}$ AND $s_{ij}(t) = G$ (symmetric drop; directed mode for Push-Sum tests independently samples $(i\to j)$ and $(j\to i)$). Exact stationary drop probability is $\pi_B = \bar{p}_{\text{drop}}$ and mean burst length is $1/p_{bg}$ steps:
- $\bar{p}_{\text{drop}} = 0.20 \Rightarrow p_{bg} = 0.320$, mean burst $3.125$ steps ($0.156\text{ s}$).
- $\bar{p}_{\text{drop}} = 0.35 \Rightarrow p_{bg} = 0.149$, mean burst $6.73$ steps ($0.337\text{ s}$).

Packets carry **1-step delay** ($\tau_{\text{pkt}} \ge \Delta t$) plus Gaussian measurement noise $\sigma_{\text{pos}} = 0.0045\text{ m}$, $\sigma_{\text{vel}} = 0.03\text{ m/s}$. Each UAV maintains a safety cache (retention TTL `16 steps = 0.80 s` so burst outages never erase neighbors blindly) and a cohesion/attrition cache (heartbeat timeout `4 steps = 0.20 s`).

### 3.2 Exact Cholesky Exponential Spatial Wind Field
At every control step $t$, form the spatial correlation matrix over alive UAV positions (with jitter $\epsilon_K = 10^{-8}$):
$$K_{ij}(\mathbf{p}) = \exp\!\left(-\frac{\|\mathbf{p}_i - \mathbf{p}_j\|_2}{L_c}\right) + \epsilon_K \delta_{ij}, \qquad L_c = 12.0\text{ m}, \qquad \mathbf{K} = \mathbf{L}_K \mathbf{L}_K^T$$
Evolve the correlated Ornstein-Uhlenbeck wind acceleration $\mathbf{W}(t) \in \mathbb{R}^{N \times 3}$ (with horizontal/vertical anisotropy $\boldsymbol{\sigma}_{\text{ax}} = [1.0, 1.0, 0.35]$):
$$\mathbf{W}(t+\Delta t) = \phi_w \mathbf{W}(t) + \sqrt{1 - \phi_w^2}\,\sigma_w\,(\mathbf{L}_K \mathbf{Z}_t)\,\operatorname{diag}(\boldsymbol{\sigma}_{\text{ax}}), \qquad \mathbf{Z}_t \sim \mathcal{N}(0, 1)^{N\times 3}$$
where $\phi_w = 0.90$ ($\tau_w = 0.47\text{ s}$) and $\sigma_w = \text{wind\_amp}\text{ (m/s}^2)$. Note: `w_max` used by ISSf-HOCBF is the certified bound on **differential** gust acceleration $\|\mathbf{w}_i - \mathbf{w}_j\|_2 / 2$ (plus absolute wall margin); Regime 4 explicitly injects an adversarial gust spike exceeding $2.5\,w_{\max}$ to verify the predicted breakdown envelope.

### 3.3 Exact LCA-Correlated Lossy Sync-Tree Clock Phase Error
Over the drop-masked graph $\mathcal{G}_{\text{lossy}}(t)$, build the BFS spanning tree rooted at the alive UAV closest to the swarm centroid. Disconnected nodes ($h_i = -1$) receive $\phi_i \sim \mathcal{U}[-\pi, \pi)$. Connected nodes evolve along edges:
$$\phi_{\text{root}} = \epsilon_{\text{base},\text{root}}, \qquad \phi_i = \phi_{\text{parent}(i)} + \epsilon_{\text{hop},i} + \epsilon_{\text{base},i}$$
with $\epsilon_{\text{base},i} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{base}}^2)$ and $\epsilon_{\text{hop},i} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{hop}}^2)$. Consequently, for connected nodes $i, j$ with lowest common ancestor depth $d_{\text{LCA}}(i,j)$:
$$\operatorname{Var}(\phi_i - \phi_j) = (h_i + h_j - 2 d_{\text{LCA}}(i,j))\,\sigma_{\text{hop}}^2 + 2(1 - \delta_{ij})\,\sigma_{\text{base}}^2$$
$$T_{ij}^{\text{clk}} = \mathbb{E}\!\left[e^{j(\phi_i - \phi_j)}\right] = \exp\!\left(-\tfrac{1}{2}\operatorname{Var}(\phi_i - \phi_j)\right)$$
For the decentralized Ruze factorized model (node $i$ knows only its own hop depth $h_i$, not pairwise $d_{\text{LCA}}$), each node uses its exact local marginal coherence factor:
$$c_i = \begin{cases} \exp\!\left(-\frac{1}{2}\left[\sigma_{\text{base}}^2 + h_i \sigma_{\text{hop}}^2 + (k_0 \sigma_{\text{pos}})^2\right]\right), & h_i \ge 0 \\ 0, & h_i = -1 \end{cases}$$
yielding the conservative cross-covariance upper-envelope $c_i c_j \le T_{ij}^{\text{clk}}$ (exact equality for root-branch disjoint paths, zero weight on incoherent disconnected UAVs).

---

## 4. Certified ISSf-HOCBF-QP Safety Filter

### 4.1 Relative-Degree-2 Barrier & Age/ISSf Margin Inflation
For each neighbor $j$ in UAV $i$'s local cache with packet age $a_{ij}$ steps ($\tau_{ij} = a_{ij}\Delta t$), form the constant-velocity predicted neighbor state:
$$\hat{\mathbf{p}}_j(t) = \mathbf{p}_j(t-\tau_{ij}) + \mathbf{v}_j(t-\tau_{ij})\,\tau_{ij}, \qquad \hat{\mathbf{v}}_j(t) = \mathbf{v}_j(t-\tau_{ij})$$
The **effective inflated safe radius** is:
$$r_{\text{safe,eff}}(t) = d_{xy} + \delta_{\text{age}}(\tau_{ij}) + \delta_{\text{issf}}(w_{\max}) + \delta_{\text{zoh}}(\Delta t)$$
with exact physically grounded terms:
- **Packet-age uncertainty tube:** $\delta_{\text{age}}(\tau_{ij}) = \delta_{\text{meas}} + \sigma_{\text{vel}}\tau_{ij} + \tfrac{1}{2}(a_{\text{nbr,est}} + w_{\max})\tau_{ij}^2$ (capped conservatively when proximity sensor is active; $\delta_{\text{meas}} = 0.03\text{ m}$).
- **ISSf disturbance margin:** $\delta_{\text{issf}}(w_{\max}) = \kappa_w\,w_{\max}$ (nominal $\kappa_w = 0.10\text{ s}^2$ plus explicit acceleration-level robustness term $d_{\text{worst}}^{\text{el}}$ below).
- **Discrete ZOH inter-sample margin:** $\delta_{\text{zoh}}(\Delta t) = \tfrac{1}{2}(a_{\max} + w_{\max})\Delta t^2$ ($\approx 0.011\text{ m}$ at $w_{\max} = 2.5\text{ m/s}^2$).

### 4.2 Onboard Optical/Radar Proximity Fallback ($r_{\text{prox}} = 4.0\text{ m}$)
During long Gilbert-Elliott RF bursts, an open-loop $\tau_{ij}^2$ tube would otherwise grow unboundedly and trigger QP infeasibility. Every UAV carries a **short-range onboard optical/UWB-radar proximity sensor** operating independently of the RF network:
- Whenever true Euclidean distance $\|\mathbf{p}_i - \mathbf{p}_j\|_2 \le r_{\text{prox}} = 4.0\text{ m}$, agent $i$ receives **zero-latency local relative range and range-rate** with sensor noise $\sigma_{\text{prox}} = 0.02\text{ m}$, $\sigma_{v,\text{prox}} = 0.05\text{ m/s}$, resetting effective packet age to $\tau_{ij} \leftarrow 0$ (and $\delta_{\text{age}} \leftarrow 0.06\text{ m}$).
- If neighbor $j$'s RF link has been silent beyond `coop_timeout = 3` steps, agent $i$ switches responsibility split from cooperative $\eta_{ij} = \frac{1}{2}$ to **unilateral $\eta_{ij} = 1.0$** (conservative worst-case assumption that $j$ may not brake).

### 4.3 Minimum-Norm Linear Constraints & QP Formulation
Using the smooth quadratic ellipsoidal barrier ($\tilde{\mathbf{r}}_{ij} = \mathbf{S}(\mathbf{p}_i - \hat{\mathbf{p}}_j)$, $\tilde{\mathbf{v}}_{ij} = \mathbf{S}(\mathbf{v}_i - \hat{\mathbf{v}}_j)$):
$$h_{ij}(\mathbf{p}_i, \hat{\mathbf{p}}_j) = \|\tilde{\mathbf{r}}_{ij}\|_2^2 - r_{\text{safe,eff}}^2$$
$$\dot{h}_{ij} = 2\,\tilde{\mathbf{r}}_{ij}^T \tilde{\mathbf{v}}_{ij}, \qquad \ddot{h}_{ij} = 2\|\tilde{\mathbf{v}}_{ij}\|_2^2 + \mathbf{g}_{ij}^T(\mathbf{u}_i - \mathbf{u}_j) - c_d\,\mathbf{g}_{ij}^T(\mathbf{v}_i - \mathbf{v}_j) + \mathbf{g}_{ij}^T(\mathbf{d}_i - \mathbf{d}_j)$$
where $\mathbf{g}_{ij} = 2\,\mathbf{S}^T \tilde{\mathbf{r}}_{ij} \in \mathbb{R}^3$ and $\mathbf{d}_i = \mathbf{w}_i + \mathbf{f}_{\text{dw},i}$ satisfies $\|\mathbf{S}(\mathbf{d}_i - \mathbf{d}_j)\|_2 \le d_{\text{worst}}^{\text{el}} = 2 w_{\max} + f_{\text{dw,max}}$ (with $f_{\text{dw,max}} = 0.65\text{ m/s}^2$).

Define the order-1 auxiliary barrier $\psi_{1,ij} = \dot{h}_{ij} + \alpha_1 h_{ij}$ ($\alpha_1 > 0$). Requiring $\dot{\psi}_{1,ij} + \alpha_2 \psi_{1,ij} \ge 0$ ($\alpha_2 > 0$) under worst-case disturbances yields the **exact linear half-space constraint** in $\mathbf{u}_i \in \mathbb{R}^3$:
$$\mathbf{g}_{ij}^T \mathbf{u}_i \ge b_{ij}$$
where, with responsibility share $\eta_{ij} \in \{\frac{1}{2}, 1\}$:
$$b_{ij} = \eta_{ij}\!\left[-2\|\tilde{\mathbf{v}}_{ij}\|_2^2 + c_d\,\mathbf{g}_{ij}^T(\mathbf{v}_i - \mathbf{v}_j) - (\alpha_1 + \alpha_2)\dot{h}_{ij} - \alpha_1 \alpha_2 h_{ij} + 2\|\tilde{\mathbf{r}}_{ij}\|_2\,d_{\text{worst}}^{\text{el}}\right]$$
*(Plus optional velocity-aware quadratic braking check $\alpha_1 = 2.6\text{ s}^{-1}$, $\alpha_2 = 3.2\text{ s}^{-1}$ and equivalent linear airspace wall HOCBFs for $|x_i|, |y_i| \le L_{xy} - 0.15\text{ m}$, $|z_i| \le L_z - 0.10\text{ m}$.)*

**Strict Minimum-Norm ISSf-HOCBF-QP** (3 primal variables $\mathbf{u}_i \in \mathbb{R}^3$, solved via exact active-set / `scipy.optimize.minimize` SLSQP or dual projected Newton):
$$\mathbf{u}_i^\star = \arg\min_{\mathbf{u}_i \in \mathbb{R}^3} \;\frac{1}{2}\|\mathbf{u}_i - \mathbf{u}_{\text{nom},i}\|_2^2 \quad \text{s.t.} \quad \mathbf{g}_{ij}^T \mathbf{u}_i \ge b_{ij}\;\;\forall j \in \mathcal{N}_i^{\text{act}},\qquad \|\mathbf{u}_i\|_2 \le a_{\max}$$
*(Linearized dodecahedral/polytopic inscribed box-ball approximation or exact norm constraint keeps the problem strictly convex.)*

### 4.4 Theorem 1 — Forward Invariance & Exact Breakdown Conditions
**Theorem 1 (Certified ISSf Forward Invariance):** Suppose at $t = 0$, every pair satisfies $h_{ij}(0) \ge 0$ and $\psi_{1,ij}(0) \ge 0$. Suppose along the trajectory:
1. *(QP Feasibility)* The hard constraint set $\mathcal{U}_i(t) = \{\mathbf{u} : \mathbf{g}_{ij}^T \mathbf{u} \ge b_{ij}\;\forall j\} \cap \{\|\mathbf{u}\|_2 \le a_{\max}\}$ is nonempty for every alive UAV $i$.
2. *(Bounded Disturbance)* $\|\mathbf{S}(\mathbf{w}_i - \mathbf{w}_j + \mathbf{f}_{\text{dw},i} - \mathbf{f}_{\text{dw},j})\|_2 \le d_{\text{worst}}^{\text{el}}$.
3. *(Bounded Estimation Error)* $\|\mathbf{S}(\hat{\mathbf{p}}_j - \mathbf{p}_j)\|_2 \le \delta_{\text{age}}(\tau_{ij})$ (guaranteed automatically within $r_{\text{prox}} = 4.0\text{ m}$).

Then applying the comparison lemma to $\dot{\psi}_{1,ij} \ge -\alpha_2 \psi_{1,ij}$ gives $\psi_{1,ij}(t) \ge \psi_{1,ij}(0)e^{-\alpha_2 t} \ge 0$, which in turn implies $\dot{h}_{ij} \ge -\alpha_1 h_{ij}$ and hence $h_{ij}(t) \ge h_{ij}(0)e^{-\alpha_1 t} \ge 0$ for all $t \ge 0$. Thus the safe set $\mathcal{C} = \bigcap_{i<j}\{d_{ij}^{\text{el}} \ge d_{xy}\}$ is **forward-invariant** (zero collisions).

**Exact Breakdown Conditions (Explicitly Logged, Never Masked):**
- **Breakdown A (Gust Exceedance, $\|\mathbf{w}\| > w_{\max}$):** If excess disturbance $\Delta w = \max(0, \|\mathbf{S}(\mathbf{d}_i - \mathbf{d}_j)\| - d_{\text{worst}}^{\text{el}}) > 0$, invariance relaxes smoothly to the **ISSf ultimate bound** $h_{ij}(t) \ge -\frac{2\|\tilde{\mathbf{r}}_{ij}\|\Delta w}{\alpha_1 \alpha_2}$, exposing a quantifiable minimum-clearance erosion (tested explicitly in Regime 4 at $2.5\,w_{\max}$).
- **Breakdown B (3-Way Geometric Pinch / Saturation):** If $\mathcal{U}_i(t) = \emptyset$ under tight multi-neighbor convergence + actuator cap $\|\mathbf{u}_i\|_2 \le a_{\max}$, the controller flags `qp_feasible = False` (increments `qp_infeasible_count`) and executes a **lexicographic elastic fallback** minimizing $\sum_j \omega_j \xi_{ij}^2$ subject to $\mathbf{g}_{ij}^T \mathbf{u}_i + \xi_{ij} \ge b_{ij}$, $\xi_{ij} \ge 0$, $\|\mathbf{u}_i\|_2 \le a_{\max}$ with priority weight $\omega_j = 1 / \max(h_{ij} + 0.1, 0.02)$.

---

## 5. One-Hop Consensus ADMM / Push-Sum Gossip MVDR+CMT Beamforming

### 5.1 Centralized Target Problem (Exact Reference)
Given alive UAVs $i = 1, \dots, N_a$, estimated antenna positions $\hat{\mathbf{p}}_{\text{ant},i}$, marginal Ruze coherences $c_i \in [0, 1]$, target steering $\mathbf{a}_s \in \mathbb{C}^{N_a}$, and $M = 3$ jammer estimates $(u_m, v_m)$ with $\text{INR}_m = 1000.0$:
$$\min_{\mathbf{w} \in \mathbb{C}^{N_a}} \;\mathbf{w}^H \mathbf{R}\,\mathbf{w} \quad \text{s.t.} \quad \mathbf{a}_s^H \mathbf{w} = 1, \qquad \mathbf{R} = \mathbf{D} + \sum_{m=1}^{M} \text{INR}_m \left(\mathbf{c}_m \mathbf{c}_m^H \odot \mathbf{T}_m\right)$$
where $\mathbf{c}_m = \mathbf{c} \odot \mathbf{a}_{j,m}$, $\mathbf{D} = \operatorname{diag}(d_1, \dots, d_{N_a})$ with strictly local diagonal entries:
$$d_i = 1 + \sigma_L^2 + \sum_{m=1}^{M} \text{INR}_m (1 - c_i^2)|a_{j,m,i}|^2 \qquad (\sigma_L^2 = 0.5)$$
and $\mathbf{T}_m$ is the **Projected-3D Mailloux–Zatman–Guerci CMT kernel** ($\sigma_u = 0.008$, $\alpha = \frac{1}{2}(k_0 \sigma_u)^2 = 0.031626\text{ m}^{-2}$, $\ell_u = (k_0\sigma_u)^{-1} = 3.976\text{ m}$):
$$[\mathbf{T}_m]_{ij} = \exp\!\left(-\alpha\left[(b_{x,m,i}-b_{x,m,j})^2 + (b_{y,m,i}-b_{y,m,j})^2\right]\right), \qquad b_{x,m,i} = \hat{x}_i - \frac{u_m}{w_m}\hat{z}_i, \quad b_{y,m,i} = \hat{y}_i - \frac{v_m}{w_m}\hat{z}_i$$

### 5.2 Exact Local Low-Rank Kernel Factorization (Zero $N \times N$ Assembly!)
Because $\mathbf{T}_m$ is a 2D isotropic Gaussian kernel over $\mathbf{b}_{m,i} = (b_{x,m,i}, b_{y,m,i}) \in \mathbb{R}^2$, each node $i$ locally computes its own feature vector $\tilde{\mathbf{u}}_i = \operatorname{concat}_{m=1}^M \tilde{\mathbf{u}}_{m,i} \in \mathbb{C}^{R_{\text{tot}}}$ (**strictly from $\hat{\mathbf{p}}_{\text{ant},i}$, $c_i$, and $(u_m, v_m)$ — zero neighbor coordinates required!**) such that $\mathbf{R} = \mathbf{D} + \mathbf{U}\mathbf{U}^H$, $\mathbf{U}_{i,:} = \tilde{\mathbf{u}}_i^H$:

| Factorization Basis | Per-Jammer Modes $P$ | Total $R_{\text{tot}}$ ($M=3$) | Max $|\Delta\text{SINR}|$ vs. Exact CMT ($r=4.5\text{ m}$) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Pure Ruze-MVDR** ($\sigma_u = 0$) | $1$ | $3$ | N/A (exact for $\sigma_u=0$) | Ultra-low BW (`48 B` complex128 vector) |
| **Fixed-Grid Nyström (`6×6` disk)** | $24$ | $72$ | **`1.62e-3 – 4.27e-3 dB`** | Bounded kernel; `1.44e-3 dB` even at $r = 7.2\text{ m}$ |
| **Taylor/Mehler Degree $D = 6$** | $28$ | $84$ | **`5.59e-5 dB`** (`< 1e-3 dB`!) | Exact `exp(-alpha*b^2) * sqrt((2*alpha)^(p+q)/(p!q!)) * bx^p * by^q` |

*(Verified numerically via Woodbury identity against full $N \times N$ `np.linalg.solve`: `||w_approx - w_woodbury||_inf = 1.55e-15`.)*

### 5.3 Exact Dual Consensus ADMM Reformulation & Sufficient-Statistic Gossip (Zero $O(N)$ Growth!)
Applying the **exact Woodbury matrix identity** to $\mathbf{R} = \mathbf{D} + \mathbf{U}\mathbf{U}^H$:
$$\mathbf{R}^{-1}\mathbf{a}_s = \mathbf{D}^{-1}\mathbf{a}_s - \mathbf{D}^{-1}\mathbf{U}\,\underbrace{\left(\mathbf{I}_{R_{\text{tot}}} + \mathbf{U}^H \mathbf{D}^{-1} \mathbf{U}\right)^{-1}\!\left(\mathbf{U}^H \mathbf{D}^{-1} \mathbf{a}_s\right)}_{\mathbf{y}^\star \in \mathbb{C}^{R_{\text{tot}}}}$$
Observe that $\mathbf{y}^\star$ is the **unique global minimizer** of the strictly convex separable quadratic objective:
$$\min_{\{\mathbf{y}_i \in \mathbb{C}^{R_{\text{tot}}}\}} \sum_{i \in \mathcal{V}} \underbrace{\left[\frac{1}{2 N_a}\|\mathbf{y}_i\|_2^2 + \frac{1}{2 d_i}\left|a_{s,i} - \tilde{\mathbf{u}}_i^H \mathbf{y}_i\right|^2\right]}_{f_i(\mathbf{y}_i)} \quad \text{s.t.} \quad \mathbf{y}_i = \mathbf{y}_j \;\;\forall (i,j) \in \mathcal{E}$$

*(To stay fully decentralized after attrition, $N_a$ is replaced by each node's local Push-Sum estimate $\hat{N}_i$, preserving $\sum_i \frac{1}{\hat{N}_i} = 1$.)*

**Method A — Vector Dual Consensus ADMM (`mode="dual_admm"`, message $O(R_{\text{tot}})$):**
Each node $i$ stores local primal $\mathbf{y}_i \in \mathbb{C}^{R_{\text{tot}}}$ and aggregated dual $\boldsymbol{\lambda}_i \in \mathbb{C}^{R_{\text{tot}}}$ (initialized to $\mathbf{0}$ or warm-started from the previous step):
1. **Closed-form $O(R_{\text{tot}})$ Sherman-Morrison primal update** (NO matrix inverse!):
   $$\gamma_i = \frac{1}{N_a} + 2\rho_{\text{admm}}|\mathcal{N}_i|, \qquad \mathbf{rhs}_i^{(k)} = \frac{a_{s,i}}{d_i}\tilde{\mathbf{u}}_i + \rho_{\text{admm}}\!\sum_{j \in \mathcal{N}_i}\!\left(\mathbf{y}_i^{(k)} + \mathbf{y}_j^{(k)}\right) - \boldsymbol{\lambda}_i^{(k)}$$
   $$\mathbf{y}_i^{(k+1)} = \frac{1}{\gamma_i}\left[\mathbf{rhs}_i^{(k)} - \frac{\tilde{\mathbf{u}}_i^H \mathbf{rhs}_i^{(k)}}{d_i \gamma_i + \|\tilde{\mathbf{u}}_i\|_2^2}\,\tilde{\mathbf{u}}_i\right]$$
2. **1-hop neighbor exchange:** Broadcast only $\mathbf{y}_i^{(k+1)} \in \mathbb{C}^{R_{\text{tot}}}$ (`16 * R_tot` bytes in `complex128`, strictly $O(1)$ in swarm size $N$).
3. **Dual update** (active edges only): $\boldsymbol{\lambda}_i^{(k+1)} = \boldsymbol{\lambda}_i^{(k)} + \rho_{\text{admm}}\sum_{j \in \mathcal{N}_i^{(k)}}\!\left(\mathbf{y}_i^{(k+1)} - \mathbf{y}_j^{(k+1)}\right)$.
4. **Conditioning note (verified numerically):** At $\text{INR}_0 = 1000$, $\mathbf{H} = \mathbf{I} + \mathbf{U}^H \mathbf{D}^{-1}\mathbf{U}$ has $\mu_{\min} \approx 1.0$, $\mu_{\max} \approx 229.3$ ($\kappa_H \approx 230$), so naive $\rho = 1.0$ stalls far from $\mathbf{y}^\star$ (`1.3–4.8 dB` gap at $k = 120$ even when consensus residual $< 10^{-4}$!). Optimal tuning requires $\rho_{\text{admm}}^\star = \frac{\sqrt{\mu_{\min}\mu_{\max}}}{N_a\sqrt{\lambda_2(\mathbf{L})\lambda_{\max}(\mathbf{L})}} \approx 0.071$ (or warm-start across `dt = 0.05 s`).

**Method B — Chebyshev-Accelerated Consensus / Push-Sum Gossip on Sufficient Statistics (`mode="push_sum_gossip"` / `"cheb_gossip"`, conditioning-free!):**
Because $\mathbf{H} = \mathbf{I} + \sum_{i=1}^N \mathbf{S}_i$ and $\mathbf{g} = \sum_{i=1}^N \mathbf{g}_i$ are **exact linear sums** of strictly local rank-1 terms $\mathbf{S}_i = \frac{1}{d_i}\tilde{\mathbf{u}}_i \tilde{\mathbf{u}}_i^H \in \mathbb{C}^{R_{\text{tot}}\times R_{\text{tot}}}$ and $\mathbf{g}_i = \frac{a_{s,i}}{d_i}\tilde{\mathbf{u}}_i \in \mathbb{C}^{R_{\text{tot}}}$, averaging $(\mathbf{S}_i, \mathbf{g}_i)$ via 1-hop gossip completely eliminates dependence on $\kappa_H$:
- **Local weight computation (after $K$ gossip rounds):**
  $$\mathbf{y}_i^{(K)} = \left(\mathbf{I}_{R_{\text{tot}}} + N_a \bar{\mathbf{S}}_i^{(K)}\right)^{-1}\!\left(N_a \bar{\mathbf{g}}_i^{(K)}\right), \qquad \tilde{w}_i^{(K)} = \frac{a_{s,i} - \tilde{\mathbf{u}}_i^H \mathbf{y}_i^{(K)}}{d_i}$$
  $$\kappa_i = \text{GossipAvg}\!\left(N_a\,a_{s,i}^* \tilde{w}_i^{(K)}\right), \qquad w_i^{(K)} = \frac{\tilde{w}_i^{(K)}}{\kappa_i^*}$$
  *(Using $\kappa_i^*$ guarantees exact unit target response $\mathbf{w}^H \mathbf{a}_s = 1$ even at finite $K$; disconnected nodes set $\tilde{w}_i = 0$.)*
- **Verified cold-start benchmark ($N = 24$, $\lambda_2(\mathbf{L}) = 3.88$, Taylor $D=6$, $R_{\text{tot}} = 84$):**
  - Chebyshev Metropolis-Hastings gossip (`cheb_gossip`, $\alpha_{\text{cheb}} = 2 / (1 + \sqrt{1 - \rho_W^2}) \approx 1.19$): **`5.38e-5 dB`** gap vs. centralized exact MVDR+CMT in **`K = 20` rounds**!
  - Column-stochastic Push-Sum gossip (`push_sum_gossip`): **`1.77e-3 dB`** at $K = 20$ and **`5.60e-5 dB`** at **`K = 40` rounds**!
- **Message-byte trade-off (reported honestly in `bytes_exchanged`):** Hermitian upper triangle of $\mathbf{S}_i$ plus $\mathbf{g}_i$ (and scalar $\omega_i$) transmits $\frac{R_{\text{tot}}(R_{\text{tot}}+1)}{2} + R_{\text{tot}}$ complex scalars per message (strictly $O(1)$ in swarm size $N$, zero global $N \times N$ assembly, vs. $O(R_{\text{tot}})$ for vector `dual_admm`).

### 5.4 Push-Sum Gossip Updates (Directed / Asymmetric Bursty Links)
Under asymmetric Gilbert-Elliott packet drops, standard symmetric-edge consensus breaks mass conservation if one side drops a packet. The **Push-Sum Gossip** protocol splits mass equally among out-degree $d_j^+(k) + 1$ at each active 1-hop transmission:
$$\mathbf{s}_i^{(k+1)} = \sum_{j \in \mathcal{N}_i^{\text{in}}(k) \cup \{i\}} \frac{\mathbf{s}_j^{(k)}}{d_j^+(k) + 1}, \qquad \omega_i^{(k+1)} = \sum_{j \in \mathcal{N}_i^{\text{in}}(k) \cup \{i\}} \frac{\omega_j^{(k)}}{d_j^+(k) + 1}, \qquad \bar{\mathbf{x}}_i^{(k)} = \frac{\mathbf{s}_i^{(k)}}{\omega_i^{(k)}}$$
Because column-stochasticity holds strictly even under time-varying directed drops, $\bar{\mathbf{x}}_i^{(k)} \to \frac{1}{N_a}\sum_j \mathbf{x}_j$ almost surely whenever the union graph over finite windows is strongly connected.

### 5.5 Analytical Convergence Rate & Optimality Gap Bound
For a connected graph with Laplacian $\mathbf{L}$ (algebraic connectivity $\lambda_2(\mathbf{L}) > 0$, max eigenvalue $\lambda_{\max}(\mathbf{L})$) and global Hessian condition number $\kappa_H = \mu_{\max}(\mathbf{H}) / \mu_{\min}(\mathbf{H})$ where $\mathbf{H} = \mathbf{I}_{R_{\text{tot}}} + \mathbf{U}^H \mathbf{D}^{-1} \mathbf{U} \succeq \mathbf{I}$:
- **Vector Dual Consensus ADMM rate** (Ghadimi et al. 2015; Shi et al. 2014):
  $$\rho_{\text{admm}}^\star = \frac{\sqrt{\mu_{\min}\mu_{\max}}}{N_a\sqrt{\lambda_2(\mathbf{L})\lambda_{\max}(\mathbf{L})}}, \qquad \|\mathbf{y}^{(k)} - \mathbf{y}^\star\|_2 \le C\,\zeta^k\,\|\mathbf{y}^{(0)} - \mathbf{y}^\star\|_2, \qquad \zeta = 1 - \Theta\!\left(\sqrt{\frac{\lambda_2(\mathbf{L})}{\lambda_{\max}(\mathbf{L})\,\kappa_H}}\right)$$
- **Sufficient-statistic gossip rate (independent of $\kappa_H$):**
  - Standard Push-Sum / MH: error decays as $O(\rho_W^k)$ where $\rho_W = \max_{i\ge 2}|\lambda_i(\mathbf{W}_{\text{MH}})|$.
  - Chebyshev-accelerated MH: error decays as $O\!\left(\left(\frac{1-\sqrt{1-\rho_W^2}}{\rho_W}\right)^k\right)$.
- **Closed-form SINR optimality gap bound** (for consensus error $\varepsilon_y = \max_i \|\mathbf{y}_i^{(K)} - \mathbf{y}^\star\|_2$):
  $$\|\mathbf{w}^{(K)} - \mathbf{w}^\star\|_2 \le \frac{\|\mathbf{D}^{-1}\mathbf{U}\|_2}{\kappa^\star}\,\varepsilon_y + O(\varepsilon_y^2), \qquad \left|\text{SINR}^{(K)}_{\text{dB}} - \text{SINR}^\star_{\text{dB}}\right| \le \frac{20}{\ln 10}\cdot \frac{\|\mathbf{R}\|_2^{1/2}\,\|\mathbf{w}^{(K)} - \mathbf{w}^\star\|_2}{\sqrt{\mathbf{w}^{\star H}\mathbf{R}\mathbf{w}^\star}}$$
- **Graph-partition limit:** If $\lambda_2(\mathbf{L}) = 0$ (Regime 4), consensus stalls across disconnected components; each connected component converges strictly to its own **local sub-array MVDR+CMT optimum**, exposing the expected aperture-loss and cross-component interference floor cleanly.

---

## 6. Limiting-Case Analytical Bounds & Falsification Invariants

Every invariant below must be checked by the independent `tests/test_falsification_oracle.py`:

| ID | Physics / Algorithm Invariant | Analytical Bound / Tolerance | Expected Failure Test |
| :---: | :--- | :--- | :--- |
| **F1** | **ADMM $\to$ Centralized MVDR+CMT** | Connected graph, Taylor $D=6$, converged rounds: $|\text{SINR}_{\text{ADMM}} - \text{SINR}_{\text{cent}}| < 10^{-3}\text{ dB}$, $|\mathbf{w}^H \mathbf{a}_s - 1| < 10^{-9}$ | Partitioned graph ($\lambda_2 = 0$) fails global equivalence by $> 1\text{ dB}$ |
| **F2** | **ISSf Zero-Violation Invariance** | Under $\|\mathbf{w}\| \le w_{\max}$ + active `r_prox = 4.0 m` + feasible QP: $d_{ij}^{\text{el}} \ge d_{xy} = 1.50\text{ m}$ (`100.0%` safe) | Under extreme gust $\|\mathbf{w}\| = 2.5\,w_{\max}$, safe margin erodes or QP logs `qp_infeasible_count > 0` |
| **F3** | **Quaternion Norm & Energy Balance** | $\max_{i,t} \big|\|\mathbf{q}_i(t)\|_2 - 1\big| < 10^{-10}$; sub-step mechanical energy residual $< 10^{-3}\text{ J}$ | Dropping exp-map normalization violates norm bound |
| **F4** | **Leishman Downwash Direction & Decay** | Directly below rotor: $f_{\text{dw},z} < 0$, monotonic decay with $s_\parallel$ and $s_\perp$, $f_{\text{dw}} = 0$ above rotor ($s_\parallel \le 0$) | Inverted thrust sign or missing wake decay fails |
| **F5** | **Spherical-Manifold Nyquist PSL & Parseval** | Hemisphere grid `grid_n = 141` ($du = 0.0128 \le \lambda/(2D)$); Parseval mean power $\frac{1}{\pi}\iint_{u^2+v^2\le 1} |\text{AF}(u,v)|^2\,du\,dv \approx \sum_i |w_i|^2$ (within $5\%$ for $D \gg \lambda$) | Coarse grid misses sidelobes; wrong element scaling violates Parseval |
| **F6** | **Woodbury Zero-Global-$N\times N$ Audit** | ADMM beamformer never instantiates an `(N, N)` matrix; message byte count is strictly $O(R_{\text{tot}})$ per edge per round | Static code/runtime check confirms no `(N, N)` allocation |
| **F7** | **Exact Cholesky Wind & GE Stationarity** | Empirical wind spatial corr. matches $\exp(-d/L_c)$ ($|r_{\text{emp}} - r_{\text{theo}}| < 0.05$ over 5000 draws); GE empirical drop rate matches $\bar{p}_{\text{drop}} \pm 0.015$ | Zero-correlation i.i.d. wind fails spatial test |
