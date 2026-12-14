# LiNaMD — Automated MLFF-MD Workflow and Multiscale Ion-Transport Analysis Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**LiNaMD** is the standardized high-throughput molecular dynamics (MD) and automated multiscale trajectory post-processing engine developed for **LiNaDyn** (*LiNaDyn: A Micro-Macro Ion-Dynamics Knowledge Graph Database for Inorganic Lithium and Sodium Crystals*). Implementing a single unified machine-learning force-field molecular dynamics (MLFF-MD) protocol with **DPA4C-Neo** in **GPUMD 5.7**, LiNaMD generated **108,378 completed trajectories** across **56,807 material–temperature conditions** for **9,660 inorganic Li/Na crystal entries** spanning **400–1,300 K**, **77 elements**, and **9 chemical categories**, automatically extracting macroscopic ionic transport properties together with their microscopic dynamical fingerprints.

---

## 1. Workflow Overview

![LiNaMD automated workflow engine](assets/linamd_workflow.svg)

LiNaMD automates the full calculation and analysis lifecycle in two seamlessly chained stages:

- **Structure Preparation & High-Throughput MD** — Standardizes ordered CIFs or unique disordered `candidate_0` structures into quasi-orthogonal supercells (`model.xyz` + unit-cell atom mapping), then dispatches unified fixed-cell NVT simulations (DPA4C-Neo / GPUMD 5.7) across an adaptive 400–1,300 K grid with stability and independent host-framework melting gates.
- **Fully Automated Multiscale Post-Processing** — Immediately after each production trajectory finishes, the workflow automatically runs online transport fitting ($\sigma_{\mathrm{NE}}$, $E_a$), `0.1 Å` spatial density and site-hopping network analysis (`unit_cell_graph_features.npz`), validated `dump.npz` compression, unit-cell van Hove correlation functions, and host-COM Einstein–Helfand ($\sigma_{\mathrm{EH}}$) / group-level Haven ratio ($H_R$) evaluation.

---

## 2. Unified MLFF-MD and Analysis Protocol

All simulations and derived descriptors adhere to one standardized protocol so that properties across the crystal library remain directly comparable:

| Stage / Observable | Production Specification |
|---|---|
| **Supercell geometry** | Quasi-orthogonal integer expansion: $d_{\min} \ge 27\text{ \AA}$, $L_{\max} \le 50\text{ \AA}$, cell-angle deviation $\le 2^\circ$; periodic boundary conditions with fixed lattice vectors. |
| **Interatomic potential & engine** | Pretrained `DPA4C-Neo-OMat24-v20260819` deployed via GPUMD 5.7 (DeePMD-kit PyTorch backend). |
| **Thermostat & ensemble** | Fixed-cell NVT with Bussi–Donadio–Parrinello stochastic velocity rescaling (CSVR, `nvt_bdp`), coupling time $\tau_T = 0.4\text{ ps}$. |
| **Equilibration & production** | **40 ps** NVT equilibration → continuation from replicate `restart.xyz` → **400 ps** NVT production; independent host-framework melting gates after both stages. |
| **Timestep & stability retry** | Default **2 fs** (`20,000` equil. / `200,000` prod. steps). A 700 K, 10 ps smoke threshold breach prior to any formal stage permits one material-wide retry at **1 fs** (step counts doubled to preserve physical durations and sampling intervals). |
| **Temperature grid & replicates** | Adaptive **400–1,300 K** exploration in **100 K** increments, up to **3** independent velocity seeds (`22`, `42`, `97`), with adaptive replicate reduction recorded in material-level receipts (`scripts/adaptive_repeat.py`). |
| **Macroscopic transport ($\sigma_{\mathrm{NE}}$, $E_a$)** | Online unwrapped MSD sampled every `0.02 ps` (`~40 ps` max lag); fixed **10–30 ps** OLS linear regression with fitted intercept for $D_s$ and $\sigma_{\mathrm{NE}}$ (mobile charge $+e$); Arrhenius $E_a$ fitted across $\ge 3$ qualified temperatures. |
| **Collective transport & Haven ratio** | Automatic host-COM Einstein–Helfand $\sigma_{\mathrm{EH}}$ over the paired **10–30 ps** window (`scripts/postprocess_md/haven_ratio.py`). Group-level ratio-of-means $H_R = \overline{\sigma}_{\mathrm{NE}} / \overline{\sigma}_{\mathrm{EH}}$ with Fieller confidence intervals; official qualification requires dual $r_S^2 > 0.8$ and $r_C^2 > 0.8$ on every paired replicate without host warnings. |
| **Microscopic observables** | **RDF** (`rdf.out`): `2 ps` cadence, `10 Å` cutoff, `0.05 Å` bins. **VDOS** (`dos.out`): `0.004 ps` velocity sampling, $\tau_c = 8\text{ ps}$, 500 points up to $100\text{ rad ps}^{-1}$ (`15.915 THz`). **van Hove**: automatic `0.2 ps` `dump.npz`, 32 uniform origins, `0–10 Å`, `0.05 Å` bins, `50 ps` max lag, exact spherical shells. **Density & hopping**: `0.1 Å` primitive-cell voxels ($\rho_{s,b} = n_{s,b} / (F M \Delta V_b)$), $\ge 0.1\text{ ps}$ site residence, and Shannon effective ionic-radius steric bottlenecks. |

---

## 3. Repository Structure

| Path | Responsibility |
|---|---|
| [`scripts/`](scripts/README.md) | Standardized batch preparation (`1_prepare_gpumd_batch.sh`, `1_prepare_disorder_batch.sh`), Slurm array dispatch (`2_submit_first.sh`, `first_pass_array.sbatch`, `batch_gpumd.sbatch`), adaptive 400–1,300 K engine (`explore_temperatures.sh`, `temperature_exploration.py`), stability/completion/thermal gates (`check_md_smoke.py`, `md_timestep.py`, `gpumd_completion.py`, `classify_700k_screen.py`), online transport (`production_transport.py`), and trajectory compression (`compress_trajectory.py`). |
| `scripts/disorder_ordering/` | Fast occupancy-constrained ordering (`order_disordered_fast.py`) and MD supercell planning for partially occupied disordered crystals (`candidate_0` workflow). |
| `scripts/postprocess_md/` | Automated multiscale trajectory post-processing: `high_density_migration.py` (0.1 Å voxel density, all-element site detection, hopping network, Shannon steric bottlenecks, anisotropic unit-cell MSD/conductivity), `unit_cell_van_hove.py` (unit-cell $G_s/G_d$ merged into `unit_cell_graph_features.npz`), `haven_ratio.py` (host-COM $\sigma_{\mathrm{EH}}$, ratio-of-means $H_R$, Fieller intervals, and dual-$R^2$ qualification), and `npz_to_cube.py` (`.cube` density exporter). |
| `assets/` | Workflow schematic ([`linamd_workflow.svg`](assets/linamd_workflow.svg)). |

---

## 4. Quickstart

### Prerequisites

- **GPUMD 5.7** built with DeePMD-kit PyTorch support and the **DPA4C-Neo** compressed potential (`compressed_model.pt2`) plus source checkpoint (`DPA4C-Neo-OMat24-v20260819.pt`).
- **Python $\ge 3.11$** with `numpy`, `scipy`, `pymatgen`, `matplotlib`, and `pyyaml` (optional: `numba` + CUDA toolkit for GPU-accelerated site assignment).
- **Slurm** workload manager for multi-material job-array execution.

### Running the Standardized Pipeline

Configure your cluster paths via environment variables and run from a prepared batch root directory (see [`scripts/README.md`](scripts/README.md) for all environment overrides and output schemas):

```bash
export GPUMD_ENV_SH=/your/cluster/gpumd/5.7-dpa/env.sh
export GPUMD_BIN=/your/cluster/gpumd/5.7-dpa/bin/gpumd
export POTENTIAL_FILE=/your/cluster/models/DPA4C-Neo-OMat24-v20260819/compressed_model.pt2
export SOURCE_CHECKPOINT_FILE=/your/cluster/models/DPA4C-Neo-OMat24-v20260819.pt
export PYTHON_BIN=/your/cluster/venv/bin/python

# 1. Prepare a batch: ordered P1 CIFs OR disordered candidate_0 structures
bash scripts/1_prepare_gpumd_batch.sh sbatch_list.csv
# bash scripts/1_prepare_disorder_batch.sh sbatch_list.csv

# 2. Launch unified MLFF-MD + fully automated multiscale post-processing
bash scripts/2_submit_first.sh
```

Each Slurm worker automatically executes the complete sequence for every material:
`700 K smoke (2 fs / 1 fs retry)` → `adaptive 400–1,300 K NVT (40 ps equil. → restart.xyz → 400 ps prod.)` → `online σ_NE` → `high-density spatial/hopping/bottleneck analysis` → `dump.npz compression` → `unit-cell van Hove` → `host-COM σ_EH & group H_R` → `Arrhenius E_a`.

Optional 3D volumetric `.cube` export from any completed trajectory's unified output:

```bash
python scripts/postprocess_md/npz_to_cube.py /path/to/run/postprocess/unit_cell_graph_features.npz
```

---

## Citation

If you use **LiNaMD** or data from **LiNaDyn** in your research, please cite:

> S. Tang, T. Hu, F. Han, X.-G. Zhao, L. Zhang, H. Xu, and Y. Liu, *"LiNaDyn: A Micro-Macro Ion-Dynamics Knowledge Graph Database for Inorganic Lithium and Sodium Crystals,"* submitted to *npj Computational Materials* (2026).

## License

This project is released under the [MIT License](LICENSE).
