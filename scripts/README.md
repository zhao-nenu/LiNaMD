# LiNaMD Production Workflow Guide

This directory contains the standardized end-to-end **LiNaMD** production scripts covering structure preparation, unified GPUMD/DPA4C-Neo MLFF-MD execution, quality gating, and fully automated multiscale trajectory post-processing.

---

## 1. Standard Production Protocol

Every material–temperature–replicate executes the identical fixed-cell NVT protocol:

1. **700 K Stability Smoke (`check_md_smoke.py`, `md_timestep.py`)** — A 10 ps screen at 2 fs prior to formal MD. If a force, stress, or temperature stability threshold is triggered before formal stages begin, the runner retries the smoke once at **1 fs** and switches all formal stages for that material to 1 fs (doubling step counts so physical durations and sampling intervals remain invariant).
2. **40 ps NVT Equilibration → Host Gate** — Fixed-cell NVT with CSVR thermostat (`nvt_bdp`, $\tau_T = 0.4\text{ ps}$), followed by an independent host-framework melting check (`classify_700k_screen.py`).
3. **400 ps NVT Production → Host Gate** — Continued directly from that replicate's validated equilibration `restart.xyz` (preserving coordinates, velocities, species order, mobile-ion groups, and fixed lattice vectors), sampling online MSD (`msd.out`), partial RDF (`rdf.out`), VDOS (`dos.out`), coarse trajectory (`dump.xyz`, 0.2 ps cadence), and high-density trajectory (`temp.xyz`, 0.04 ps cadence).
4. **Adaptive Temperature Exploration (`explore_temperatures.sh`, `temperature_exploration.py`, `adaptive_repeat.py`)** — Explores the **400–1,300 K** grid in 100 K increments with up to **3** independent velocity seeds (`22`, `42`, `97`), recording adaptive repeat decisions in material-level receipts.
5. **Fully Automated Multiscale Post-Processing** — Triggered automatically after every completed production run and temperature group (no separate manual post-processing campaign required):
   - **Macroscopic online transport (`production_transport.py`)**: Fixed **10–30 ps** OLS linear regression with intercept for $D_s$ and $\sigma_{\mathrm{NE}}$ (`cond.dat`, `transport_quality.json`), followed by material-level Arrhenius $E_a$ (`activation_energy.dat`) over $\ge 3$ qualified temperatures.
   - **Spatial density, site-hopping network & bottlenecks (`postprocess_md/high_density_migration.py`)**: 0.1 Å primitive-cell voxel probability $p(\mathbf{r})$ and number density $\rho(\mathbf{r})$, all-element site detection, directed hopping graph ($\ge 0.1\text{ ps}$ residence), Shannon effective ionic-radius steric bottlenecks, and anisotropic unit-cell MSD/conductivity (`postprocess/unit_cell_graph_features.npz`, `migration_*.csv/json`), followed by validated cleanup of `temp.xyz`.
   - **Trajectory compression (`compress_trajectory.py`)**: Validates and compresses `dump.xyz` into `dump.npz` and removes the raw `dump.xyz`.
   - **Unit-cell van Hove correlation functions (`postprocess_md/unit_cell_van_hove.py`)**: Computes self and distinct van Hove functions from `dump.npz` (32 uniform origins, 0–10 Å, 0.05 Å bins, 50 ps max lag) and merges `van_hove_*` directly into `postprocess/unit_cell_graph_features.npz`.
   - **Host-COM Einstein–Helfand & Haven ratio (`postprocess_md/haven_ratio.py`)**: Computes paired 10–30 ps host-COM $\sigma_{\mathrm{NE}}$ and $\sigma_{\mathrm{EH}}$ per trajectory (`postprocess/haven_eh.json`), then aggregates replicates per temperature into ratio-of-means $H_R = \overline{\sigma}_{\mathrm{NE}} / \overline{\sigma}_{\mathrm{EH}}$ with Fieller 95% confidence intervals and dual-$R^2$ ($r_S^2 > 0.8$ and $r_C^2 > 0.8$) qualification (`haven_summary.json`).

---

## 2. Environment Configuration

Override the placeholder `/path/to/...` cluster defaults before running preparation or submission:

| Variable | Description |
|---|---|
| `GPUMD_ENV_SH` | Cluster shell script loading the GPUMD 5.7 / CUDA runtime environment. |
| `GPUMD_BIN` / `GPUMD_SHA256` | Path and SHA-256 digest of the GPUMD 5.7 executable. |
| `POTENTIAL_FILE` / `POTENTIAL_SHA256` | Path and SHA-256 digest of the compressed DPA4C-Neo `.pt2` potential. |
| `SOURCE_CHECKPOINT_FILE` / `SOURCE_CHECKPOINT_SHA256` | Path and SHA-256 digest of the upstream `.pt` training checkpoint for provenance binding. |
| `DP_SETTINGS_FILE` | Element type map (defaults to `scripts/dp_settings.txt`). |
| `PYTHON_BIN` / `POSTPROCESS_PYTHON_BIN` | Python interpreter with `numpy`, `scipy`, `pymatgen`, `matplotlib`, `pyyaml`. |
| `HIGH_DENSITY_BACKEND` | `auto` (default: verified Numba CUDA with exact CPU fallback), `numba-cuda`, or `cpu`. |
| `HIGH_DENSITY_DELETE_TRAJECTORY` | `yes` (default: delete `temp.xyz` after contract verification) or `no`. |
| `RUN_UNIT_CELL_VAN_HOVE` | `yes` (default: run automatically after `dump.npz` compression) or `no`. |
| `VAN_HOVE_ORIGIN_COUNT` | Number of uniform time origins for van Hove calculation (default: `32`). |
| `RUN_HAVEN_POSTPROCESS` | `yes` (default: run automatic per-run $\sigma_{\mathrm{EH}}$ and per-temperature $H_R$) or `no`. |

---

## 3. Preparation and Submission

Run from a batch root directory containing `sbatch_list.csv`:

```bash
# Ordered P1 CIF structures
bash scripts/1_prepare_gpumd_batch.sh sbatch_list.csv

# OR disordered structures (first generate candidate_0 via order_disordered_fast.py if needed)
bash scripts/1_prepare_disorder_batch.sh sbatch_list.csv

# Submit the unified MD + automated post-processing array job
bash scripts/2_submit_first.sh
```

For disordered input CIFs without pre-generated `candidate_0.vasp`, run local occupancy-constrained ordering first:

```bash
python scripts/order_disordered_fast.py /path/to/disordered.cif --out-dir /path/to/material_dir --candidate-pool 1 --first-only
```

---

## 4. Key Outputs per Material

```text
<material_dir>/
├── model.xyz                          # Fixed quasi-orthogonal supercell (group 0 = mobile ion)
├── model.xyz.atom_mapping.csv         # Verified supercell <-> primitive-cell atom mapping
├── runtime_manifest.json              # SHA-256 provenance for structure, potential & GPUMD binary
├── smoke_status.json                  # 700 K 10 ps stability smoke receipt (and 1 fs retry if used)
├── temperature_exploration.json       # Adaptive 400-1,300 K verdicts & host-gate state
├── adaptive_repeat_reduction.json     # Adaptive replicate scheduling receipt
├── screen_status.json                 # Material-level scientific status
├── haven_summary.json                 # Per-temperature ratio-of-means H_R, Fieller CI & dual-R² gate
└── <case_id>/                         # Velocity replicates: 0 (seed 22), 1 (seed 42), 2 (seed 97)
    ├── activation_energy.dat          # Arrhenius E_a fit (>= 3 qualified temperatures)
    └── <temperature_K>/
        ├── equilibration/             # 40 ps NVT equilibration + restart.xyz
        ├── run.in, thermo.out, msd.out, rdf.out, dos.out
        ├── cond.dat, transport_quality.json
        ├── dump.npz                   # Validated compressed 0.2 ps trajectory
        └── postprocess/
            ├── unit_cell_graph_features.npz  # Unified 0.1 Å density, sites, MSD & van Hove arrays
            ├── migration_summary.json, migration_run_summary.json
            ├── migration_site.csv, migration_edges.csv, migration_site_graph.json
            ├── migration_bottlenecks*.csv, ionic_radii_v2.json
            ├── unit_cell_atom_van_hove_summary.json
            └── haven_eh.json          # Per-trajectory host-COM sigma_NE, sigma_EH & r2_S/r2_C
```

### Optional Standalone Post-Processing Utilities

- **Export 3D `.cube` density maps** (for VESTA / OVITO):
  ```bash
  python scripts/postprocess_md/npz_to_cube.py <run_dir>/postprocess/unit_cell_graph_features.npz
  ```
- **Standalone Haven/EH execution** on any completed `dump.npz`:
  ```bash
  python scripts/postprocess_md/haven_ratio.py run <run_dir> --ion Li --temperature 700
  python scripts/postprocess_md/haven_ratio.py group <material_dir> --temperature 700 --cases 0 1 2
  ```
