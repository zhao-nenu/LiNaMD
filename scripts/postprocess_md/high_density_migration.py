from __future__ import annotations

from pathlib import Path
import argparse
from collections import Counter
import csv
import json
import math
import os
import sys
import tempfile
import time
from typing import Any

import numpy as np
from pymatgen.core import Lattice
from scipy.ndimage import gaussian_filter, maximum_filter

try:
    from numba import cuda
except Exception:
    cuda = None

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from postprocess_md.gpumd_io import _parse_properties, parse_run_in, read_model_xyz
    from postprocess_md.density_reference import density_arrays, load_density_reference, validate_density_arrays
    from postprocess_md.high_density_dynamics import _locate_mapping, _read_mapping, process_high_density_dynamics
    from postprocess_md.ionic_radii import (
        RADIUS_MODEL,
        RADIUS_TABLE_VERSION,
        mobile_radius as resolve_mobile_radius,
        resolve_ionic_radii,
    )
    from postprocess_md.species import assign_species_roles, indices_for_role
    from postprocess_md.trajectory_quality import assess_trajectory_temperature
    from postprocess_md.site_reference import UNWRAPPING_ASSUMPTION, fold_source_trajectory, mapped_mean_fractional, rebuild_reference_sites, validate_site_outputs, write_reference_bottlenecks
    from postprocess_md.stream_dynamics import (
        _iter_mobile_frames,
        _json_default,
        _parse_lattice,
        _parse_time_ps,
        _write_json,
        _write_jumps,
        _write_sites,
    )
    from postprocess_md.unit_cell_graph import build_unit_cell_graph_features, write_unit_cell_graph_outputs
else:
    from .gpumd_io import _parse_properties, parse_run_in, read_model_xyz
    from .density_reference import density_arrays, load_density_reference, validate_density_arrays
    from .high_density_dynamics import _locate_mapping, _read_mapping, process_high_density_dynamics
    from .ionic_radii import (
        RADIUS_MODEL,
        RADIUS_TABLE_VERSION,
        mobile_radius as resolve_mobile_radius,
        resolve_ionic_radii,
    )
    from .species import assign_species_roles, indices_for_role
    from .trajectory_quality import assess_trajectory_temperature
    from .site_reference import UNWRAPPING_ASSUMPTION, fold_source_trajectory, mapped_mean_fractional, rebuild_reference_sites, validate_site_outputs, write_reference_bottlenecks
    from .stream_dynamics import (
        _iter_mobile_frames,
        _json_default,
        _parse_lattice,
        _parse_time_ps,
        _write_json,
        _write_jumps,
        _write_sites,
    )
    from .unit_cell_graph import build_unit_cell_graph_features, write_unit_cell_graph_outputs

try:
    from gpumd_completion import expected_xyz_contract
except ImportError:
    from ..gpumd_completion import expected_xyz_contract


if cuda is not None:

    @cuda.jit
    def _assign_sites_cuda_kernel(fractional, site_fractional, reference_cell, assignment_radius2, assignments):
        index = cuda.grid(1)
        n_frames = fractional.shape[0]
        n_ions = fractional.shape[1]
        n_sites = site_fractional.shape[0]
        total = n_frames * n_ions
        if index >= total:
            return

        frame = index // n_ions
        ion = index - frame * n_ions
        best_site = -1
        best_distance2 = 1.0e30

        for site in range(n_sites):
            dx = fractional[frame, ion, 0] - site_fractional[site, 0]
            dy = fractional[frame, ion, 1] - site_fractional[site, 1]
            dz = fractional[frame, ion, 2] - site_fractional[site, 2]
            dx -= math.floor(dx + 0.5)
            dy -= math.floor(dy + 0.5)
            dz -= math.floor(dz + 0.5)

            cx = dx * reference_cell[0, 0] + dy * reference_cell[1, 0] + dz * reference_cell[2, 0]
            cy = dx * reference_cell[0, 1] + dy * reference_cell[1, 1] + dz * reference_cell[2, 1]
            cz = dx * reference_cell[0, 2] + dy * reference_cell[1, 2] + dz * reference_cell[2, 2]
            distance2 = cx * cx + cy * cy + cz * cz
            if distance2 < best_distance2:
                best_distance2 = distance2
                best_site = site

        assignments[frame, ion] = best_site if best_distance2 <= assignment_radius2 else -1

    @cuda.jit
    def _bottleneck_distance_cuda_kernel(edge_sources, edge_targets, edge_translations, host_fractional, reference_cell, distances, host_indices):
        index = cuda.grid(1)
        n_edges = edge_sources.shape[0]
        n_samples = distances.shape[1]
        if index >= n_edges * n_samples:
            return
        edge = index // n_samples
        sample = index - edge * n_samples
        denominator = n_samples - 1
        weight = sample / denominator if denominator > 0 else 0.0
        sx = edge_sources[edge, 0]
        sy = edge_sources[edge, 1]
        sz = edge_sources[edge, 2]
        tx = edge_targets[edge, 0] + edge_translations[edge, 0]
        ty = edge_targets[edge, 1] + edge_translations[edge, 1]
        tz = edge_targets[edge, 2] + edge_translations[edge, 2]
        px = sx * (1.0 - weight) + tx * weight
        py = sy * (1.0 - weight) + ty * weight
        pz = sz * (1.0 - weight) + tz * weight
        best_distance2 = 1.0e30
        best_host = -1
        for host in range(host_fractional.shape[0]):
            dx = host_fractional[host, 0] - px
            dy = host_fractional[host, 1] - py
            dz = host_fractional[host, 2] - pz
            dx -= math.floor(dx + 0.5)
            dy -= math.floor(dy + 0.5)
            dz -= math.floor(dz + 0.5)
            cx = dx * reference_cell[0, 0] + dy * reference_cell[1, 0] + dz * reference_cell[2, 0]
            cy = dx * reference_cell[0, 1] + dy * reference_cell[1, 1] + dz * reference_cell[2, 1]
            cz = dx * reference_cell[0, 2] + dy * reference_cell[1, 2] + dz * reference_cell[2, 2]
            distance2 = cx * cx + cy * cy + cz * cz
            if distance2 < best_distance2:
                best_distance2 = distance2
                best_host = host
        distances[edge, sample] = math.sqrt(best_distance2)
        host_indices[edge, sample] = best_host

    @cuda.jit
    def _density_accumulate_cuda_kernel(
        fractional,
        reference_fractional,
        species_ids,
        mobile_mask,
        model_nx,
        model_ny,
        model_nz,
        reference_nx,
        reference_ny,
        reference_nz,
        reference_voxels,
        model_counts,
        reference_counts,
        element_counts,
    ):
        """Accumulate model/mobile and per-element reference voxel counts."""
        index = cuda.grid(1)
        total = fractional.shape[0] * fractional.shape[1]
        if index >= total:
            return
        frame = index // fractional.shape[1]
        atom = index - frame * fractional.shape[1]
        fx = fractional[frame, atom, 0]
        fy = fractional[frame, atom, 1]
        fz = fractional[frame, atom, 2]
        ix = int(fx * model_nx) % model_nx
        iy = int(fy * model_ny) % model_ny
        iz = int(fz * model_nz) % model_nz
        if mobile_mask[atom]:
            cuda.atomic.add(model_counts, (ix, iy, iz), 1)
        rfx = reference_fractional[frame, atom, 0]
        rfy = reference_fractional[frame, atom, 1]
        rfz = reference_fractional[frame, atom, 2]
        rix = int(rfx * reference_nx) % reference_nx
        riy = int(rfy * reference_ny) % reference_ny
        riz = int(rfz * reference_nz) % reference_nz
        species_id = species_ids[atom]
        element_index = species_id * reference_voxels + (rix * reference_ny + riy) * reference_nz + riz
        cuda.atomic.add(element_counts, element_index, 1)
        if mobile_mask[atom]:
            cuda.atomic.add(reference_counts, (rix, riy, riz), 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract compact migration-network data from a high-density temporary GPUMD trajectory."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--trajectory-file", default="temp.xyz")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-cell", required=True)
    parser.add_argument("--reference-structure")
    parser.add_argument("--radius-resolution-file")
    parser.add_argument("--mobile-species", default="Li")
    parser.add_argument("--grid-size", type=int, default=48)
    parser.add_argument("--model-grid-size", type=int, default=64)
    parser.add_argument("--grid-spacing", type=float, default=0.18)
    parser.add_argument("--model-grid-spacing", type=float, default=0.18)
    parser.add_argument("--min-grid", type=int, default=32)
    parser.add_argument("--max-grid", type=int, default=192)
    parser.add_argument("--density-sigma", type=float, default=0.22)
    parser.add_argument("--max-sites", type=int, default=0)
    parser.add_argument("--min-site-distance", type=float, default=0.75)
    parser.add_argument("--assignment-radius", type=float, default=1.8)
    parser.add_argument("--min-residence-ps", type=float, default=0.1)
    parser.add_argument("--chunk-frames", type=int, default=200)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--host-radius", type=float, default=1.4)
    parser.add_argument("--mobile-radius", type=float, default=0.76)
    parser.add_argument(
        "--radius-model",
        choices=["legacy_fixed_radius_v1", RADIUS_MODEL],
        default=RADIUS_MODEL,
    )
    parser.add_argument("--bottleneck-samples", type=int, default=21)
    parser.add_argument("--backend", choices=["auto", "cpu", "numba-cuda"], default="auto")
    parser.add_argument("--skip-bottlenecks", action="store_true")
    parser.add_argument("--no-cache-fractional", action="store_true")
    parser.add_argument("--delete-trajectory", action="store_true")
    parser.add_argument("--candidate-jump-v2", action="store_true")
    parser.add_argument("--candidate-max-transition-ps", type=float, default=0.2)
    args = parser.parse_args(argv)
    if args.radius_model == RADIUS_MODEL and not args.reference_structure:
        parser.error(f"--reference-structure is required for --radius-model {RADIUS_MODEL}")

    summary = process_high_density_migration(
        run_dir=Path(args.run_dir),
        trajectory_file=args.trajectory_file,
        output_dir=Path(args.output_dir),
        reference_cell_path=Path(args.reference_cell),
        mobile_species=[item for item in args.mobile_species.split(",") if item],
        grid_size=args.grid_size,
        model_grid_size=args.model_grid_size,
        grid_spacing=args.grid_spacing,
        model_grid_spacing=args.model_grid_spacing,
        min_grid=args.min_grid,
        max_grid=args.max_grid,
        density_sigma=args.density_sigma,
        max_sites=args.max_sites,
        min_site_distance=args.min_site_distance,
        assignment_radius=args.assignment_radius,
        min_residence_ps=args.min_residence_ps,
        chunk_frames=args.chunk_frames,
        max_frames=args.max_frames or None,
        frame_stride=args.frame_stride,
        host_radius=args.host_radius,
        mobile_radius=args.mobile_radius,
        bottleneck_samples=args.bottleneck_samples,
        backend=args.backend,
        skip_bottlenecks=args.skip_bottlenecks,
        cache_fractional=not args.no_cache_fractional,
        delete_trajectory=args.delete_trajectory,
        candidate_jump_v2=args.candidate_jump_v2,
        candidate_max_transition_ps=args.candidate_max_transition_ps,
        reference_structure_path=Path(args.reference_structure) if args.reference_structure else None,
        radius_model=args.radius_model,
        radius_resolution_path=Path(args.radius_resolution_file) if args.radius_resolution_file else None,
    )
    print(json.dumps(summary, indent=2, default=_json_default))
    return 0


def _load_supercell_msd(path: Path, mapping: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mapping = np.asarray(mapping, dtype=int)
    expected_indices = np.arange(1, int(np.max(mapping)) + 1, dtype=int)
    with np.load(path) as data:
        unit_indices = np.asarray(data["unit_cell_atom_index"], dtype=int)
        unit_msd = np.asarray(data["msd_xyz_angstrom2"], dtype=float)
        lag_times = np.asarray(data["lag_times_ps"], dtype=float)
    if not np.array_equal(unit_indices, expected_indices):
        raise ValueError(f"unit-cell MSD indices do not match mapping in {path}")
    if unit_msd.shape != (len(lag_times), len(unit_indices), 3):
        raise ValueError(f"invalid unit-cell MSD shape in {path}: {unit_msd.shape}")
    return unit_msd[:, mapping - 1, :], lag_times


def _resolve_formal_charges_from_mapping(
    mapping_path: Path,
    species: list[str],
    mobile_species: list[str],
    radius_resolution: dict[str, Any] | None,
) -> dict[int, float]:
    """Map reference-structure oxidation states onto mapped unit-cell atoms."""
    with mapping_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "supercell_atom_index",
        "orthogonal_atom_index",
        "unit_cell_atom_index",
        "species",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"invalid atom mapping columns in {mapping_path}")
    if len(rows) != len(species):
        raise ValueError(f"atom mapping does not match model.xyz count: {mapping_path}")

    oxidation_by_site: dict[int, tuple[str, float]] = {}
    for record in (radius_resolution or {}).get("sites", []):
        oxidation_state = record.get("oxidation_state")
        if oxidation_state is None or not np.isfinite(float(oxidation_state)):
            continue
        oxidation_by_site[int(record["site_index"]) + 1] = (
            str(record["element"]),
            float(oxidation_state),
        )

    known_mobile_charges = {"Li": 1.0, "Na": 1.0}
    mobile_set = set(mobile_species)
    candidates: dict[int, dict[int, float | None]] = {}
    for expected_index, (row, model_species) in enumerate(zip(rows, species), start=1):
        supercell_index = int(row["supercell_atom_index"])
        if supercell_index != expected_index or row["species"] != model_species:
            raise ValueError(f"atom mapping does not match model.xyz order/species: {mapping_path}")
        unit_index = int(row["unit_cell_atom_index"])
        orthogonal_index = int(row["orthogonal_atom_index"])
        charge = None
        if model_species in mobile_set:
            charge = known_mobile_charges.get(model_species)
        if charge is None:
            resolved = oxidation_by_site.get(orthogonal_index)
            if resolved is not None and resolved[0] == model_species:
                charge = resolved[1]
        candidates.setdefault(unit_index, {})[orthogonal_index] = charge

    charges: dict[int, float] = {}
    for unit_index, values_by_site in candidates.items():
        values = list(values_by_site.values())
        if any(value is None for value in values):
            continue
        finite_values = np.asarray(values, dtype=float)
        if np.all(np.isfinite(finite_values)) and np.allclose(
            finite_values, finite_values[0], rtol=0.0, atol=1e-8
        ):
            charges[unit_index] = float(finite_values[0])
    return charges


def process_high_density_migration(
    *,
    run_dir: Path,
    trajectory_file: str,
    output_dir: Path,
    reference_cell_path: Path,
    mobile_species: list[str],
    grid_size: int,
    model_grid_size: int,
    grid_spacing: float,
    model_grid_spacing: float,
    min_grid: int,
    max_grid: int,
    density_sigma: float,
    max_sites: int,
    min_site_distance: float,
    assignment_radius: float,
    min_residence_ps: float,
    chunk_frames: int,
    max_frames: int | None,
    frame_stride: int,
    host_radius: float,
    mobile_radius: float,
    bottleneck_samples: int,
    backend: str,
    skip_bottlenecks: bool,
    cache_fractional: bool,
    delete_trajectory: bool,
    candidate_jump_v2: bool = False,
    candidate_max_transition_ps: float = 0.2,
    reference_structure_path: Path | None = None,
    radius_model: str = RADIUS_MODEL,
    radius_resolution_path: Path | None = None,
) -> dict[str, Any]:
    if candidate_jump_v2:
        raise ValueError("candidate jump v2 is not validated for original-cell site images; use the unified site graph")
    if delete_trajectory and (frame_stride != 1 or max_frames is not None):
        raise ValueError("trajectory deletion requires all frames; frame_stride/max_frames sampling cannot discard the original trajectory")
    trajectory_quality = assess_trajectory_temperature(run_dir)
    if trajectory_quality["status"] != "passed":
        raise ValueError(f"trajectory temperature quality guard {trajectory_quality['status']}: {', '.join(trajectory_quality['reasons'])}")
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = run_dir / trajectory_file
    run_config = parse_run_in(run_dir / "run.in")
    model = read_model_xyz(run_dir / "model.xyz")
    density_reference = load_density_reference(run_dir)
    cell_transform = density_reference["supercell_transform"]
    # Spatial analyses use the original CIF topology in the MD frame. Density
    # export below uses the original CIF metric, undoing homogeneous strain.
    reference_cell = np.linalg.solve(cell_transform, model.cell)
    reference_cell_deformed = not np.allclose(
        reference_cell @ reference_cell.T,
        density_reference["source_cell"] @ density_reference["source_cell"].T,
        rtol=1e-6, atol=1e-6,
    )
    role_data = assign_species_roles(model.species, mobile_species=mobile_species)
    mobile_indices = indices_for_role(role_data, "M")
    if not mobile_indices:
        raise ValueError("No mobile ions were found")

    reference_grid_shape = _resolve_grid_shape(reference_cell, grid_spacing, grid_size, min_grid, max_grid)
    model_grid_shape = _resolve_grid_shape(model.cell, model_grid_spacing, model_grid_size, min_grid, max_grid)
    selected_backend = _select_assignment_backend(backend)

    t1 = time.perf_counter()
    densities = _density_pass(
        trajectory_path,
        model.species,
        mobile_indices,
        model.cell,
        reference_cell,
        reference_grid_shape=reference_grid_shape,
        model_grid_shape=model_grid_shape,
        max_frames=max_frames,
        frame_stride=frame_stride,
        cache_fractional=cache_fractional,
        backend=selected_backend,
    )
    if frame_stride == 1 and max_frames is None:
        expected = expected_xyz_contract(run_dir, trajectory_file)
        if expected is None:
            raise ValueError(f"Cannot validate trajectory against run.in: {trajectory_path}")
        if densities['frame_count'] != expected['frames']:
            raise ValueError(f"trajectory has {densities['frame_count']} frames; expected {expected['frames']}: {trajectory_path}")
        if densities['all_positions'].shape[1] != expected['atoms']:
            raise ValueError(f"trajectory atom count differs from model.xyz: {trajectory_path}")
    timings["density_s"] = time.perf_counter() - t1

    mapping_path = _locate_mapping(run_dir, "model.xyz.atom_mapping.csv")
    radius_resolution = None
    if not skip_bottlenecks and radius_model == RADIUS_MODEL:
        if reference_structure_path is None:
            raise ValueError(f"reference_structure_path is required for radius model {RADIUS_MODEL}")
        if radius_resolution_path is not None:
            with radius_resolution_path.open("r", encoding="utf-8") as handle:
                radius_resolution = json.load(handle)
            if radius_resolution.get("radius_model") != RADIUS_MODEL:
                raise ValueError(f"unexpected radius model in {radius_resolution_path}")
        else:
            radius_resolution = resolve_ionic_radii(reference_structure_path)

    t1 = time.perf_counter()
    dynamics_summary = process_high_density_dynamics(
        run_dir=run_dir,
        trajectory_file=trajectory_file,
        output_dir=output_dir,
        reference_cell_path=Path(density_reference["source_path"]),
        max_frames=max_frames,
        frame_stride=frame_stride,
        trajectory_cache=densities,
    )
    timings["per_atom_dynamics_s"] = time.perf_counter() - t1

    # Build the unified unit-cell graph artifact from the same trajectory and
    # validated mapping used by the legacy stages above.
    t1 = time.perf_counter()
    all_positions = densities["all_positions"]
    all_cells = densities["all_cells"]
    all_times = densities["times_ps_array"]
    if len(all_times) < 2:
        raise ValueError("unit-cell graph requires at least two trajectory frames")
    mapping = _read_mapping(mapping_path, model.species)
    formal_charges = _resolve_formal_charges_from_mapping(
        mapping_path,
        model.species,
        mobile_species,
        radius_resolution,
    )
    atom_msd, lag_times = _load_supercell_msd(output_dir / "unit_cell_atom_msd.npz", mapping)
    corrected_density = density_arrays(density_reference, all_positions, all_cells, model.species)
    corrected_density["density_trajectory_path"] = np.asarray(str(trajectory_path.resolve()))
    corrected_density["density_times_ps"] = all_times
    corrected_density["density_trajectory_precision"] = np.asarray(str(all_positions.dtype))
    native_unwrapped = densities["unwrapped_positions"] if densities["native_unwrapped_available"] else None
    fold_start = time.perf_counter()
    folded_fractional, continuous_fractional = fold_source_trajectory(
        all_positions, all_cells, cell_transform, native_unwrapped_positions=native_unwrapped,
    )
    timings["source_trajectory_fold_s"] = time.perf_counter() - fold_start
    spatial_result = rebuild_reference_sites(
        corrected_density, folded_fractional, all_times, model.species,
        assignment_cell=reference_cell, trajectory_fractional_unwrapped=continuous_fractional,
        backend=selected_backend, density_sigma=density_sigma,
        min_site_distance=min_site_distance, assignment_radius=assignment_radius,
        min_residence_ps=min_residence_ps,
    )
    spatial_result["arrays"]["site_unwrapping_assumption"] = np.asarray(UNWRAPPING_ASSUMPTION)
    unified_density = {
        "counts": {str(element): corrected_density["density_element_counts"][index] for index, element in enumerate(corrected_density["density_element_species"])},
        "grid_shape": corrected_density["density_grid_shape"], "grid_spacing": 0.1,
    }
    graph_result = build_unit_cell_graph_features(
        model_positions=model.positions,
        model_cell=model.cell,
        reference_cell=reference_cell,
        trajectory_positions=all_positions,
        trajectory_cells=all_cells,
        times_ps=all_times,
        species=model.species,
        mapping=mapping,
        temperature_K=float(run_config.get("temperature_K") or 1.0),
        mobile_species=mobile_species,
        formal_charges=formal_charges,
        msd_xyz=atom_msd,
        lag_times_ps=lag_times,
        trajectory_fractional=folded_fractional,
        assignment_backend=spatial_result["metadata"]["assignment_backend"],
        precomputed_sites=spatial_result["sites"],
        precomputed_assignments=spatial_result["assignments"],
        precomputed_density=unified_density,
    )
    graph_result["arrays"].update(corrected_density)
    graph_result["arrays"].update(spatial_result["arrays"])
    graph_result["arrays"]["reference_cell_initial"] = density_reference["source_cell"]
    graph_result["arrays"]["unit_cell_fractional_xyz_initial"] = density_reference["source_fractional"]
    graph_result["arrays"]["unit_cell_cartesian_xyz_initial"] = density_reference["source_fractional"] @ density_reference["source_cell"]
    analysis_fractional = mapped_mean_fractional(folded_fractional, mapping, density_reference["source_fractional"], reference_cell)
    graph_result["arrays"]["unit_cell_fractional_xyz_analysis"] = analysis_fractional
    graph_result["arrays"]["unit_cell_cartesian_xyz_analysis"] = analysis_fractional @ reference_cell
    for key in ("sites", "edges", "assignments", "reference_cell", "analysis_cell", "jumps"):
        graph_result[key] = spatial_result[key]
    graph_result["metadata"].update(spatial_result["metadata"])
    write_unit_cell_graph_outputs(output_dir, graph_result)
    bottleneck_summary = None
    if not skip_bottlenecks:
        t_bottleneck = time.perf_counter()
        bottleneck_summary = write_reference_bottlenecks(
            output_dir, spatial_result, model, density_reference, radius_resolution,
            mobile_species, host_radius=host_radius, mobile_radius=mobile_radius,
            samples_per_edge=bottleneck_samples,
            backend=spatial_result["metadata"]["assignment_backend"],
        )
        if radius_resolution is not None:
            _write_json(output_dir / "ionic_radii_v2.json", radius_resolution)
        timings["bottleneck_s"] = time.perf_counter() - t_bottleneck
    # Remove only dynamics intermediates generated above, after the unified
    # artifact is complete. Standalone outputs from earlier runs are preserved.
    for name in ("unit_cell_atom_msd.npz", "per_atom_msd_conductivity.csv", "unit_cell_atom_msd_conductivity.csv"):
        path = output_dir / name
        if path.exists():
            path.unlink()
    timings["unit_cell_graph_s"] = time.perf_counter() - t1
    timings["total_s"] = time.perf_counter() - t0

    summary = {
        "schema_version": "md-high-density-migration-v1",
        "run_dir": str(run_dir),
        "trajectory_temperature_quality": trajectory_quality,
        "trajectory_path": str(trajectory_path),
        "reference_cell_path": density_reference["source_path"],
        "requested_reference_cell_path": str(reference_cell_path),
        "spatial_reference_contract": "original CIF density, source atoms and site exports; recorded MD metric for assignment and bottlenecks",
        "density_reference_structure_path": str(graph_result["arrays"]["density_reference_structure_path"].item()),
        "density_grid_shape": graph_result["arrays"]["density_grid_shape"].tolist(),
        "reference_cell_deformed_to_model": reference_cell_deformed,
        "reference_supercell_transform": cell_transform.astype(int).tolist(),
        "frame_count": densities["frame_count"],
        "atom_count": int(densities["all_positions"].shape[1]),
        "mobile_ion_count": len(mobile_indices),
        "time_start_ps": densities["time_start_ps"],
        "time_stop_ps": densities["time_stop_ps"],
        "dt_ps_median": densities["dt_ps_median"],
        "site_count": len(spatial_result["sites"]),
        "assigned_fraction": float(np.mean(spatial_result["assignments"][:, mobile_indices] >= 0)),
        "jump_count": sum(edge["jump_count"] for edge in spatial_result["edges"]),
        "edge_count": len(spatial_result["edges"]),
        "assignment_backend": spatial_result["metadata"]["assignment_backend"],
        "site_sampling": spatial_result["metadata"],
        "bottlenecks": bottleneck_summary,
        "unit_cell_assignment_backend": graph_result.get("metadata", {}).get("assignment_backend", selected_backend),
        "unit_cell_assignment_cpu_cuda_equivalent_first_frames": graph_result.get("metadata", {}).get("cpu_cuda_equivalent_first_frames", "not_run"),
        "unit_cell_graph_timings_s": graph_result.get("metadata", {}).get("timings_s", {}),
        "reference_grid_shape": reference_grid_shape,
        "model_grid_shape": model_grid_shape,
        "grid_spacing_angstrom_requested": grid_spacing,
        "model_grid_spacing_angstrom_requested": model_grid_spacing,
        "density_sigma_angstrom": density_sigma,
        "max_sites": max_sites,
        "frame_stride": max(1, int(frame_stride)),
        "assignment_radius_angstrom": assignment_radius,
        "min_residence_ps": min_residence_ps,
        "skip_bottlenecks": skip_bottlenecks,
        "radius_model": radius_model,
        "reference_structure_path": str(reference_structure_path) if reference_structure_path else None,
        "radius_resolution_status": (
            radius_resolution["radius_resolution_status"] if radius_resolution is not None else None
        ),
        "cached_fractional_for_assignment": densities["all_reference_fractional_frames"] is not None,
        "trajectory_parse_count": 1,
        "trajectory_cache_contract": "shared positions/cells/times/unwrapped/reference-fractional arrays consumed by legacy and unified stages",
        "source_trajectory_unwrapping": (
            "native-fixed-cell" if native_unwrapped is not None and np.all(all_cells == all_cells[0])
            else "nearest-image"
        ),
        "parser_type": "python-text",
        "parser_version": "legacy-python-gpumd-io",
        "original_trajectory_preserved": trajectory_path.name != "temp.xyz" or not delete_trajectory,
        "element_density_species": sorted(densities["element_reference_counts"]),
        "candidate_jump_v2": False,
        "per_atom_dynamics": dynamics_summary,
        "timings_s": timings,
        "density_backend": densities.get("backend", "cpu"),
        "density_cuda_kernel_s": densities.get("cuda_kernel_s", 0.0),
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
        "run_config": run_config,
    }
    # Keep the contract summary as the machine-readable closeout while
    # retaining run-level provenance in a separate legacy-compatible file.
    _write_json(output_dir / "migration_run_summary.json", summary)

    if delete_trajectory:
        _validate_compact_outputs(output_dir, densities)
        trajectory_path.unlink()
        summary["trajectory_deleted"] = True
        _write_json(output_dir / "migration_run_summary.json", summary)
    return summary


def _match_reference_cell_to_model(
    reference_cell: np.ndarray,
    model_cell: np.ndarray,
    *,
    max_transform_deviation: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Apply the NPT model-cell deformation to an integer reference-cell topology."""
    transform = np.asarray(model_cell, dtype=float) @ np.linalg.inv(np.asarray(reference_cell, dtype=float))
    integer_transform = np.rint(transform)
    if abs(float(np.linalg.det(integer_transform))) < 0.5:
        raise ValueError("reference-cell supercell transform is singular")
    deviation = float(np.max(np.abs(transform - integer_transform)))
    if deviation > max_transform_deviation:
        raise ValueError(
            "model.xyz cell is not close to an integer supercell of the reference cell "
            f"(max transform deviation {deviation:.6g})"
        )
    if np.allclose(transform, integer_transform, atol=1e-5):
        return np.asarray(reference_cell, dtype=float), integer_transform, False
    deformed_reference = np.linalg.solve(integer_transform, np.asarray(model_cell, dtype=float))
    return deformed_reference, integer_transform, True


def _density_pass(
    trajectory_path: Path,
    species: list[str],
    mobile_indices: list[int],
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    *,
    reference_grid_shape: list[int],
    model_grid_shape: list[int],
    max_frames: int | None,
    frame_stride: int,
    cache_fractional: bool,
    backend: str = "cpu",
) -> dict[str, Any]:
    frame_stride = max(1, int(frame_stride))
    reference_shape = np.asarray(reference_grid_shape, dtype=int)
    model_shape = np.asarray(model_grid_shape, dtype=int)
    reference_counts = np.zeros(tuple(reference_shape.tolist()), dtype=np.int64)
    model_counts = np.zeros(tuple(model_shape.tolist()), dtype=np.int64)
    element_indices: dict[str, np.ndarray] = {}
    for element in dict.fromkeys(species):
        element_indices[element] = np.asarray([index for index, value in enumerate(species) if value == element], dtype=int)
    element_reference_counts = {
        element: np.zeros(tuple(reference_shape.tolist()), dtype=np.int64)
        for element in element_indices
    }
    use_cuda = backend == "numba-cuda"
    density_cuda_kernel_s = 0.0
    if use_cuda:
        if cuda is None or not cuda.is_available():
            raise RuntimeError("Requested CUDA density backend, but numba.cuda is unavailable")
        species_names = list(element_indices)
        species_ids = np.asarray([species_names.index(value) for value in species], dtype=np.int32)
        mobile_mask = np.zeros(len(species), dtype=np.bool_)
        mobile_mask[np.asarray(mobile_indices, dtype=int)] = True
        d_species_ids = cuda.to_device(species_ids)
        d_mobile_mask = cuda.to_device(mobile_mask)
        d_model_counts = cuda.to_device(np.zeros(tuple(model_shape.tolist()), dtype=np.int32))
        d_reference_counts = cuda.to_device(np.zeros(tuple(reference_shape.tolist()), dtype=np.int32))
        reference_voxels = int(np.prod(reference_shape))
        d_element_counts = cuda.to_device(np.zeros(len(species_names) * reference_voxels, dtype=np.int32))
        density_chunk_fractional: list[np.ndarray] = []
        density_chunk_reference: list[np.ndarray] = []
        density_chunk_size = 256

        def flush_cuda_density_chunk() -> None:
            nonlocal density_cuda_kernel_s
            if not density_chunk_fractional:
                return
            frac_chunk = np.asarray(density_chunk_fractional, dtype=np.float32)
            ref_chunk = np.asarray(density_chunk_reference, dtype=np.float32)
            d_frac = cuda.to_device(np.ascontiguousarray(frac_chunk))
            d_ref = cuda.to_device(np.ascontiguousarray(ref_chunk))
            threads = 256
            blocks = (frac_chunk.shape[0] * frac_chunk.shape[1] + threads - 1) // threads
            kernel_start = time.perf_counter()
            _density_accumulate_cuda_kernel[blocks, threads](
                d_frac,
                d_ref,
                d_species_ids,
                d_mobile_mask,
                int(model_shape[0]), int(model_shape[1]), int(model_shape[2]),
                int(reference_shape[0]), int(reference_shape[1]), int(reference_shape[2]),
                reference_voxels,
                d_model_counts,
                d_reference_counts,
                d_element_counts,
            )
            cuda.synchronize()
            density_cuda_kernel_s += time.perf_counter() - kernel_start
            density_chunk_fractional.clear()
            density_chunk_reference.clear()
    inv_reference = np.linalg.inv(reference_cell)
    times = []
    reference_fractional_frames = []
    all_reference_fractional_frames = []
    all_positions = []
    all_cells = []
    all_unwrapped_positions = []
    native_unwrapped_available = True
    previous_wrapped = None
    image_offsets = None
    previous_cell_for_inverse = None
    inverse_cell = None

    for frame_index, time_ps, cell, positions, explicit_unwrapped in _iter_all_frames(trajectory_path, species):
        if inverse_cell is None or previous_cell_for_inverse is None or not np.array_equal(cell, previous_cell_for_inverse):
            inverse_cell = np.linalg.inv(cell)
            previous_cell_for_inverse = np.asarray(cell, dtype=float).copy()
        fractional = positions @ inverse_cell
        wrapped_fractional = fractional - np.floor(fractional)
        if previous_wrapped is None:
            image_offsets = np.zeros_like(wrapped_fractional)
        else:
            assert image_offsets is not None
            image_offsets -= np.round(wrapped_fractional - previous_wrapped)
        previous_wrapped = wrapped_fractional
        if frame_index % frame_stride != 0:
            continue
        if max_frames is not None and len(times) >= max_frames:
            break
        all_positions.append(positions)
        all_cells.append(cell)
        native_unwrapped_available = native_unwrapped_available and explicit_unwrapped is not None
        all_unwrapped_positions.append(
            explicit_unwrapped
            if explicit_unwrapped is not None
            else (wrapped_fractional + image_offsets) @ model_cell
        )
        mobile_wrapped_fractional = wrapped_fractional[mobile_indices]

        reference_fractional = (wrapped_fractional @ model_cell @ inv_reference) % 1.0
        all_reference_fractional_frames.append(reference_fractional.astype(np.float32, copy=False))
        mobile_reference_fractional = reference_fractional[mobile_indices]
        if use_cuda:
            density_chunk_fractional.append(wrapped_fractional)
            density_chunk_reference.append(reference_fractional)
            if len(density_chunk_fractional) >= density_chunk_size:
                flush_cuda_density_chunk()
        else:
            model_indices = np.floor(mobile_wrapped_fractional * model_shape[None, :]).astype(int) % model_shape[None, :]
            np.add.at(model_counts, (model_indices[:, 0], model_indices[:, 1], model_indices[:, 2]), 1)
            mobile_reference_indices = np.floor(mobile_reference_fractional * reference_shape[None, :]).astype(int) % reference_shape[None, :]
            np.add.at(reference_counts, (mobile_reference_indices[:, 0], mobile_reference_indices[:, 1], mobile_reference_indices[:, 2]), 1)
            all_reference_indices = np.floor(reference_fractional * reference_shape[None, :]).astype(int) % reference_shape[None, :]
            for element, indices in element_indices.items():
                selected = all_reference_indices[indices]
                np.add.at(element_reference_counts[element], (selected[:, 0], selected[:, 1], selected[:, 2]), 1)
        times.append(float(time_ps))
        if cache_fractional:
            reference_fractional_frames.append(mobile_reference_fractional.astype(np.float32, copy=False))

    if use_cuda:
        flush_cuda_density_chunk()
        model_counts = np.asarray(d_model_counts.copy_to_host(), dtype=np.int64)
        reference_counts = np.asarray(d_reference_counts.copy_to_host(), dtype=np.int64)
        element_counts_host = np.asarray(d_element_counts.copy_to_host(), dtype=np.int64).reshape((len(species_names), *reference_shape.tolist()))
        element_reference_counts = {element: element_counts_host[index] for index, element in enumerate(species_names)}
    times_array = np.asarray(times, dtype=float)
    return {
        "reference_counts": reference_counts,
        "model_counts": model_counts,
        "element_reference_counts": element_reference_counts,
        "element_atom_counts": {element: int(len(indices)) for element, indices in element_indices.items()},
        "mobile_ion_count": len(mobile_indices),
        "reference_fractional_frames": np.asarray(reference_fractional_frames, dtype=np.float32) if cache_fractional else None,
        "all_reference_fractional_frames": np.asarray(all_reference_fractional_frames, dtype=np.float32),
        "all_positions": np.asarray(all_positions, dtype=float),
        "all_cells": np.asarray(all_cells, dtype=float),
        "unwrapped_positions": np.asarray(all_unwrapped_positions, dtype=float),
        "native_unwrapped_available": native_unwrapped_available,
        "times_ps_array": times_array,
        "frame_count": int(len(times_array)),
        "time_start_ps": float(times_array[0]) if len(times_array) else None,
        "time_stop_ps": float(times_array[-1]) if len(times_array) else None,
        "dt_ps_median": float(np.median(np.diff(times_array))) if len(times_array) > 1 else None,
        "backend": backend,
        "cuda_kernel_s": float(density_cuda_kernel_s),
    }


def _iter_all_frames(
    path: Path,
    expected_species: list[str],
):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as data:
            positions = np.asarray(data["positions"], dtype=float)
            unwrapped = (
                np.asarray(data["unwrapped_positions"], dtype=float)
                if "unwrapped_positions" in data.files
                else None
            )
            cells = np.asarray(data["cells"], dtype=float)
            # GPUMD stores info_Time in femtoseconds; the normalized contract uses ps.
            times = (np.asarray(data["info_Time"], dtype=float) * 1e-3
                     if "info_Time" in data.files else np.arange(len(positions), dtype=float))
        if positions.ndim != 3 or positions.shape[1:] != (len(expected_species), 3):
            raise ValueError(f"compressed trajectory shape does not match model in {path}: {positions.shape}")
        if cells.shape != (len(positions), 3, 3) or len(times) != len(positions):
            raise ValueError(f"compressed trajectory cells/times mismatch in {path}")
        for frame_index, (time_ps, cell, frame_positions) in enumerate(zip(times, cells, positions)):
            if not np.all(np.isfinite(cell)) or not np.all(np.isfinite(frame_positions)) or not math.isfinite(float(time_ps)):
                raise ValueError(f"trajectory frame {frame_index} contains non-finite values in {path}")
            if abs(float(np.linalg.det(cell))) < 1e-12:
                raise ValueError(f"trajectory frame {frame_index} has a singular cell in {path}")
            yield (
                frame_index,
                float(time_ps),
                cell,
                frame_positions,
                unwrapped[frame_index] if unwrapped is not None else None,
            )
        return
    frame_index = 0
    with path.open("r", encoding="utf-8") as handle:
        while True:
            count_line = handle.readline()
            if not count_line:
                break
            if not count_line.strip():
                continue
            atom_count = int(count_line.strip())
            if atom_count != len(expected_species):
                raise ValueError(f"trajectory atom count changed to {atom_count} in {path}")
            comment = handle.readline().strip()
            if not comment:
                raise ValueError(f"trajectory frame {frame_index} has no comment line in {path}")
            cell = _parse_lattice(comment)
            properties = _parse_properties(comment)
            offsets: dict[str, tuple[int, int]] = {}
            column = 0
            for property_spec in properties:
                offsets[property_spec.name] = (column, column + property_spec.count)
                column += property_spec.count
            if "species" not in offsets or "position" not in offsets:
                raise ValueError(f"trajectory frame {frame_index} is missing species/position in {path}")
            positions = np.empty((atom_count, 3), dtype=float)
            explicit_unwrapped = (
                np.empty((atom_count, 3), dtype=float)
                if "unwrapped_position" in offsets
                else None
            )
            for atom_index in range(atom_count):
                row = handle.readline().split()
                if len(row) != column:
                    raise ValueError(
                        f"trajectory frame {frame_index} expected {column} columns, got {len(row)} in {path}"
                    )
                species_start, species_stop = offsets["species"]
                if species_stop - species_start != 1 or row[species_start] != expected_species[atom_index]:
                    raise ValueError(f"trajectory species ordering changed in frame {frame_index} of {path}")
                start, stop = offsets["position"]
                if stop - start != 3:
                    raise ValueError(f"trajectory position must have three columns in {path}")
                positions[atom_index] = [float(value) for value in row[start:stop]]
                if explicit_unwrapped is not None:
                    start, stop = offsets["unwrapped_position"]
                    if stop - start != 3:
                        raise ValueError(f"trajectory unwrapped_position must have three columns in {path}")
                    explicit_unwrapped[atom_index] = [float(value) for value in row[start:stop]]
            time_ps = _parse_time_ps(comment, frame_index)
            if not np.all(np.isfinite(cell)) or not np.all(np.isfinite(positions)) or not math.isfinite(time_ps):
                raise ValueError(f"trajectory frame {frame_index} contains non-finite values in {path}")
            if explicit_unwrapped is not None and not np.all(np.isfinite(explicit_unwrapped)):
                raise ValueError(f"trajectory frame {frame_index} contains non-finite unwrapped positions in {path}")
            if abs(float(np.linalg.det(cell))) < 1e-12:
                raise ValueError(f"trajectory frame {frame_index} has a singular cell in {path}")
            yield frame_index, time_ps, cell, positions, explicit_unwrapped
            frame_index += 1


def _assignment_pass(
    dump_path: Path,
    mobile_indices: list[int],
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    sites: list[dict[str, Any]],
    *,
    assignment_radius: float,
    min_residence_ps: float,
    chunk_frames: int,
    max_frames: int | None,
    frame_stride: int,
    backend: str,
) -> dict[str, Any]:
    if not sites:
        return {
            "schema_version": "md-stream-site-graph-v1",
            "status": "no_sites",
            "sites": [],
            "edges": [],
            "jumps": [],
            "assigned_fraction": 0.0,
            "metadata": {"assignment_radius_angstrom": assignment_radius, "assignment_backend": backend},
        }

    site_fractional = np.asarray([site["fractional_center"] for site in sites], dtype=np.float32)
    inv_reference = np.linalg.inv(reference_cell)
    edge_counts: dict[tuple[int, int], int] = {}
    residence_totals: dict[int, float] = {}
    jumps: list[dict[str, Any]] = []
    current_site: np.ndarray | None = None
    current_start: np.ndarray | None = None
    assigned_count = 0
    total_count = 0
    last_time = None
    chunk_fractional = []
    chunk_times = []

    for frame_index, time_ps, cell, mobile_positions in _iter_mobile_frames(dump_path, mobile_indices):
        if frame_index % frame_stride != 0:
            continue
        if max_frames is not None and total_count // len(mobile_indices) >= max_frames:
            break
        fractional = mobile_positions @ np.linalg.inv(cell)
        wrapped_fractional = fractional - np.floor(fractional)
        reference_fractional = (wrapped_fractional @ model_cell @ inv_reference) % 1.0
        chunk_fractional.append(reference_fractional.astype(np.float32, copy=False))
        chunk_times.append(time_ps)
        if len(chunk_fractional) >= chunk_frames:
            assignments = _assign_sites(np.asarray(chunk_fractional, dtype=np.float32), site_fractional, reference_cell, assignment_radius, backend)
            current_site, current_start, last_time, assigned, total = _consume_assignment_chunk(
                assignments,
                np.asarray(chunk_times, dtype=float),
                current_site,
                current_start,
                last_time,
                edge_counts,
                residence_totals,
                jumps,
                mobile_indices,
                min_residence_ps,
            )
            assigned_count += assigned
            total_count += total
            chunk_fractional = []
            chunk_times = []

    if chunk_fractional:
        assignments = _assign_sites(np.asarray(chunk_fractional, dtype=np.float32), site_fractional, reference_cell, assignment_radius, backend)
        current_site, current_start, last_time, assigned, total = _consume_assignment_chunk(
            assignments,
            np.asarray(chunk_times, dtype=float),
            current_site,
            current_start,
            last_time,
            edge_counts,
            residence_totals,
            jumps,
            mobile_indices,
            min_residence_ps,
        )
        assigned_count += assigned
        total_count += total

    if current_site is not None and current_start is not None and last_time is not None:
        for site_index, start in zip(current_site, current_start):
            if site_index >= 0:
                key = int(site_index)
                residence_totals[key] = residence_totals.get(key, 0.0) + max(0.0, float(last_time - start))

    edges = []
    total_time = max(0.0, float(last_time - jumps[0]["time_ps"])) if jumps and last_time is not None else 0.0
    for (source, target), count in sorted(edge_counts.items()):
        source_fractional = np.asarray(sites[source]["fractional_center"], dtype=float)
        target_fractional = np.asarray(sites[target]["fractional_center"], dtype=float)
        delta_fractional = target_fractional - source_fractional
        image_translation = -np.round(delta_fractional).astype(int)
        delta_fractional += image_translation
        edges.append(
            {
                "source": sites[source]["site_id"],
                "target": sites[target]["site_id"],
                "target_periodic_image_translation": image_translation.tolist(),
                "jump_count": count,
                "rate_ps_inv": count / total_time if total_time > 0 else None,
                "distance_angstrom": float(np.linalg.norm(delta_fractional @ reference_cell)),
            }
        )

    for site in sites:
        site_index = int(site["site_index"])
        site["residence_time_ps"] = residence_totals.get(site_index, 0.0)

    return {
        "schema_version": "md-stream-site-graph-v1",
        "status": "usable" if edges else "censored_no_jump",
        "sites": sites,
        "edges": edges,
        "jumps": jumps,
        "assigned_fraction": assigned_count / total_count if total_count else 0.0,
        "metadata": {
            "assignment_radius_angstrom": assignment_radius,
            "min_residence_ps": min_residence_ps,
            "jump_rate_total_time_ps": total_time,
            "assignment_backend": backend,
        },
    }


def _assignment_pass_cached(
    fractional_frames: np.ndarray,
    times_ps: np.ndarray,
    mobile_indices: list[int],
    reference_cell: np.ndarray,
    sites: list[dict[str, Any]],
    *,
    assignment_radius: float,
    min_residence_ps: float,
    chunk_frames: int,
    backend: str,
    collect_assignments: bool = False,
) -> dict[str, Any]:
    if not sites:
        return {
            "schema_version": "md-stream-site-graph-v1",
            "status": "no_sites",
            "sites": [],
            "edges": [],
            "jumps": [],
            "assigned_fraction": 0.0,
            "metadata": {"assignment_radius_angstrom": assignment_radius, "assignment_backend": backend},
        }

    site_fractional = np.asarray([site["fractional_center"] for site in sites], dtype=np.float32)
    edge_counts: dict[tuple[int, int], int] = {}
    residence_totals: dict[int, float] = {}
    jumps: list[dict[str, Any]] = []
    current_site: np.ndarray | None = None
    current_start: np.ndarray | None = None
    assigned_count = 0
    total_count = 0
    last_time = None
    assignment_chunks = []

    for start in range(0, len(times_ps), chunk_frames):
        stop = min(start + chunk_frames, len(times_ps))
        assignments = _assign_sites(fractional_frames[start:stop], site_fractional, reference_cell, assignment_radius, backend)
        if collect_assignments:
            assignment_chunks.append(assignments)
        current_site, current_start, last_time, assigned, total = _consume_assignment_chunk(
            assignments,
            times_ps[start:stop],
            current_site,
            current_start,
            last_time,
            edge_counts,
            residence_totals,
            jumps,
            mobile_indices,
            min_residence_ps,
        )
        assigned_count += assigned
        total_count += total

    if current_site is not None and current_start is not None and last_time is not None:
        for site_index, start in zip(current_site, current_start):
            if site_index >= 0:
                key = int(site_index)
                residence_totals[key] = residence_totals.get(key, 0.0) + max(0.0, float(last_time - start))

    edges = _build_edges(sites, edge_counts, jumps, last_time, reference_cell)
    for site in sites:
        site_index = int(site["site_index"])
        site["residence_time_ps"] = residence_totals.get(site_index, 0.0)

    total_time = max(0.0, float(last_time - jumps[0]["time_ps"])) if jumps and last_time is not None else 0.0
    result = {
        "schema_version": "md-stream-site-graph-v1",
        "status": "usable" if edges else "censored_no_jump",
        "sites": sites,
        "edges": edges,
        "jumps": jumps,
        "assigned_fraction": assigned_count / total_count if total_count else 0.0,
        "metadata": {
            "assignment_radius_angstrom": assignment_radius,
            "min_residence_ps": min_residence_ps,
            "jump_rate_total_time_ps": total_time,
            "assignment_backend": backend,
            "assignment_source": "cached_reference_fractional",
        },
    }
    if collect_assignments:
        result["_assignments"] = np.concatenate(assignment_chunks, axis=0) if assignment_chunks else np.empty((0, len(mobile_indices)), dtype=np.int16)
    return result


def _build_edges(
    sites: list[dict[str, Any]],
    edge_counts: dict[tuple[int, int], int],
    jumps: list[dict[str, Any]],
    last_time: float | None,
    reference_cell: np.ndarray,
) -> list[dict[str, Any]]:
    edges = []
    total_time = max(0.0, float(last_time - jumps[0]["time_ps"])) if jumps and last_time is not None else 0.0
    for (source, target), count in sorted(edge_counts.items()):
        source_fractional = np.asarray(sites[source]["fractional_center"], dtype=float)
        target_fractional = np.asarray(sites[target]["fractional_center"], dtype=float)
        delta_fractional = target_fractional - source_fractional
        image_translation = -np.round(delta_fractional).astype(int)
        delta_fractional += image_translation
        edges.append(
            {
                "source": sites[source]["site_id"],
                "target": sites[target]["site_id"],
                "target_periodic_image_translation": image_translation.tolist(),
                "jump_count": count,
                "rate_ps_inv": count / total_time if total_time > 0 else None,
                "distance_angstrom": float(np.linalg.norm(delta_fractional @ reference_cell)),
            }
        )
    return edges


def _build_candidate_network_v2(
    assignments: np.ndarray,
    fractional_frames: np.ndarray,
    times_ps: np.ndarray,
    mobile_indices: list[int],
    reference_cell: np.ndarray,
    sites: list[dict[str, Any]],
    *,
    min_residence_ps: float,
    max_transition_ps: float,
) -> dict[str, Any]:
    observation_time = float(times_ps[-1] - times_ps[0]) if len(times_ps) > 1 else 0.0
    site_fractional = np.asarray([site["fractional_center"] for site in sites], dtype=float)
    residence_totals = np.zeros(len(sites), dtype=float)
    jumps: list[dict[str, Any]] = []

    for ion_offset, atom_index in enumerate(mobile_indices):
        sequence = assignments[:, ion_offset]
        segments = _residence_segments_v2(sequence, times_ps)
        stable = [
            segment
            for segment in segments
            if segment["site_index"] >= 0 and segment["duration_ps"] >= min_residence_ps
        ]
        for segment in stable:
            residence_totals[segment["site_index"]] += segment["duration_ps"]

        wrapped = fractional_frames[:, ion_offset].astype(float)
        unwrapped = np.empty_like(wrapped)
        if len(wrapped):
            unwrapped[0] = wrapped[0]
            if len(wrapped) > 1:
                delta = np.diff(wrapped, axis=0)
                delta -= np.round(delta)
                unwrapped[1:] = wrapped[0] + np.cumsum(delta, axis=0)

        ion_jumps = []
        for source, target in zip(stable, stable[1:]):
            if source["site_index"] == target["site_index"]:
                continue
            transition_time = max(0.0, float(target["start_ps"] - source["end_ps"]))
            if transition_time > max_transition_ps:
                continue
            source_index = max(source["start_index"], source["stop_index"] - 1)
            target_index = target["start_index"]
            source_image = np.rint(unwrapped[source_index] - site_fractional[source["site_index"]]).astype(int)
            target_image = np.rint(unwrapped[target_index] - site_fractional[target["site_index"]]).astype(int)
            translation = target_image - source_image
            ion_jumps.append(
                {
                    "atom_index": int(atom_index),
                    "source": f"site_{source['site_index']}",
                    "target": f"site_{target['site_index']}",
                    "target_periodic_image_translation": translation.tolist(),
                    "time_ps": float(target["start_ps"]),
                    "source_residence_ps": float(source["duration_ps"]),
                    "target_residence_ps": float(target["duration_ps"]),
                    "transition_time_ps": transition_time,
                    "is_backjump": False,
                }
            )
        for index in range(len(ion_jumps) - 1):
            current = ion_jumps[index]
            following = ion_jumps[index + 1]
            reverse = current["source"] == following["target"] and current["target"] == following["source"]
            if reverse and following["time_ps"] - current["time_ps"] <= 5.0:
                current["is_backjump"] = True
        jumps.extend(ion_jumps)

    edge_groups: dict[tuple[int, int, tuple[int, int, int]], list[dict[str, Any]]] = {}
    for jump in jumps:
        source = int(jump["source"].split("_")[-1])
        target = int(jump["target"].split("_")[-1])
        translation = tuple(int(value) for value in jump["target_periodic_image_translation"])
        edge_groups.setdefault((source, target, translation), []).append(jump)

    edges = []
    total_exposure = observation_time * len(mobile_indices)
    for (source, target, translation), edge_jumps in sorted(edge_groups.items()):
        count = len(edge_jumps)
        delta_fractional = site_fractional[target] + np.asarray(translation, dtype=float) - site_fractional[source]
        source_exposure = float(residence_totals[source])
        edges.append(
            {
                "source": f"site_{source}",
                "target": f"site_{target}",
                "target_periodic_image_translation": list(translation),
                "jump_count": count,
                "system_event_rate_ps_inv": count / observation_time if observation_time > 0 else None,
                "per_ion_event_rate_ps_inv": count / total_exposure if total_exposure > 0 else None,
                "source_exposure_rate_ps_inv": count / source_exposure if source_exposure > 0 else None,
                "source_residence_time_ps": source_exposure,
                "distance_angstrom": float(np.linalg.norm(delta_fractional @ reference_cell)),
                "backjump_fraction": sum(bool(jump["is_backjump"]) for jump in edge_jumps) / count,
            }
        )

    candidate_sites = []
    for site in sites:
        candidate = dict(site)
        site_index = int(site["site_index"])
        candidate["peak_voxel_fraction"] = candidate.get("occupancy_fraction")
        candidate["stable_residence_time_ps_v2"] = float(residence_totals[site_index])
        candidate["residence_occupancy_fraction_v2"] = (
            float(residence_totals[site_index] / total_exposure) if total_exposure > 0 else 0.0
        )
        candidate_sites.append(candidate)

    return {
        "schema_version": "md-stream-site-graph-v2-candidate",
        "status": "usable" if edges else "censored_no_jump",
        "sites": candidate_sites,
        "edges": edges,
        "jumps": jumps,
        "jump_count": len(jumps),
        "stable_assigned_fraction": float(np.sum(residence_totals) / total_exposure) if total_exposure > 0 else 0.0,
        "metadata": {
            "min_residence_ps": min_residence_ps,
            "max_transition_ps": max_transition_ps,
            "observation_time_ps": observation_time,
            "mobile_ion_count": len(mobile_indices),
            "rate_definitions": {
                "system_event_rate_ps_inv": "edge jumps / trajectory observation time",
                "per_ion_event_rate_ps_inv": "edge jumps / (observation time * mobile ion count)",
                "source_exposure_rate_ps_inv": "edge jumps / stable residence time at source site",
            },
        },
    }


def _residence_segments_v2(sequence: np.ndarray, times_ps: np.ndarray) -> list[dict[str, Any]]:
    if len(sequence) == 0:
        return []
    changes = (np.flatnonzero(sequence[1:] != sequence[:-1]) + 1).tolist()
    boundaries = [0, *changes, len(sequence)]
    segments = []
    for start, stop in zip(boundaries, boundaries[1:]):
        end_ps = float(times_ps[stop]) if stop < len(times_ps) else float(times_ps[-1])
        start_ps = float(times_ps[start])
        segments.append(
            {
                "site_index": int(sequence[start]),
                "start_index": start,
                "stop_index": stop,
                "start_ps": start_ps,
                "end_ps": end_ps,
                "duration_ps": max(0.0, end_ps - start_ps),
            }
        )
    return segments


def _assign_sites(
    fractional: np.ndarray,
    site_fractional: np.ndarray,
    reference_cell: np.ndarray,
    assignment_radius: float,
    backend: str,
) -> np.ndarray:
    if backend == "numba-cuda":
        return _assign_sites_cuda(fractional, site_fractional, reference_cell, assignment_radius)
    delta = fractional[:, :, None, :] - site_fractional[None, None, :, :]
    delta -= np.round(delta)
    cartesian_delta = delta @ reference_cell.astype(np.float32)
    distances2 = np.sum(cartesian_delta * cartesian_delta, axis=3)
    nearest = np.argmin(distances2, axis=2).astype(np.int16)
    nearest_distance2 = np.take_along_axis(distances2, nearest[:, :, None], axis=2)[:, :, 0]
    return np.where(nearest_distance2 <= assignment_radius * assignment_radius, nearest, -1).astype(np.int16)


def _assign_sites_cuda(
    fractional: np.ndarray,
    site_fractional: np.ndarray,
    reference_cell: np.ndarray,
    assignment_radius: float,
) -> np.ndarray:
    if cuda is None:
        raise RuntimeError("numba.cuda is not importable")
    output = np.empty(fractional.shape[:2], dtype=np.int16)
    d_fractional = cuda.to_device(np.ascontiguousarray(fractional, dtype=np.float32))
    d_sites = cuda.to_device(np.ascontiguousarray(site_fractional, dtype=np.float32))
    d_cell = cuda.to_device(np.ascontiguousarray(reference_cell, dtype=np.float32))
    d_output = cuda.device_array(output.shape, dtype=np.int16)
    threads = 256
    blocks = (output.size + threads - 1) // threads
    _assign_sites_cuda_kernel[blocks, threads](d_fractional, d_sites, d_cell, float(assignment_radius * assignment_radius), d_output)
    d_output.copy_to_host(output)
    return output


def _consume_assignment_chunk(
    assignments: np.ndarray,
    times: np.ndarray,
    current_site: np.ndarray | None,
    current_start: np.ndarray | None,
    last_time: float | None,
    edge_counts: dict[tuple[int, int], int],
    residence_totals: dict[int, float],
    jumps: list[dict[str, Any]],
    mobile_indices: list[int],
    min_residence_ps: float,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    if current_site is None:
        current_site = assignments[0].copy()
        current_start = np.full(assignments.shape[1], times[0], dtype=float)
        last_time = float(times[0])

    assigned = int(np.count_nonzero(assignments >= 0))
    total = int(assignments.size)
    assert current_start is not None

    for ion_offset in range(assignments.shape[1]):
        sequence = assignments[:, ion_offset]
        previous = np.empty_like(sequence)
        previous[0] = current_site[ion_offset]
        previous[1:] = sequence[:-1]
        for row_index in np.flatnonzero(sequence != previous):
            time_ps = float(times[row_index])
            old_site = int(current_site[ion_offset])
            new_site = int(sequence[row_index])
            duration = float(time_ps - current_start[ion_offset])
            if old_site >= 0:
                residence_totals[old_site] = residence_totals.get(old_site, 0.0) + max(0.0, duration)
            if old_site >= 0 and new_site >= 0 and duration >= min_residence_ps:
                key = (old_site, new_site)
                edge_counts[key] = edge_counts.get(key, 0) + 1
                jumps.append(
                    {
                        "atom_index": int(mobile_indices[ion_offset]),
                        "source": f"site_{old_site}",
                        "target": f"site_{new_site}",
                        "time_ps": time_ps,
                        "source_residence_ps": duration,
                    }
                )
            current_site[ion_offset] = new_site
            current_start[ion_offset] = time_ps
    last_time = float(times[-1])
    return current_site, current_start, float(last_time), assigned, total


def _detect_sites_from_grid(
    counts: np.ndarray,
    reference_cell: np.ndarray,
    *,
    density_sigma_angstrom: float,
    max_sites: int,
    min_site_distance: float,
) -> list[dict[str, Any]]:
    grid_shape = np.asarray(counts.shape, dtype=float)
    lengths = np.linalg.norm(reference_cell, axis=1)
    spacing = lengths / grid_shape
    sigma_grid = np.maximum(density_sigma_angstrom / np.maximum(spacing, 1e-12), 0.5)
    smooth = gaussian_filter(counts.astype(float), sigma=sigma_grid, mode="wrap")
    local_max = smooth == maximum_filter(smooth, size=3, mode="wrap")
    nonzero = smooth[smooth > 0]
    if len(nonzero) == 0:
        return []
    threshold = max(float(np.quantile(nonzero, 0.95)), 0.03 * float(np.max(smooth)))
    candidates = np.argwhere(local_max & (smooth >= threshold))
    if len(candidates) == 0:
        candidates = np.argwhere(smooth > 0)
    values = smooth[tuple(candidates.T)]
    order = np.argsort(values)[::-1]
    selected: list[dict[str, Any]] = []
    total_counts = float(np.sum(counts))
    shape_int = np.asarray(counts.shape, dtype=int)
    for candidate_index in order:
        index = candidates[candidate_index]
        fractional = (index.astype(float) + 0.5) / grid_shape
        if any(_pbc_distance(fractional, np.asarray(site["fractional_center"]), reference_cell) < min_site_distance for site in selected):
            continue
        cartesian = fractional @ reference_cell
        count = float(counts[tuple(index)])
        selected.append(
            {
                "site_index": len(selected),
                "site_id": f"site_{len(selected)}",
                "grid_index": index.astype(int).tolist(),
                "grid_shape": shape_int.tolist(),
                "fractional_center": fractional.round(10).tolist(),
                "cartesian_center": cartesian.round(10).tolist(),
                "density_count": count,
                "smoothed_density": float(values[candidate_index]),
                "occupancy_fraction": count / total_counts if total_counts else 0.0,
            }
        )
        if max_sites > 0 and len(selected) >= max_sites:
            break
    return selected


def _pbc_distance(left_fractional: np.ndarray, right_fractional: np.ndarray, cell: np.ndarray) -> float:
    delta = left_fractional - right_fractional
    delta -= np.round(delta)
    return float(np.linalg.norm(delta @ cell))


def _resolve_grid_shape(cell: np.ndarray, spacing_angstrom: float, fallback_size: int, min_grid: int, max_grid: int) -> list[int]:
    if spacing_angstrom <= 0:
        return [int(fallback_size), int(fallback_size), int(fallback_size)]
    lengths = np.linalg.norm(cell, axis=1)
    shape = np.ceil(lengths / spacing_angstrom).astype(int)
    shape = np.clip(shape, int(min_grid), int(max_grid))
    return shape.tolist()


def _select_assignment_backend(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        _probe_cuda_backend()
    except Exception as exc:
        if requested == "numba-cuda":
            raise RuntimeError(f"Requested --backend numba-cuda, but the CUDA kernel probe failed: {exc}") from exc
        print(f"[WARN] CUDA kernel probe failed; falling back to CPU: {exc}", file=sys.stderr)
        return "cpu"
    return "numba-cuda"


def _probe_cuda_backend() -> None:
    if cuda is None or not cuda.is_available():
        raise RuntimeError("numba.cuda is unavailable")
    probe_size = 128 * 256
    result = _assign_sites_cuda(
        np.zeros((probe_size, 1, 3), dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        np.eye(3, dtype=np.float32),
        1.0,
    )
    if result.shape != (probe_size, 1) or not np.all(result == 0):
        raise RuntimeError("CUDA assignment probe returned an invalid result")


def _write_density_npz(path: Path, counts: np.ndarray, cell: np.ndarray) -> None:
    total = float(np.sum(counts))
    probability = counts.astype(float) / total if total else counts.astype(float)
    _atomic_savez(path, density_counts=counts, density_probability=probability, cell=cell)


def _write_element_density_npz(
    path: Path,
    counts: np.ndarray,
    cell: np.ndarray,
    *,
    species: str,
    atom_count: int,
    frame_count: int,
) -> None:
    total = float(np.sum(counts))
    probability = counts.astype(float) / total if total else counts.astype(float)
    voxel_volume = abs(float(np.linalg.det(cell))) / float(np.prod(counts.shape))
    number_density = counts.astype(float) / (frame_count * voxel_volume) if frame_count > 0 else counts.astype(float)
    _atomic_savez(
        path,
        density_counts=counts,
        density_probability=probability,
        density_number_per_angstrom3=number_density,
        cell=cell,
        element=np.asarray(species),
        atom_count=np.asarray(atom_count, dtype=np.int64),
        frame_count=np.asarray(frame_count, dtype=np.int64),
        voxel_volume_angstrom3=np.asarray(voxel_volume),
    )


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temp_name, **arrays)
        with np.load(temp_name) as check:
            if not check.files:
                raise ValueError(f"empty NPZ output: {path}")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _write_candidate_network_v2(output_dir: Path, network: dict[str, Any]) -> None:
    jumps_path = output_dir / "migration_jumps_v2_candidate.csv"
    with jumps_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "atom_index",
            "source",
            "target",
            "target_periodic_image_translation",
            "time_ps",
            "source_residence_ps",
            "target_residence_ps",
            "transition_time_ps",
            "is_backjump",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for jump in network["jumps"]:
            row = dict(jump)
            row["target_periodic_image_translation"] = " ".join(str(value) for value in row["target_periodic_image_translation"])
            writer.writerow(row)

    edges_path = output_dir / "migration_edges_v2_candidate.csv"
    with edges_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "source",
            "target",
            "target_periodic_image_translation",
            "jump_count",
            "system_event_rate_ps_inv",
            "per_ion_event_rate_ps_inv",
            "source_exposure_rate_ps_inv",
            "source_residence_time_ps",
            "distance_angstrom",
            "backjump_fraction",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for edge in network["edges"]:
            row = dict(edge)
            row["target_periodic_image_translation"] = " ".join(str(value) for value in row["target_periodic_image_translation"])
            writer.writerow(row)

    sites_path = output_dir / "migration_sites_v2_candidate.csv"
    with sites_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "site_id",
            "peak_voxel_fraction",
            "stable_residence_time_ps_v2",
            "residence_occupancy_fraction_v2",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for site in network["sites"]:
            writer.writerow({name: site.get(name) for name in fieldnames})

    graph_payload = {key: value for key, value in network.items() if key != "jumps"}
    graph_payload["jumps_file"] = jumps_path.name
    _write_json(output_dir / "migration_site_graph_v2_candidate.json", graph_payload)


def _validate_compact_outputs(output_dir: Path, densities: dict[str, Any]) -> None:
    if densities["frame_count"] <= 0:
        raise ValueError("cannot delete trajectory after processing zero frames")
    expected_mobile = densities["frame_count"] * densities["mobile_ion_count"]
    if int(np.sum(densities["reference_counts"])) != expected_mobile:
        raise ValueError("mobile reference-cell density count is not conserved")
    required = [
        "migration_summary.json",
        "migration_run_summary.json",
        "migration_jumps.csv",
        "migration_site.csv",
        "migration_edges.csv",
        "migration_site_graph.json",
        "unit_cell_graph_features.npz",
    ]
    missing = [name for name in required if not (output_dir / name).is_file()]
    if missing:
        raise ValueError(f"compact high-density outputs are missing: {missing}")
    run_summary = json.loads((output_dir / "migration_run_summary.json").read_text(encoding="utf-8"))
    if run_summary.get("trajectory_temperature_quality", {}).get("status") != "passed":
        raise ValueError("trajectory temperature quality was not checked before trajectory deletion")
    if not run_summary["skip_bottlenecks"]:
        required_bottlenecks = ["migration_bottlenecks.csv"]
        if run_summary["radius_model"] == RADIUS_MODEL:
            required_bottlenecks.append("migration_bottlenecks_v2.csv")
        if any(not (output_dir / name).is_file() for name in required_bottlenecks):
            raise ValueError("required bottleneck tables are missing before trajectory deletion")
    json.loads((output_dir / "migration_summary.json").read_text(encoding="utf-8"))
    json.loads((output_dir / "migration_site_graph.json").read_text(encoding="utf-8"))
    validate_site_outputs(output_dir)
    with (output_dir / "migration_jumps.csv").open(newline="") as handle:
        jump_counts = Counter(
            (row["site_species"], row["source_site_id"], row["target_site_id"], row["target_periodic_image_translation"])
            for row in csv.DictReader(handle)
        )
    with (output_dir / "migration_edges.csv").open(newline="") as handle:
        edge_counts = Counter({
            (row["site_species"], row["source_site_id"], row["target_site_id"], row["target_periodic_image_translation"]): int(row["jump_count"])
            for row in csv.DictReader(handle)
        })
    if jump_counts != edge_counts:
        raise ValueError("migration jump events do not match edge counts")
    with np.load(output_dir / "unit_cell_graph_features.npz") as data:
        if "density_element_counts" not in data:
            raise ValueError("unified graph NPZ is missing density_element_counts")
        validate_density_arrays(data)
        mobile = np.asarray(data["unit_cell_is_mobile_species"], dtype=bool)
        mobile_conductivity = np.asarray(data["unit_cell_conductivity_total_mS_cm"], dtype=float)[mobile]
        if not np.all(np.isfinite(mobile_conductivity)):
            raise ValueError("unified graph NPZ has unresolved mobile-ion conductivity")
        unit_species = np.asarray(data["unit_cell_species"])
        unit_conductivity = np.asarray(data["unit_cell_conductivity_xyz_mS_cm"], dtype=float)
        element_species = np.asarray(data["element_species"])
        element_conductivity = np.asarray(data["element_conductivity_xyz_mS_cm"], dtype=float)
        element_charge_status = np.asarray(data["element_formal_charge_resolution_status"])
        for index, element in enumerate(element_species):
            if element_charge_status[index] == "resolved" and not np.allclose(
                element_conductivity[index],
                np.sum(unit_conductivity[unit_species == element], axis=0),
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError(f"element conductivity does not equal unit-cell node sum: {element}")


def _write_migration_site_csv(path: Path, sites: list[dict[str, Any]], unit_cell_atom_count: int) -> None:
    """Write sites with the first rows aligned to one-based unit-cell atom IDs."""
    fieldnames = [
        "unit_cell_atom_index", "site_id", "fractional_x", "fractional_y", "fractional_z",
        "cartesian_x", "cartesian_y", "cartesian_z", "density_count", "occupancy_fraction",
        "residence_time_ps",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, site in enumerate(sites):
            unit_index = row_index + 1 if row_index < unit_cell_atom_count else ""
            writer.writerow({
                "unit_cell_atom_index": unit_index,
                "site_id": site["site_id"],
                "fractional_x": site["fractional_center"][0],
                "fractional_y": site["fractional_center"][1],
                "fractional_z": site["fractional_center"][2],
                "cartesian_x": site["cartesian_center"][0],
                "cartesian_y": site["cartesian_center"][1],
                "cartesian_z": site["cartesian_center"][2],
                "density_count": site["density_count"],
                "occupancy_fraction": site["occupancy_fraction"],
                "residence_time_ps": site.get("residence_time_ps", 0.0),
            })


def _compute_periodic_bottlenecks(
    sites: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    host_positions: np.ndarray,
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    host_species: list[str],
    *,
    host_radius: float,
    mobile_radius: float,
    samples_per_edge: int,
    backend: str = "cpu",
) -> list[dict[str, Any]]:
    site_lookup = {site["site_id"]: site for site in sites}
    host_reference_fractional = (host_positions @ np.linalg.inv(reference_cell)) % 1.0
    lattice = Lattice(reference_cell)
    weights = np.linspace(0.0, 1.0, samples_per_edge)
    gram = reference_cell @ reference_cell.T
    orthogonal = np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-10, atol=1e-8)
    if backend == "numba-cuda" and orthogonal and edges:
        edge_sources = np.asarray([site_lookup[edge["source"]]["fractional_center"] for edge in edges], dtype=np.float32)
        edge_targets = np.asarray([site_lookup[edge["target"]]["fractional_center"] for edge in edges], dtype=np.float32)
        edge_translations = np.asarray([edge.get("target_periodic_image_translation", [0, 0, 0]) for edge in edges], dtype=np.float32)
        distances = np.empty((len(edges), samples_per_edge), dtype=np.float32)
        host_indices = np.empty((len(edges), samples_per_edge), dtype=np.int32)
        d_sources = cuda.to_device(edge_sources)
        d_targets = cuda.to_device(edge_targets)
        d_translations = cuda.to_device(edge_translations)
        d_hosts = cuda.to_device(np.ascontiguousarray(host_reference_fractional, dtype=np.float32))
        d_cell = cuda.to_device(np.ascontiguousarray(reference_cell, dtype=np.float32))
        d_distances = cuda.device_array(distances.shape, dtype=np.float32)
        d_host_indices = cuda.device_array(host_indices.shape, dtype=np.int32)
        threads = 256
        blocks = (len(edges) * samples_per_edge + threads - 1) // threads
        _bottleneck_distance_cuda_kernel[blocks, threads](d_sources, d_targets, d_translations, d_hosts, d_cell, d_distances, d_host_indices)
        d_distances.copy_to_host(distances)
        d_host_indices.copy_to_host(host_indices)
        bottlenecks = []
        for edge_index, edge in enumerate(edges):
            values = distances[edge_index] - host_radius - mobile_radius
            center_values = distances[edge_index]
            bottleneck_sample = int(np.argmin(center_values))
            bottlenecks.append({
                "source": edge["source"],
                "target": edge["target"],
                "target_periodic_image_translation": edge.get("target_periodic_image_translation", [0, 0, 0]),
                "min_clearance_angstrom": float(np.min(values)),
                "mean_clearance_angstrom": float(np.mean(values)),
                "q10_clearance_angstrom": float(np.quantile(values, 0.1)),
                "min_host_center_distance_angstrom": float(np.min(center_values)),
                "constraining_host_species": host_species[int(host_indices[edge_index, bottleneck_sample])],
                "radius_model": "legacy_fixed_host_1.4A",
                "host_radius_angstrom": host_radius,
                "mobile_radius_angstrom": mobile_radius,
                "samples_per_edge": samples_per_edge,
            })
        return bottlenecks
    bottlenecks = []
    for edge in edges:
        source = site_lookup[edge["source"]]
        target = site_lookup[edge["target"]]
        source_fractional = np.asarray(source["fractional_center"], dtype=float)
        target_fractional = np.asarray(target["fractional_center"], dtype=float)
        translation = np.asarray(edge.get("target_periodic_image_translation", [0, 0, 0]), dtype=float)
        target_image_fractional = target_fractional + translation
        samples_fractional = source_fractional[None, :] * (1.0 - weights[:, None]) + target_image_fractional[None, :] * weights[:, None]
        clearances = []
        center_distances = []
        nearest_host_indices = []
        for sample in samples_fractional:
            distances = lattice.get_all_distances(sample[None, :], host_reference_fractional)[0]
            nearest_index = int(np.argmin(distances))
            nearest_host_indices.append(nearest_index)
            center_distances.append(float(distances[nearest_index]))
            clearances.append(float(distances[nearest_index] - host_radius - mobile_radius))
        values = np.asarray(clearances, dtype=float)
        center_values = np.asarray(center_distances, dtype=float)
        bottleneck_sample = int(np.argmin(center_values))
        host_offset = nearest_host_indices[bottleneck_sample]
        bottlenecks.append(
            {
                "source": edge["source"],
                "target": edge["target"],
                "target_periodic_image_translation": edge.get("target_periodic_image_translation", [0, 0, 0]),
                "min_clearance_angstrom": float(np.min(values)),
                "mean_clearance_angstrom": float(np.mean(values)),
                "q10_clearance_angstrom": float(np.quantile(values, 0.1)),
                "min_host_center_distance_angstrom": float(np.min(center_values)),
                "constraining_host_species": host_species[host_offset],
                "radius_model": "legacy_fixed_host_1.4A",
                "host_radius_angstrom": host_radius,
                "mobile_radius_angstrom": mobile_radius,
                "samples_per_edge": samples_per_edge,
            }
        )
    return bottlenecks


def _write_bottlenecks(csv_path: Path, json_path: Path | None, bottlenecks: list[dict[str, Any]]) -> None:
    if json_path is not None:
        _write_json(json_path, {"schema_version": "md-periodic-bottlenecks-v1", "edges": bottlenecks})
    fieldnames = [
        "source",
        "target",
        "target_periodic_image_translation",
        "min_clearance_angstrom",
        "mean_clearance_angstrom",
        "q10_clearance_angstrom",
        "min_host_center_distance_angstrom",
        "constraining_host_species",
        "radius_model",
        "host_radius_angstrom",
        "mobile_radius_angstrom",
        "samples_per_edge",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for bottleneck in bottlenecks:
            row = dict(bottleneck)
            row["target_periodic_image_translation"] = " ".join(str(value) for value in row["target_periodic_image_translation"])
            writer.writerow(row)


def _compute_periodic_bottlenecks_v2(
    sites: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    host_positions: np.ndarray,
    reference_cell: np.ndarray,
    host_species: list[str],
    radius_resolution: dict[str, Any],
    mobile_species: list[str],
    *,
    samples_per_edge: int,
) -> list[dict[str, Any]]:
    site_lookup = {site["site_id"]: site for site in sites}
    element_records = radius_resolution["elements"]
    required_records = [element_records.get(species) for species in sorted(set(host_species))]
    missing_host_radius = any(
        record is None or record.get("radius_angstrom") is None for record in required_records
    )
    ambiguous_host_radius = any(
        record is not None and record.get("status") == "ambiguous_radius" for record in required_records
    )
    mobile_radius, mobile_status = resolve_mobile_radius(mobile_species)
    if missing_host_radius:
        resolution_status = "missing_host_radius"
    elif mobile_radius is None:
        resolution_status = mobile_status
    elif ambiguous_host_radius:
        resolution_status = "ambiguous_radius"
    else:
        resolution_status = "resolved"

    host_reference_fractional = (host_positions @ np.linalg.inv(reference_cell)) % 1.0
    lattice = Lattice(reference_cell)
    host_radii = np.asarray(
        [element_records[species]["radius_angstrom"] for species in host_species], dtype=float
    ) if resolution_status != "missing_host_radius" else np.asarray([], dtype=float)
    weights = np.linspace(0.0, 1.0, samples_per_edge)
    bottlenecks = []
    for edge in edges:
        base = {
            "source": edge["source"],
            "target": edge["target"],
            "target_periodic_image_translation": edge.get("target_periodic_image_translation", [0, 0, 0]),
            "bottleneck_throat_radius_angstrom": None,
            "mobile_radius_angstrom": mobile_radius,
            "bottleneck_clearance_angstrom": None,
            "bottleneck_ratio": None,
            "constraining_host_species": None,
            "constraining_host_oxidation_state": None,
            "constraining_host_coordination": None,
            "constraining_host_radius_angstrom": None,
            "radius_model": RADIUS_MODEL,
            "radius_table_version": RADIUS_TABLE_VERSION,
            "radius_resolution_status": resolution_status,
            "path_model": "straight_site_center_v1",
            "samples_per_edge": samples_per_edge,
        }
        if missing_host_radius or mobile_radius is None:
            bottlenecks.append(base)
            continue

        source_fractional = np.asarray(site_lookup[edge["source"]]["fractional_center"], dtype=float)
        target_fractional = np.asarray(site_lookup[edge["target"]]["fractional_center"], dtype=float)
        translation = np.asarray(edge.get("target_periodic_image_translation", [0, 0, 0]), dtype=float)
        target_image_fractional = target_fractional + translation
        samples_fractional = (
            source_fractional[None, :] * (1.0 - weights[:, None])
            + target_image_fractional[None, :] * weights[:, None]
        )
        throat_radius = float("inf")
        constraining_host_index = -1
        for sample in samples_fractional:
            distances = lattice.get_all_distances(sample[None, :], host_reference_fractional)[0]
            surface_distances = distances - host_radii
            sample_host_index = int(np.argmin(surface_distances))
            sample_free_radius = float(surface_distances[sample_host_index])
            if sample_free_radius < throat_radius:
                throat_radius = sample_free_radius
                constraining_host_index = sample_host_index

        constraining_species = host_species[constraining_host_index]
        constraining_record = element_records[constraining_species]
        base.update(
            {
                "bottleneck_throat_radius_angstrom": throat_radius,
                "bottleneck_clearance_angstrom": throat_radius - mobile_radius,
                "bottleneck_ratio": throat_radius / mobile_radius,
                "constraining_host_species": constraining_species,
                "constraining_host_oxidation_state": constraining_record["oxidation_state"],
                "constraining_host_coordination": constraining_record["coordination"],
                "constraining_host_radius_angstrom": constraining_record["radius_angstrom"],
            }
        )
        bottlenecks.append(base)
    return bottlenecks


def _write_bottlenecks_v2(
    csv_path: Path,
    json_path: Path | None,
    bottlenecks: list[dict[str, Any]],
    radius_resolution: dict[str, Any],
) -> None:
    if json_path is not None:
        _write_json(
            json_path,
            {
                "schema_version": "md-periodic-bottlenecks-v2",
                "radius_model": RADIUS_MODEL,
                "radius_table_version": RADIUS_TABLE_VERSION,
                "path_model": "straight_site_center_v1",
                "radius_resolution": radius_resolution,
                "edges": bottlenecks,
            },
        )
    fieldnames = [
        "source",
        "target",
        "target_periodic_image_translation",
        "bottleneck_throat_radius_angstrom",
        "mobile_radius_angstrom",
        "bottleneck_clearance_angstrom",
        "bottleneck_ratio",
        "constraining_host_species",
        "constraining_host_oxidation_state",
        "constraining_host_coordination",
        "constraining_host_radius_angstrom",
        "radius_model",
        "radius_table_version",
        "radius_resolution_status",
        "path_model",
        "samples_per_edge",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for bottleneck in bottlenecks:
            row = dict(bottleneck)
            row["target_periodic_image_translation"] = " ".join(
                str(value) for value in row["target_periodic_image_translation"]
            )
            for name in ("constraining_host_oxidation_state", "constraining_host_coordination"):
                if isinstance(row[name], list):
                    row[name] = json.dumps(row[name], separators=(",", ":"))
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
