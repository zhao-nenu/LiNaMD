"""Rebuild source-cell sites while preserving the stored density sample."""

from __future__ import annotations

from collections.abc import Mapping
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Lattice
from pymatgen.util.coord import pbc_shortest_vectors

from .density_reference import validate_density_arrays
from .unit_cell_graph import (
    ASSIGNMENT_RADIUS_ANGSTROM,
    DENSITY_SIGMA_ANGSTROM,
    MIN_RESIDENCE_PS,
    MIN_SITE_DISTANCE_ANGSTROM,
    SITE_MATCH_MAX_DISTANCE_ANGSTROM,
    aggregate_site_edges,
    assign_site_trajectories,
    detect_sites_from_counts,
    resolve_site_assignment_backend,
    site_feature_arrays,
)


UNWRAPPING_ASSUMPTION = (
    "Fixed-cell trajectories use validated native unwrapped coordinates when supplied. "
    "Otherwise successive samples are connected by the nearest image in the MD supercell; "
    "displacements beyond that minimum-image range between samples cannot be recovered."
)


def fold_source_trajectory(positions, cells, supercell_transform, *, native_unwrapped_positions=None) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=float)
    cells = np.asarray(cells, dtype=float)
    transform = np.asarray(supercell_transform)
    if positions.ndim != 3 or positions.shape[-1] != 3 or len(positions) == 0 or cells.shape != (len(positions), 3, 3):
        raise ValueError("source trajectory positions/cells have inconsistent dimensions")
    if transform.shape != (3, 3) or not np.issubdtype(transform.dtype, np.integer) or abs(float(np.linalg.det(transform))) < 0.5:
        raise ValueError("source trajectory requires a nonsingular integer supercell transform")
    if native_unwrapped_positions is not None and np.all(cells == cells[0]):
        native = np.asarray(native_unwrapped_positions, dtype=float)
        if native.shape != positions.shape or not np.all(np.isfinite(cells[0])) or abs(float(np.linalg.det(cells[0]))) < 1e-12:
            raise ValueError("native trajectory dimensions or fixed cell are invalid")
        inverse = np.linalg.inv(cells[0])
        # Check in chunks to avoid full-trajectory validation temporaries.
        for start in range(0, len(positions), 200):
            wrapped_chunk = positions[start:start + 200]
            native_chunk = native[start:start + 200]
            if not np.all(np.isfinite(wrapped_chunk)) or not np.all(np.isfinite(native_chunk)):
                raise ValueError("native trajectory contains nonfinite coordinates")
            images = (native_chunk - wrapped_chunk) @ inverse
            if not np.allclose(images, np.rint(images), rtol=0, atol=1e-6):
                raise ValueError("native unwrapped coordinates disagree with wrapped positions modulo the MD cell")
        projection = inverse @ transform
        folded = (positions @ projection) % 1.0
        continuous = native @ projection
        # Preserve the old arbitrary per-atom frame-zero image convention.
        continuous += ((positions[0] @ inverse) % 1.0) @ transform - continuous[0]
        return folded, continuous
    continuous = np.empty_like(positions)
    previous = None
    unwrapped_md = None
    for index, (frame, cell) in enumerate(zip(positions, cells)):
        if not np.all(np.isfinite(frame)) or not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) < 1e-12:
            raise ValueError("source trajectory contains nonfinite coordinates or an invalid cell")
        fractional = (frame @ np.linalg.inv(cell)) % 1.0
        if previous is None:
            unwrapped_md = fractional.copy()
        else:
            delta = fractional - previous
            gram = cell @ cell.T
            if np.allclose(gram, np.diag(np.diag(gram)), rtol=1e-10, atol=1e-8):
                delta -= np.rint(delta)
            else:
                lattice = Lattice(cell)
                images = np.asarray([lattice.get_distance_and_image(left, right)[1] for left, right in zip(previous, fractional)])
                delta += images
            unwrapped_md += delta
        continuous[index] = unwrapped_md @ transform
        previous = fractional
    return continuous % 1.0, continuous


def mapped_mean_fractional(frames, mapping, source_anchors, analysis_cell) -> np.ndarray:
    frames = np.asarray(frames, dtype=float)
    mapping = np.asarray(mapping, dtype=int)
    anchors = np.asarray(source_anchors, dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (len(mapping), 3) or anchors.ndim != 2 or anchors.shape[1] != 3:
        raise ValueError("mapped mean trajectory/source dimensions disagree")
    if not len(frames) or not np.all(np.isfinite(frames)) or not np.all(np.isfinite(anchors)) or not np.array_equal(np.unique(mapping), np.arange(1, len(anchors) + 1)):
        raise ValueError("mapped mean requires finite frames and every original source atom")
    lattice = Lattice(analysis_cell)
    inverse = np.linalg.inv(lattice.matrix)
    means = []
    for index, anchor in enumerate(anchors, start=1):
        samples = frames[:, mapping == index, :].reshape(-1, 3)
        vectors = pbc_shortest_vectors(lattice, anchor[None, :], samples)[0]
        mean = (anchor + vectors.mean(axis=0) @ inverse) % 1.0
        mean[mean == 1.0] = 0.0
        means.append(mean)
    return np.asarray(means)


def rebuild_reference_sites(
    density: Mapping[str, Any],
    fractional_frames: np.ndarray,
    times_ps: np.ndarray,
    species: list[str],
    *,
    assignment_cell: np.ndarray | None = None,
    trajectory_fractional_unwrapped: np.ndarray | None = None,
    backend: str = "cpu",
    density_sigma: float = DENSITY_SIGMA_ANGSTROM,
    min_site_distance: float = MIN_SITE_DISTANCE_ANGSTROM,
    match_max_distance: float = SITE_MATCH_MAX_DISTANCE_ANGSTROM,
    assignment_radius: float = ASSIGNMENT_RADIUS_ANGSTROM,
    min_residence_ps: float = MIN_RESIDENCE_PS,
) -> dict[str, Any]:
    """Use saved source-cell counts for sites and supplied frames for dynamics.

    Both trajectory arguments use the original-cell fractional basis. Continuous
    coordinates must be unwrapped in the MD supercell before changing basis.
    Returned arrays contain only site and primary-site fields.
    """
    verdict = validate_density_arrays(density)
    source_cell = np.asarray(density["density_reference_cell"], dtype=float)
    source_species = np.asarray(density["density_reference_species"]).tolist()
    source_fractional = np.asarray(density["density_reference_fractional_xyz"], dtype=float)
    working_cell = source_cell if assignment_cell is None else np.asarray(assignment_cell, dtype=float)
    if working_cell.shape != (3, 3) or not np.all(np.isfinite(working_cell)) or abs(float(np.linalg.det(working_cell))) < 1e-12:
        raise ValueError("site assignment cell must be a finite nonsingular 3x3 matrix")
    frames = np.asarray(fractional_frames, dtype=float)
    times = np.asarray(times_ps, dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (len(species), 3) or len(frames) < 2 or not np.all(np.isfinite(frames)):
        raise ValueError("site trajectory needs at least two finite all-atom fractional frames")
    if times.shape != (len(frames),) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("site trajectory times must be finite, strictly increasing, and match frames")
    if trajectory_fractional_unwrapped is not None:
        trajectory_fractional_unwrapped = np.asarray(trajectory_fractional_unwrapped, dtype=float)
        if trajectory_fractional_unwrapped.shape != frames.shape or not np.all(np.isfinite(trajectory_fractional_unwrapped)):
            raise ValueError("continuous site trajectory must have the same finite shape as fractional frames")
        delta = trajectory_fractional_unwrapped - frames
        if not np.allclose(delta, np.rint(delta), rtol=0, atol=1e-6):
            raise ValueError("continuous and wrapped site trajectories disagree modulo the source lattice")
    element_names = np.asarray(density["density_element_species"]).tolist()
    expected_counts = np.asarray(density["density_element_atom_count_supercell"], dtype=int)
    if set(species) != set(element_names) or not np.array_equal([species.count(element) for element in element_names], expected_counts):
        raise ValueError("site trajectory species counts disagree with the validated density replicas")
    if min_residence_ps < 0 or not np.isfinite(min_residence_ps):
        raise ValueError("site minimum residence time must be finite and nonnegative")
    density_frames = verdict["frame_count"]
    density_dt = float("nan")
    sampling_match = "unknown"
    if "density_sample_dt_ps" in density:
        density_dt = float(np.asarray(density["density_sample_dt_ps"]).item())
        if not np.isfinite(density_dt) or density_dt <= 0:
            raise ValueError("stored density sampling interval must be finite and positive")
    if "density_times_ps" in density:
        density_times = np.asarray(density["density_times_ps"], dtype=float)
        if density_times.shape != (density_frames,) or not np.all(np.isfinite(density_times)) or np.any(np.diff(density_times) <= 0):
            raise ValueError("stored density times disagree with its frame-count metadata")
        if len(density_times) > 1:
            density_dt = float(np.median(np.diff(density_times)))
        sampling_match = "same" if density_times.shape == times.shape and np.allclose(density_times, times, rtol=0, atol=1e-8) else "different"
    elif density_frames != len(times) or (np.isfinite(density_dt) and not np.isclose(density_dt, np.median(np.diff(times)))):
        sampling_match = "different"

    element_counts = np.asarray(density["density_element_counts"])
    counts = {element: element_counts[index] for index, element in enumerate(element_names)}
    sites = detect_sites_from_counts(
        counts, source_cell, source_species, source_fractional,
        density_sigma=density_sigma, min_site_distance=min_site_distance,
        match_max_distance=match_max_distance,
    )
    selected_backend = resolve_site_assignment_backend(backend, working_cell)
    assignments, _, sites = assign_site_trajectories(
        frames, times, species, sites, working_cell,
        assignment_radius=assignment_radius, min_residence_ps=min_residence_ps,
        backend=selected_backend, trajectory_fractional_unwrapped=trajectory_fractional_unwrapped,
        replica_count=int(density["density_replica_count"]),
    )
    duration = float(times[-1] - times[0])
    replicas = int(density["density_replica_count"])
    # Site occupancy counts equivalent lattice sites, not all atoms of an element.
    for site in sites:
        site["mean_site_occupancy"] = site["residence_time_ps"] / (replicas * duration)
        site["stable_mean_site_occupancy"] = site["stable_residence_time_ps"] / (replicas * duration)
        site["cartesian_xyz"] = (np.asarray(site["fractional_xyz"]) @ source_cell).tolist()
    jumps: list[dict[str, Any]] = []
    edges = aggregate_site_edges(
        assignments, times, species, sites, source_cell, min_residence_ps=min_residence_ps,
        trajectory_fractional_unwrapped=trajectory_fractional_unwrapped, image_cell=working_cell, jumps=jumps,
    )
    arrays = site_feature_arrays(sites, len(source_species))
    dynamic_intervals = np.diff(times)
    dynamic_dt = float(np.median(dynamic_intervals))
    sampling_note = (
        "Sites use the stored corrected density; residence and jumps use only the supplied trajectory. "
        "Events shorter than the trajectory sampling interval are unresolved."
    )
    arrays.update({
        "site_reference_contract": np.asarray("original-mapped-source-cell-sites-v1"),
        "site_reference_cell": source_cell.copy(),
        "site_assignment_cell": working_cell.copy(),
        "site_reference_structure_path": np.asarray(density["density_reference_structure_path"]),
        "site_reference_atom_species": np.asarray(source_species),
        "site_reference_atom_fractional_xyz": source_fractional.copy(),
        "site_replica_count": np.asarray(replicas),
        "site_density_frame_count": np.asarray(density_frames),
        "site_density_sample_dt_ps": np.asarray(density_dt),
        "site_dynamic_frame_count": np.asarray(len(times)),
        "site_dynamic_times_ps": times.copy(),
        "site_dynamic_sample_dt_ps": np.asarray(dynamic_dt),
        "site_dynamic_sample_dt_min_ps": np.asarray(float(dynamic_intervals.min())),
        "site_dynamic_sample_dt_max_ps": np.asarray(float(dynamic_intervals.max())),
        "site_density_dynamics_sampling_match": np.asarray(sampling_match),
        "site_kinetics_sampling_note": np.asarray(sampling_note),
        "site_min_residence_ps": np.asarray(min_residence_ps),
        "site_min_residence_below_sample_interval": np.asarray(min_residence_ps < float(dynamic_intervals.max())),
        "site_assignment_radius_angstrom": np.asarray(assignment_radius),
        "site_density_sigma_angstrom": np.asarray(density_sigma),
        "site_min_separation_angstrom": np.asarray(min_site_distance),
        "site_anchor_match_max_distance_angstrom": np.asarray(match_max_distance),
        "site_density_smoothing_contract": np.asarray("periodic Cartesian Gaussian; full reciprocal metric for oblique grids; separable Gaussian for orthogonal grids"),
        "site_assignment_backend": np.asarray(selected_backend),
        "site_continuous_fractional_trajectory_supplied": np.asarray(trajectory_fractional_unwrapped is not None),
    })
    return {
        "arrays": arrays, "sites": sites, "edges": edges, "assignments": assignments, "jumps": jumps,
        "reference_cell": source_cell, "analysis_cell": working_cell,
        "metadata": {
            "assignment_backend": selected_backend,
            "assignment_contract": "species-scoped periodic nearest-site in the recorded assignment cell",
            "site_export_cell": "original CIF",
            "density_frame_count": density_frames, "dynamic_frame_count": len(times),
            "density_sample_dt_ps": density_dt, "dynamic_sample_dt_ps": dynamic_dt,
            "density_dynamics_sampling_match": sampling_match,
            "kinetics_sampling_note": sampling_note,
        },
    }


def write_reference_bottlenecks(
    output_dir: Path,
    result: dict[str, Any],
    model: Any,
    reference: Mapping[str, Any],
    radius_resolution: dict[str, Any] | None,
    mobile_species: list[str],
    *,
    host_radius: float = 1.4,
    mobile_radius: float = 0.76,
    samples_per_edge: int = 21,
    backend: str = "cpu",
) -> dict[str, Any]:
    from .high_density_migration import (
        _compute_periodic_bottlenecks, _compute_periodic_bottlenecks_v2,
        _write_bottlenecks, _write_bottlenecks_v2,
    )

    output_dir = Path(output_dir)
    if radius_resolution is None and (output_dir / "migration_bottlenecks_v2.csv").exists():
        raise ValueError("legacy radius mode cannot retain an existing v2 bottleneck table; supply its radius resolution or use a new output directory")
    working_cell = np.asarray(result["analysis_cell"], dtype=float)
    transform = np.asarray(reference["supercell_transform"], dtype=int)
    if not np.allclose(transform @ working_cell, model.cell, rtol=1e-8, atol=1e-6):
        raise ValueError("bottleneck assignment metric is inconsistent with the validated MD supercell")
    if samples_per_edge < 2:
        raise ValueError("bottleneck paths need at least two samples")
    sites = [dict(site, fractional_center=site["fractional_xyz"]) for site in result["sites"]]
    selected = [edge for edge in result["edges"] if edge["site_species"] in mobile_species]
    edges = [dict(edge, source=edge["source_site_id"], target=edge["target_site_id"]) for edge in selected]
    host_indices = [index for index, symbol in enumerate(model.species) if symbol not in mobile_species]
    if edges and not host_indices:
        raise ValueError("bottleneck calculation requires host atoms")
    host_fractional = (model.positions[host_indices] @ np.linalg.inv(model.cell) @ transform) % 1.0
    host_positions = host_fractional @ working_cell
    host_species = [model.species[index] for index in host_indices]
    # The bottleneck CUDA kernel still uses component-wise image rounding.
    # Site assignment now supports triclinic CUDA, but this separate kernel does not.
    gram = working_cell @ working_cell.T
    orthogonal = np.allclose(gram, np.diag(np.diag(gram)), rtol=0, atol=1e-8)
    selected_backend = resolve_site_assignment_backend(backend, working_cell) if orthogonal else "cpu"
    legacy = _compute_periodic_bottlenecks(
        sites, edges, host_positions, model.cell, working_cell, host_species,
        host_radius=host_radius, mobile_radius=mobile_radius,
        samples_per_edge=samples_per_edge, backend=selected_backend,
    )
    resolved = []
    if radius_resolution is not None:
        resolved = _compute_periodic_bottlenecks_v2(
            sites, edges, host_positions, working_cell, host_species,
            radius_resolution, mobile_species, samples_per_edge=samples_per_edge,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_bottlenecks(output_dir / "migration_bottlenecks.csv", None, legacy)
    if radius_resolution is not None:
        _write_bottlenecks_v2(output_dir / "migration_bottlenecks_v2.csv", None, resolved, radius_resolution)
    return {
        "reference_cell": working_cell.tolist(), "edge_count": len(edges),
        "site_ids": [site["site_id"] for site in result["sites"]],
        "assignment_backend": selected_backend,
        "v2_status": "computed" if radius_resolution is not None else "not_requested_legacy_radius_mode",
        "path_contract": "unified mobile-species site edges in the MD assignment metric",
        "legacy": legacy, "resolved": resolved,
    }


def validate_site_outputs(output_dir: Path, *, include_bottlenecks: bool = True) -> dict[str, Any]:
    output_dir = Path(output_dir)
    with np.load(output_dir / "unit_cell_graph_features.npz", allow_pickle=False) as data:
        required = {
            "site_reference_contract", "site_reference_cell", "site_id", "site_species",
            "site_fractional_xyz", "site_cartesian_xyz", "site_unit_cell_atom_index", "primary_site_id",
            "density_reference_cell", "density_reference_species", "density_reference_fractional_xyz",
            "reference_cell_initial", "unit_cell_fractional_xyz_initial", "unit_cell_species", "unit_cell_is_mobile_species",
        }
        if not required.issubset(data.files):
            raise ValueError("unified output is missing original-source site fields")
        cell = np.asarray(data["density_reference_cell"])
        source_species = data["density_reference_species"].tolist()
        if data["site_reference_contract"].item() != "original-mapped-source-cell-sites-v1" or not np.allclose(data["site_reference_cell"], cell) or not np.allclose(data["reference_cell_initial"], cell):
            raise ValueError("site exports do not use the original source cell")
        if data["unit_cell_species"].tolist() != source_species or not np.allclose(data["unit_cell_fractional_xyz_initial"], data["density_reference_fractional_xyz"], rtol=0, atol=1e-10):
            raise ValueError("initial unit-cell atoms do not match the original density reference")
        site_ids = data["site_id"].tolist()
        site_species = data["site_species"].tolist()
        fractional = np.asarray(data["site_fractional_xyz"])
        cartesian = np.asarray(data["site_cartesian_xyz"])
        if len(set(site_ids)) != len(site_ids) or fractional.shape != (len(site_ids), 3) or cartesian.shape != fractional.shape or not np.all(np.isfinite(fractional)) or not np.allclose(cartesian, fractional @ cell, rtol=0, atol=1e-9):
            raise ValueError("site IDs or source-cell Cartesian coordinates are inconsistent")
        indices = np.asarray(data["site_unit_cell_atom_index"], dtype=int)
        primary = data["primary_site_id"].tolist()
        if indices.shape != (len(site_ids),) or len(primary) != len(source_species):
            raise ValueError("primary sites do not match the source atom count")
        for atom_index, (element, site_id) in enumerate(zip(source_species, primary), start=1):
            matches = np.flatnonzero(indices == atom_index)
            if len(matches) != 1 or site_ids[matches[0]] != site_id or site_species[matches[0]] != element:
                raise ValueError("primary site ID/species do not match their source atom")
        mobile_species = set(np.asarray(source_species)[np.asarray(data["unit_cell_is_mobile_species"], dtype=bool)])
    graph = json.loads((output_dir / "migration_site_graph.json").read_text())
    if [site["site_id"] for site in graph["sites"]] != site_ids or not np.allclose(graph["reference_cell"], cell):
        raise ValueError("site JSON and NPZ reference geometry/IDs disagree")
    for index, site in enumerate(graph["sites"]):
        if site["site_species"] != site_species[index] or not np.allclose(site["fractional_xyz"], fractional[index]) or not np.allclose(site["cartesian_xyz"], cartesian[index]):
            raise ValueError("site JSON and NPZ coordinates/species disagree")
    with (output_dir / "migration_site.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["site_id"] for row in rows] != site_ids:
        raise ValueError("site CSV and NPZ site IDs disagree")
    for index, row in enumerate(rows):
        xyz = np.asarray([float(row[f"cartesian_{axis}"]) for axis in "xyz"])
        if row["site_species"] != site_species[index] or not np.allclose(xyz, cartesian[index]):
            raise ValueError("site CSV and NPZ coordinates/species disagree")
    expected_edges = []
    mobile_edges = set()
    lookup = dict(zip(site_ids, site_species))
    for edge in graph["edges"]:
        source, target = edge["source_site_id"], edge["target_site_id"]
        if source not in lookup or target not in lookup or lookup[source] != lookup[target] or lookup[source] != edge["site_species"]:
            raise ValueError("edge endpoints do not match the unified site species/IDs")
        key = (source, target, tuple(int(value) for value in edge["target_periodic_image_translation"]))
        expected_edges.append((*key, int(edge["jump_count"])))
        if edge["site_species"] in mobile_species:
            mobile_edges.add(key)
    with (output_dir / "migration_edges.csv").open(newline="") as handle:
        edges = list(csv.DictReader(handle))
    actual_edges = [(row["source_site_id"], row["target_site_id"], tuple(map(int, row["target_periodic_image_translation"].split())), int(row["jump_count"])) for row in edges]
    if sorted(actual_edges) != sorted(expected_edges):
        raise ValueError("edge CSV and JSON disagree")
    for name in ("migration_bottlenecks.csv", "migration_bottlenecks_v2.csv"):
        path = output_dir / name
        if include_bottlenecks and path.exists():
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            keys = [(row["source"], row["target"], tuple(map(int, row["target_periodic_image_translation"].split()))) for row in rows]
            if len(keys) != len(mobile_edges) or set(keys) != mobile_edges:
                raise ValueError(f"{name} endpoints/images disagree with unified mobile site edges")
    return {"status": "passed", "site_count": len(site_ids), "edge_count": len(expected_edges)}
