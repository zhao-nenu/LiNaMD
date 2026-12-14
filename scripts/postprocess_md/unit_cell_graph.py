from __future__ import annotations

"""Implementation of the unit-cell graph/site output contract.

The functions in this module are deliberately array based.  The high-density
driver is responsible for reading a trajectory and mapping; this module owns
the scientific definitions and the portable output representation.
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pymatgen.core import Lattice
from pymatgen.util.coord import pbc_shortest_vectors
from scipy.fft import irfftn, rfftn
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment

from .conductivity import BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C

try:
    from numba import cuda
except Exception:
    cuda = None

from .periodic_site_index import assign_sites_cuda


GRID_SPACING_ANGSTROM = 0.1
DENSITY_SIGMA_ANGSTROM = 0.22
MIN_SITE_DISTANCE_ANGSTROM = 0.75
ASSIGNMENT_RADIUS_ANGSTROM = 1.8
SITE_MATCH_MAX_DISTANCE_ANGSTROM = 1.0
MIN_RESIDENCE_PS = 0.1


def _pbc_delta(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return delta - np.round(delta)


def _pbc_distance(left: np.ndarray, right: np.ndarray, cell: np.ndarray) -> float:
    return float(Lattice(cell).get_distance_and_image(left, right)[0])


def resolve_site_assignment_backend(backend: str, cell: np.ndarray) -> str:
    if backend not in {"cpu", "numba-cuda", "auto"}:
        raise ValueError(f"unsupported assignment backend: {backend}")
    if backend == "cpu":
        return "cpu"
    available = cuda is not None and cuda.is_available()
    if backend == "numba-cuda" and not available:
        raise RuntimeError("CUDA all-element site assignment requested but CUDA is unavailable")
    return "numba-cuda" if available else "cpu"


def reference_and_analysis_coordinates(
    model_positions: np.ndarray,
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    mapping: np.ndarray,
    unit_cell_atom_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return initial/analysis unit-cell coordinates and integer transform.

    Averaging is performed after nearest-image expansion around the initial
    reference coordinate, so atoms crossing a periodic boundary are not
    averaged through the cell centre.
    """
    model_cell = np.asarray(model_cell, dtype=float)
    reference_cell = np.asarray(reference_cell, dtype=float)
    mapping = np.asarray(mapping, dtype=int)
    transform_real = model_cell @ np.linalg.inv(reference_cell)
    transform = np.rint(transform_real).astype(int)
    if abs(float(np.linalg.det(transform))) < 0.5:
        raise ValueError("supercell transform is singular")
    if np.max(np.abs(transform_real - transform)) > 0.5:
        raise ValueError("model cell is not an integer supercell of reference cell")
    analysis_cell = np.linalg.solve(transform, model_cell)
    cart_to_ref = np.asarray(model_positions, dtype=float) @ np.linalg.inv(reference_cell)
    initial_frac = cart_to_ref % 1.0
    n_unit = int(unit_cell_atom_count or np.max(mapping))
    initial = np.full((n_unit, 3), np.nan, dtype=float)
    for index in range(1, n_unit + 1):
        rows = np.flatnonzero(mapping == index)
        if len(rows) == 0:
            raise ValueError(f"mapping is missing unit_cell_atom_index {index}")
        anchor = initial_frac[rows[0]]
        expanded = anchor + _pbc_delta(initial_frac[rows], anchor)
        initial[index - 1] = np.mean(expanded, axis=0) % 1.0
    # Initial coordinates are the reference axis.  Analysis coordinates use
    # the deformed analysis cell but retain that same atom ordering.
    analysis = initial.copy()
    return reference_cell, analysis_cell, initial, analysis


def _density_grid_shape(cell: np.ndarray, spacing: float = GRID_SPACING_ANGSTROM) -> np.ndarray:
    lengths = np.linalg.norm(np.asarray(cell, dtype=float), axis=1)
    return np.maximum(1, np.ceil(lengths / spacing).astype(int))


def _accumulate_density(
    fractional_frames: np.ndarray,
    species: list[str],
    cell: np.ndarray,
    elements: Iterable[str],
    grid_shape: np.ndarray,
) -> dict[str, np.ndarray]:
    result = {element: np.zeros(tuple(grid_shape), dtype=np.int64) for element in elements}
    species_array = np.asarray(species)
    for frame in np.asarray(fractional_frames, dtype=float):
        for element, counts in result.items():
            indices = np.flatnonzero(species_array == element)
            if len(indices) == 0:
                continue
            voxels = np.floor(frame[indices] % 1.0 * grid_shape).astype(int) % grid_shape
            np.add.at(counts, (voxels[:, 0], voxels[:, 1], voxels[:, 2]), 1)
    return result


def _detect_element_peaks(counts: np.ndarray, cell: np.ndarray, *, sigma: float, min_distance: float) -> list[dict[str, Any]]:
    shape = np.asarray(counts.shape, dtype=float)
    smooth = _smooth_density(counts, cell, sigma)
    if not np.any(smooth > 0):
        return []
    local = smooth == maximum_filter(smooth, size=3, mode="wrap")
    candidates = np.argwhere(local & (smooth >= max(float(np.quantile(smooth[smooth > 0], 0.95)), 0.03 * float(np.max(smooth)))))
    if len(candidates) == 0:
        candidates = np.argwhere(smooth > 0)
    order = sorted(candidates.tolist(), key=lambda index: (-float(smooth[tuple(index)]), tuple(index)))
    total = float(np.sum(counts))
    selected: list[dict[str, Any]] = []
    lattice = Lattice(cell)
    for index in order:
        fractional = (np.asarray(index, dtype=float) + 0.5) / shape
        if selected and np.any(lattice.get_all_distances([fractional], [item["fractional_xyz"] for item in selected]) < min_distance):
            continue
        voxel_count = int(counts[tuple(index)])
        selected.append({
            "fractional_xyz": fractional.tolist(),
            "cartesian_xyz": (fractional @ cell).tolist(),
            "grid_index": [int(value) for value in index],
            "density_count": voxel_count,
            "peak_voxel_fraction": voxel_count / total if total else float("nan"),
            "smoothed_density": float(smooth[tuple(index)]),
        })
    return selected


def _smooth_density(counts: np.ndarray, cell: np.ndarray, sigma: float) -> np.ndarray:
    cell = np.asarray(cell, dtype=float)
    gram = cell @ cell.T
    if np.allclose(gram, np.diag(np.diag(gram)), rtol=0, atol=1e-8):
        spacing = np.linalg.norm(cell, axis=1) / np.asarray(counts.shape)
        return gaussian_filter(counts.astype(float), sigma=np.maximum(sigma / np.maximum(spacing, 1e-12), 0.5), mode="wrap")
    # A Cartesian isotropic Gaussian is not separable along oblique cell axes.
    frequencies = np.meshgrid(np.fft.fftfreq(counts.shape[0]) * counts.shape[0], np.fft.fftfreq(counts.shape[1]) * counts.shape[1], np.fft.rfftfreq(counts.shape[2]) * counts.shape[2], indexing="ij", sparse=True)
    reciprocal_metric = np.linalg.inv(gram)
    frequency2 = sum(frequencies[i] * frequencies[j] * reciprocal_metric[i, j] for i in range(3) for j in range(3))
    smooth = irfftn(rfftn(counts.astype(float)) * np.exp(-2 * np.pi ** 2 * sigma ** 2 * frequency2), s=counts.shape)
    return np.maximum(smooth, 0.0)


def _match_sites_for_element(
    element: str,
    atom_indices: list[int],
    reference_fractional: np.ndarray,
    peaks: list[dict[str, Any]],
    cell: np.ndarray,
    max_distance: float,
) -> list[dict[str, Any]]:
    if atom_indices and peaks:
        cost = Lattice(cell).get_all_distances(np.asarray(reference_fractional)[atom_indices], [peak["fractional_xyz"] for peak in peaks])
        penalty = (min(cost.shape) + 1) * max(1.0, max_distance)
        rows, cols = linear_sum_assignment(np.where(cost <= max_distance, cost, penalty))
    else:
        cost = np.empty((len(atom_indices), len(peaks)))
        rows, cols = np.empty(0, dtype=int), np.empty(0, dtype=int)
    matched_atoms = {int(row): int(col) for row, col in zip(rows, cols) if cost[row, col] <= max_distance}
    matched_peaks = set(matched_atoms.values())
    matched_records: list[dict[str, Any]] = []
    anchor_records: list[dict[str, Any]] = []
    for row, atom_index in sorted(enumerate(atom_indices), key=lambda item: item[1]):
        if row in matched_atoms:
            peak = peaks[matched_atoms[row]]
            record = dict(peak)
            record.update({"unit_cell_atom_index": atom_index + 1, "origin": "matched_density_peak", "density_peak_detected": True, "match_status": "matched_density_peak", "match_distance_angstrom": float(cost[row, matched_atoms[row]])})
            matched_records.append(record)
        else:
            frac = reference_fractional[atom_index] % 1.0
            grid_index = np.floor(frac * np.asarray(peaks[0]["grid_shape"], dtype=int)).astype(int).tolist() if peaks and "grid_shape" in peaks[0] else None
            record = {"fractional_xyz": frac.tolist(), "cartesian_xyz": (frac @ cell).tolist(), "unit_cell_atom_index": atom_index + 1, "origin": "reference_anchor", "density_peak_detected": False, "match_status": "reference_anchor", "match_distance_angstrom": float("nan"), "density_count": float("nan"), "peak_voxel_fraction": float("nan"), "anchor_voxel_count": float("nan"), "anchor_voxel_fraction": float("nan")}
            if grid_index is not None:
                record["grid_index"] = grid_index
            anchor_records.append(record)
    records: list[dict[str, Any]] = matched_records + anchor_records
    extra_records = []
    for peak_index, peak in enumerate(peaks):
        if peak_index in matched_peaks:
            continue
        record = dict(peak)
        record.update({"unit_cell_atom_index": None, "origin": "extra_density_peak", "density_peak_detected": True, "match_status": "extra_density_peak", "match_distance_angstrom": float("nan")})
        extra_records.append(record)
    extra_records.sort(key=lambda record: (-float(record.get("density_count", 0.0)), tuple(record["fractional_xyz"])))
    records.extend(extra_records)
    return records


def detect_all_element_sites(
    fractional_frames: np.ndarray,
    species: list[str],
    reference_cell: np.ndarray,
    unit_cell_species: list[str],
    unit_cell_fractional_xyz: np.ndarray,
    *,
    grid_spacing: float = GRID_SPACING_ANGSTROM,
    density_sigma: float = DENSITY_SIGMA_ANGSTROM,
    min_site_distance: float = MIN_SITE_DISTANCE_ANGSTROM,
    match_max_distance: float = SITE_MATCH_MAX_DISTANCE_ANGSTROM,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grid_shape = _density_grid_shape(reference_cell, grid_spacing)
    elements = sorted(set(species))
    densities = _accumulate_density(fractional_frames, species, reference_cell, elements, grid_shape)
    sites = detect_sites_from_counts(densities, reference_cell, unit_cell_species, unit_cell_fractional_xyz,
        density_sigma=density_sigma, min_site_distance=min_site_distance, match_max_distance=match_max_distance)
    return sites, {"counts": densities, "grid_shape": grid_shape, "grid_spacing": grid_spacing}


def detect_sites_from_counts(
    counts: dict[str, np.ndarray],
    reference_cell: np.ndarray,
    unit_cell_species: list[str],
    unit_cell_fractional_xyz: np.ndarray,
    *,
    density_sigma: float = DENSITY_SIGMA_ANGSTROM,
    min_site_distance: float = MIN_SITE_DISTANCE_ANGSTROM,
    match_max_distance: float = SITE_MATCH_MAX_DISTANCE_ANGSTROM,
) -> list[dict[str, Any]]:
    densities = {element: np.asarray(values) for element, values in counts.items()}
    elements = sorted(densities)
    if not elements or set(elements) != set(unit_cell_species):
        raise ValueError("site density elements do not match the original reference species")
    grid_shape = np.asarray(densities[elements[0]].shape, dtype=int)
    if len(grid_shape) != 3 or np.any(grid_shape <= 0) or any(value.shape != tuple(grid_shape) or not np.all(np.isfinite(value)) or np.any(value < 0) for value in densities.values()):
        raise ValueError("site density grids must be finite, nonnegative, and have one shared 3D shape")
    sites: list[dict[str, Any]] = []
    for element in elements:
        peaks = _detect_element_peaks(densities[element], reference_cell, sigma=density_sigma, min_distance=min_site_distance)
        for peak in peaks:
            peak["grid_shape"] = grid_shape.tolist()
        atom_indices = [index for index, value in enumerate(unit_cell_species) if value == element]
        records = _match_sites_for_element(element, atom_indices, np.asarray(unit_cell_fractional_xyz), peaks, reference_cell, match_max_distance)
        total = float(np.sum(densities[element]))
        for local_index, record in enumerate(records):
            record["site_species"] = element
            record["site_id"] = f"{element}_site_{local_index}"
            record.setdefault("density_count", float("nan"))
            record.setdefault("peak_voxel_fraction", float("nan"))
            record.setdefault("anchor_voxel_count", float("nan"))
            record.setdefault("anchor_voxel_fraction", float("nan"))
            if record["origin"] == "reference_anchor":
                voxel = np.floor(np.asarray(record["fractional_xyz"]) * grid_shape).astype(int) % grid_shape
                count = int(densities[element][tuple(voxel)])
                record["anchor_voxel_count"] = count
                record["anchor_voxel_fraction"] = count / total if total else float("nan")
            sites.append(record)
    return sites


def _assigned_site_images(assignments: np.ndarray, fractional_unwrapped: np.ndarray | None, sites: list[dict[str, Any]], cell: np.ndarray) -> np.ndarray | None:
    if fractional_unwrapped is None:
        return None
    fractional = np.asarray(fractional_unwrapped, dtype=float)
    if fractional.shape != (*assignments.shape, 3) or not np.all(np.isfinite(fractional)):
        raise ValueError("unwrapped site trajectory dimensions or coordinates are invalid")
    lattice = Lattice(cell)
    inverse = np.linalg.inv(cell)
    images = np.zeros((*assignments.shape, 3), dtype=np.int64)
    flat = assignments.ravel()
    valid = np.flatnonzero(flat >= 0)
    ordered = valid[np.argsort(flat[valid], kind="stable")]
    boundaries = np.r_[0, np.flatnonzero(np.diff(flat[ordered])) + 1, len(ordered)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if start == stop:
            continue
        site = np.asarray(sites[int(flat[ordered[start]])]["fractional_xyz"], dtype=float)
        for chunk_start in range(start, stop, 131072):
            indices = ordered[chunk_start:min(stop, chunk_start + 131072)]
            points = fractional.reshape(-1, 3)[indices]
            vectors = pbc_shortest_vectors(lattice, points, site[None, :])[:, 0, :]
            images.reshape(-1, 3)[indices] = np.rint(points + vectors @ inverse - site).astype(np.int64)
    return images


def _site_segments(sequence: np.ndarray, times: np.ndarray, images: np.ndarray | None, min_residence_ps: float):
    changed = sequence[1:] != sequence[:-1]
    if images is not None:
        changed |= np.any(images[1:] != images[:-1], axis=1)
    starts = np.r_[0, np.flatnonzero(changed) + 1]
    stops = np.r_[starts[1:], len(sequence)]
    durations = times[np.minimum(stops, len(times) - 1)] - times[starts]
    site_indices = sequence[starts]
    transitions = np.flatnonzero((site_indices[:-1] >= 0) & (site_indices[1:] >= 0)
        & (durations[:-1] >= min_residence_ps) & (durations[1:] >= min_residence_ps))
    return starts, stops, durations, transitions


def assign_site_trajectories(
    fractional_frames: np.ndarray,
    times_ps: np.ndarray,
    species: list[str],
    sites: list[dict[str, Any]],
    analysis_cell: np.ndarray,
    *,
    assignment_radius: float = ASSIGNMENT_RADIUS_ANGSTROM,
    min_residence_ps: float = MIN_RESIDENCE_PS,
    backend: str = "cpu",
    trajectory_fractional_unwrapped: np.ndarray | None = None,
    replica_count: int | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, float]], list[dict[str, Any]]]:
    frames = np.asarray(fractional_frames, dtype=float)
    times = np.asarray(times_ps, dtype=float)
    if frames.shape != (len(times), len(species), 3) or not len(times) or not np.all(np.isfinite(frames)) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("site trajectory needs finite coordinates and increasing matching times")
    site_ids = [site["site_id"] for site in sites]
    assignments = np.full((len(frames), len(species)), -1, dtype=np.int32)
    id_to_index = {site_id: index for index, site_id in enumerate(site_ids)}
    species_array = np.asarray(species)
    selected_backend = resolve_site_assignment_backend(backend, analysis_cell)
    use_cuda = selected_backend == "numba-cuda"
    if use_cuda:
        assignments = assign_sites_cuda(frames, species, sites, analysis_cell, assignment_radius)
    else:
        lattice = Lattice(analysis_cell)
        for element in sorted(set(species)):
            atom_indices = np.flatnonzero(species_array == element)
            candidate_indices = np.asarray([id_to_index[site["site_id"]] for site in sites if site["site_species"] == element], dtype=int)
            if not len(atom_indices) or not len(candidate_indices):
                continue
            site_fractional = np.asarray([sites[index]["fractional_xyz"] for index in candidate_indices], dtype=float)
            bytes_per_frame = max(1, len(atom_indices) * len(candidate_indices) * 3 * 8 * 2)
            frame_chunk = max(1, min(len(frames), (64 * 1024 * 1024) // bytes_per_frame))
            for frame_start in range(0, len(frames), frame_chunk):
                frame_stop = min(len(frames), frame_start + frame_chunk)
                selected = frames[frame_start:frame_stop, atom_indices, :].reshape(-1, 3)
                _, distances2 = pbc_shortest_vectors(lattice, selected, site_fractional, return_d2=True)
                distances2 = distances2.reshape(frame_stop - frame_start, len(atom_indices), len(candidate_indices))
                nearest = np.argmin(distances2, axis=2)
                nearest_distance2 = np.take_along_axis(distances2, nearest[:, :, None], axis=2)[:, :, 0]
                values = candidate_indices[nearest]
                values = np.where(nearest_distance2 <= assignment_radius * assignment_radius, values, -1)
                assignments[frame_start:frame_stop][:, atom_indices] = values
    residence: dict[str, dict[str, float]] = {site_id: {"raw": 0.0, "stable": 0.0, "exit_count": 0.0} for site_id in site_ids}
    images = _assigned_site_images(assignments, trajectory_fractional_unwrapped, sites, analysis_cell)
    duration = max(0.0, float(times[-1] - times[0])) if len(times) > 1 else 0.0
    for atom_index, element in enumerate(species):
        sequence = assignments[:, atom_index]
        starts, stops, durations, transitions = _site_segments(sequence, times, images[:, atom_index] if images is not None else None, min_residence_ps)
        for start, stop, segment in zip(starts, stops, durations):
            if sequence[start] < 0:
                continue
            site_id = site_ids[sequence[start]]
            residence[site_id]["raw"] += segment
            if segment >= min_residence_ps:
                residence[site_id]["stable"] += segment
        for segment in transitions:
            residence[site_ids[sequence[starts[segment]]]]["exit_count"] += 1.0
    atom_counts = {element: species.count(element) for element in set(species)}
    replica_count = int(replica_count) if replica_count is not None else max(atom_counts.values(), default=1)
    if replica_count <= 0:
        raise ValueError("site replica count must be positive")
    for site in sites:
        values = residence[site["site_id"]]
        element_count = atom_counts.get(site["site_species"], 0)
        site["residence_time_ps"] = values["raw"]
        site["mean_site_occupancy"] = values["raw"] / (replica_count * duration) if duration and replica_count else float("nan")
        site["species_time_fraction"] = values["raw"] / (element_count * duration) if duration and element_count else float("nan")
        site["stable_residence_time_ps"] = values["stable"]
        site["stable_mean_site_occupancy"] = values["stable"] / (replica_count * duration) if duration and replica_count else float("nan")
        site["stable_species_time_fraction"] = values["stable"] / (element_count * duration) if duration and element_count else float("nan")
        site["exit_count"] = int(values["exit_count"])
        site["exit_rate_ps_inv"] = values["exit_count"] / values["stable"] if values["stable"] > 0 else float("nan")
        site["mean_stable_residence_ps"] = values["stable"] / values["exit_count"] if values["exit_count"] > 0 else float("nan")
    return assignments, residence, sites


def aggregate_site_edges(assignments: np.ndarray, times_ps: np.ndarray, species: list[str], sites: list[dict[str, Any]], analysis_cell: np.ndarray, min_residence_ps: float = MIN_RESIDENCE_PS, *, trajectory_fractional_unwrapped: np.ndarray | None = None, image_cell: np.ndarray | None = None, jumps: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    assignments = np.asarray(assignments)
    times = np.asarray(times_ps, dtype=float)
    if assignments.shape != (len(times), len(species)) or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("site edge assignments need matching increasing finite times")
    metric = np.asarray(image_cell if image_cell is not None else analysis_cell, dtype=float)
    images = _assigned_site_images(assignments, trajectory_fractional_unwrapped, sites, metric)
    lattice = Lattice(metric)
    nearest_images: dict[tuple[int, int], tuple[int, int, int]] = {}
    grouped: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for atom_index, element in enumerate(species):
        sequence = assignments[:, atom_index]
        if len(sequence) < 2:
            continue
        atom_images = images[:, atom_index] if images is not None else None
        starts, _, _, transitions = _site_segments(sequence, times, atom_images, min_residence_ps)
        records = []
        for segment in transitions:
            source_start, target_start = starts[segment], starts[segment + 1]
            source, target = int(sequence[source_start]), int(sequence[target_start])
            if atom_images is not None:
                translation = tuple(int(value) for value in atom_images[target_start] - atom_images[source_start])
            else:
                pair = (source, target)
                if pair not in nearest_images:
                    nearest_images[pair] = tuple(int(value) for value in lattice.get_distance_and_image(sites[source]["fractional_xyz"], sites[target]["fractional_xyz"])[1])
                translation = nearest_images[pair]
            records.append((source, target, translation, float(times[target_start])))
        for index, (source, target, translation, event_time) in enumerate(records):
            backjump = False
            if index + 1 < len(records):
                reverse_source, reverse_target, reverse_translation, reverse_time = records[index + 1]
                backjump = reverse_source == target and reverse_target == source and reverse_translation == tuple(-value for value in translation) and 0 < reverse_time - event_time <= 5.0
            values = grouped[(element, source, target, translation)]
            values[0] += 1
            values[1] += int(backjump)
            if jumps is not None:
                jumps.append({"atom_index": atom_index, "site_species": element,
                              "time_ps": event_time, "source_site_id": sites[source]["site_id"],
                              "target_site_id": sites[target]["site_id"],
                              "target_periodic_image_translation": list(translation),
                              "is_backjump": backjump})
    edges = []
    total_time = max(0.0, float(times[-1] - times[0])) if len(times) > 1 else 0.0
    for (element, source_index, target_index, translation), (count, backjumps) in sorted(grouped.items()):
        source_site, target_site = sites[source_index], sites[target_index]
        delta = np.asarray(target_site["fractional_xyz"]) + translation - np.asarray(source_site["fractional_xyz"])
        source = source_site["site_id"]
        target = target_site["site_id"]
        stable = float(source_site.get("stable_residence_time_ps", 0.0))
        n_element = species.count(element)
        edges.append({"source_site_id": source, "target_site_id": target, "site_species": element, "target_periodic_image_translation": list(translation), "translation_source": "trajectory_unwrapped_site_images" if images is not None else "geometric_nearest_site_centers", "jump_count": count, "system_event_rate_ps_inv": count / total_time if total_time else float("nan"), "species_per_ion_event_rate_ps_inv": count / (n_element * total_time) if n_element and total_time else float("nan"), "source_exposure_rate_ps_inv": count / stable if stable else float("nan"), "source_stable_residence_time_ps": stable, "distance_angstrom": float(np.linalg.norm(delta @ analysis_cell)), "backjump_fraction": backjumps / count})
    return edges


def site_feature_arrays(sites: list[dict[str, Any]], n_unit: int) -> dict[str, np.ndarray]:
    arrays = {"site_id": np.asarray([site["site_id"] for site in sites]), "site_species": np.asarray([site["site_species"] for site in sites]), "site_unit_cell_atom_index": np.asarray([site["unit_cell_atom_index"] if site["unit_cell_atom_index"] is not None else 0 for site in sites], dtype=int), "site_fractional_xyz": np.asarray([site["fractional_xyz"] for site in sites], dtype=float).reshape(-1, 3), "site_cartesian_xyz": np.asarray([site["cartesian_xyz"] for site in sites], dtype=float).reshape(-1, 3), "site_origin": np.asarray([site.get("origin", "") for site in sites], dtype="U32"), "site_match_status": np.asarray([site.get("match_status", "") for site in sites], dtype="U32"), "site_density_peak_detected": np.asarray([bool(site.get("density_peak_detected", False)) for site in sites], dtype=bool)}
    for field in ("density_count", "peak_voxel_fraction", "anchor_voxel_count", "anchor_voxel_fraction", "residence_time_ps", "mean_site_occupancy", "species_time_fraction", "stable_residence_time_ps", "stable_mean_site_occupancy", "stable_species_time_fraction", "exit_count", "exit_rate_ps_inv", "mean_stable_residence_ps", "match_distance_angstrom"):
        arrays["site_" + field] = np.asarray([site.get(field, np.nan) for site in sites], dtype=float)
    primary = {site["unit_cell_atom_index"]: site for site in sites if site["unit_cell_atom_index"] is not None and site["origin"] != "extra_density_peak"}
    arrays["primary_site_id"] = np.asarray([primary.get(index, {}).get("site_id", "") for index in range(1, n_unit + 1)])
    arrays["primary_site_match_distance_angstrom"] = np.asarray([primary.get(index, {}).get("match_distance_angstrom", np.nan) for index in range(1, n_unit + 1)])
    return arrays


def build_unit_cell_graph_features(
    *,
    model_positions: np.ndarray,
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    trajectory_positions: np.ndarray,
    trajectory_cells: np.ndarray,
    times_ps: np.ndarray,
    species: list[str],
    mapping: np.ndarray,
    temperature_K: float,
    mobile_species: Iterable[str],
    formal_charges: dict[int, float] | None = None,
    msd_xyz: np.ndarray | None = None,
    lag_times_ps: np.ndarray | None = None,
    trajectory_fractional: np.ndarray | None = None,
    trajectory_fractional_unwrapped: np.ndarray | None = None,
    assignment_backend: str = "cpu",
    precomputed_sites: list[dict[str, Any]] | None = None,
    precomputed_assignments: np.ndarray | None = None,
    precomputed_density: dict[str, Any] | None = None,
) -> dict[str, Any]:
    graph_timings: dict[str, float] = {}
    graph_t0 = time.perf_counter()
    mapping = np.asarray(mapping, dtype=int)
    n_unit = int(np.max(mapping))
    ref_cell, analysis_cell, initial_frac, analysis_frac = reference_and_analysis_coordinates(model_positions, model_cell, reference_cell, mapping, n_unit)
    unit_species = [species[np.flatnonzero(mapping == index)[0]] for index in range(1, n_unit + 1)]
    traj_frac = (np.asarray(trajectory_fractional, dtype=float) if trajectory_fractional is not None else np.asarray([((frame @ np.linalg.inv(cell)) @ (np.asarray(model_cell) @ np.linalg.inv(ref_cell))) % 1.0 for frame, cell in zip(trajectory_positions, trajectory_cells)], dtype=float))
    # Analysis coordinates are averaged from all periodic replicas using the
    # initial coordinate as the nearest-image reference.
    analysis_frac = np.empty_like(initial_frac)
    for index in range(1, n_unit + 1):
        rows = np.flatnonzero(mapping == index)
        samples = traj_frac[:, rows, :].reshape(-1, 3)
        expanded = initial_frac[index - 1] + _pbc_delta(samples, initial_frac[index - 1])
        analysis_frac[index - 1] = np.mean(expanded, axis=0) % 1.0
    if precomputed_sites is None:
        t_sites = time.perf_counter()
        sites, density = detect_all_element_sites(traj_frac, species, analysis_cell, unit_species, analysis_frac)
        graph_timings["site_detection_s"] = time.perf_counter() - t_sites
    else:
        sites = [dict(site) for site in precomputed_sites]
        density = precomputed_density or {"counts": {element: np.zeros((1, 1, 1), dtype=int) for element in sorted(set(species))}, "grid_shape": np.asarray([1, 1, 1]), "grid_spacing": None}
    selected_backend = resolve_site_assignment_backend(assignment_backend, analysis_cell)
    if precomputed_assignments is None:
        t_assignment = time.perf_counter()
        assignments, _, sites = assign_site_trajectories(traj_frac, times_ps, species, sites, analysis_cell, backend=selected_backend, trajectory_fractional_unwrapped=trajectory_fractional_unwrapped)
        graph_timings["assignment_s"] = time.perf_counter() - t_assignment
    else:
        assignments = np.asarray(precomputed_assignments, dtype=np.int32)
    equivalence = "not_run"
    if selected_backend == "numba-cuda":
        cpu_assignments, _, _ = assign_site_trajectories(
            traj_frac[: min(len(traj_frac), 8)],
            np.asarray(times_ps)[: min(len(traj_frac), 8)],
            species,
            [dict(site) for site in sites],
            analysis_cell,
            backend="cpu",
        )
        equivalence = bool(np.array_equal(assignments[: len(cpu_assignments)], cpu_assignments))
        if not equivalence:
            raise ValueError("GPU site assignments disagree with the CPU periodic-distance reference")
    t_edges = time.perf_counter()
    edges = aggregate_site_edges(assignments, times_ps, species, sites, analysis_cell, trajectory_fractional_unwrapped=trajectory_fractional_unwrapped)
    graph_timings["edge_aggregation_s"] = time.perf_counter() - t_edges
    if msd_xyz is None:
        msd_xyz = np.zeros((len(times_ps), len(species), 3), dtype=float)
    msd_xyz = np.asarray(msd_xyz, dtype=float)
    unit_msd = np.stack([np.mean(msd_xyz[:, mapping == index, :], axis=1) for index in range(1, n_unit + 1)], axis=1)
    if lag_times_ps is None:
        lag_times_ps = np.arange(len(unit_msd), dtype=float)
    lag_times_ps = np.asarray(lag_times_ps, dtype=float)
    mobile_set = set(mobile_species)
    element_names = sorted(set(species))
    element_indices = {element: np.flatnonzero(np.asarray(unit_species) == element) for element in element_names}
    unit_replica_count = np.asarray([int(np.sum(mapping == index)) for index in range(1, n_unit + 1)], dtype=int)
    element_msd = {
        element: np.average(
            unit_msd[:, element_indices[element], :],
            axis=1,
            weights=unit_replica_count[element_indices[element]],
        )
        if len(element_indices[element])
        else np.full((len(lag_times_ps), 3), np.nan)
        for element in element_names
    }
    arrays: dict[str, Any] = {"reference_cell_initial": ref_cell, "analysis_reference_cell": analysis_cell, "supercell_transform": np.rint(np.asarray(model_cell) @ np.linalg.inv(ref_cell)).astype(int), "unit_cell_atom_index": np.arange(1, n_unit + 1, dtype=int), "unit_cell_species": np.asarray(unit_species), "unit_cell_fractional_xyz_initial": initial_frac, "unit_cell_cartesian_xyz_initial": initial_frac @ ref_cell, "unit_cell_fractional_xyz_analysis": analysis_frac, "unit_cell_cartesian_xyz_analysis": analysis_frac @ analysis_cell, "unit_cell_replica_count": unit_replica_count, "unit_cell_is_mobile_species": np.asarray([value in mobile_set for value in unit_species]), "lag_times_ps": lag_times_ps, "unit_cell_msd_xyz_angstrom2": unit_msd, "unit_cell_msd_total_angstrom2": np.sum(unit_msd, axis=2), "element_species": np.asarray(element_names), "element_atom_count_supercell": np.asarray([species.count(element) for element in element_names], dtype=int), "element_atom_count_unit_cell": np.asarray([unit_species.count(element) for element in element_names], dtype=int)}
    multiplicity = abs(int(round(np.linalg.det(np.rint(np.asarray(model_cell) @ np.linalg.inv(ref_cell)).astype(int)))))
    for site in sites:
        duration = max(0.0, float(times_ps[-1] - times_ps[0])) if len(times_ps) > 1 else 0.0
        site["mean_site_occupancy"] = site["residence_time_ps"] / (multiplicity * duration) if multiplicity and duration else float("nan")
        site["stable_mean_site_occupancy"] = site["stable_residence_time_ps"] / (multiplicity * duration) if multiplicity and duration else float("nan")
    arrays["density_grid_cell"] = ref_cell
    arrays["density_grid_shape"] = np.asarray(density["grid_shape"], dtype=int)
    arrays["density_voxel_volume_angstrom3"] = abs(float(np.linalg.det(ref_cell))) / float(np.prod(density["grid_shape"]))
    arrays["density_element_species"] = np.asarray(element_names)
    arrays["density_element_counts"] = np.asarray([density["counts"][element] for element in element_names])
    arrays["density_element_probability"] = np.asarray([density["counts"][element] / np.sum(density["counts"][element]) if np.sum(density["counts"][element]) else density["counts"][element].astype(float) for element in element_names])
    arrays["density_element_number_per_angstrom3"] = np.asarray([density["counts"][element] / (len(times_ps) * multiplicity * arrays["density_voxel_volume_angstrom3"]) if len(times_ps) and multiplicity else density["counts"][element].astype(float) for element in element_names])
    arrays["density_element_atom_count_supercell"] = np.asarray([species.count(element) for element in element_names], dtype=int)
    arrays["density_element_frame_count"] = np.full(len(element_names), len(times_ps), dtype=int)
    arrays["element_msd_xyz_angstrom2"] = np.asarray([element_msd[element] for element in element_names])
    arrays["element_msd_total_angstrom2"] = np.sum(arrays["element_msd_xyz_angstrom2"], axis=2)
    unit_fit = _fit_transport(
        unit_msd,
        lag_times_ps,
        arrays["unit_cell_replica_count"],
        temperature_K,
        ref_cell,
        unit_species,
        formal_charges or {},
        reference_multiplicity=multiplicity,
    )
    arrays.update(unit_fit)
    arrays["element_sdc_xyz_angstrom2_ps"] = np.asarray([_sdc(element_msd[element], lag_times_ps) for element in element_names])
    element_fit = [
        _fit_transport_element(
            element_msd[element],
            lag_times_ps,
            temperature_K,
            ref_cell,
            element_indices[element],
            unit_fit,
        )
        for element in element_names
    ]
    arrays["element_tracer_diffusion_fit_xyz_cm2_s"] = np.asarray([item["diff_xyz"] for item in element_fit])
    arrays["element_tracer_diffusion_fit_total_cm2_s"] = np.asarray([item["diff_total"] for item in element_fit])
    arrays["element_conductivity_xyz_mS_cm"] = np.asarray([item["sigma_xyz"] for item in element_fit])
    arrays["element_conductivity_total_mS_cm"] = np.asarray([item["sigma_total"] for item in element_fit])
    arrays["element_formal_charge_resolution_status"] = np.asarray([item["charge_status"] for item in element_fit])
    arrays["element_transport_fit_status"] = np.asarray([item["fit_status"] for item in element_fit])
    arrays.update(site_feature_arrays(sites, n_unit))
    graph_timings["feature_assembly_s"] = max(0.0, time.perf_counter() - graph_t0 - sum(graph_timings.values()))
    graph_timings["total_s"] = time.perf_counter() - graph_t0
    return {"arrays": arrays, "sites": sites, "edges": edges, "assignments": assignments, "reference_cell": ref_cell, "analysis_cell": analysis_cell, "metadata": {"assignment_backend": selected_backend, "assignment_backend_requested": assignment_backend, "cpu_cuda_equivalent_first_frames": equivalence, "assignment_contract": "species-scoped exact periodic nearest-site; CUDA uses reduced-lattice periodic images and Cartesian bins; CPU uses shortest lattice vectors", "density_smoothing_contract": "periodic Cartesian Gaussian via full reciprocal metric for oblique cells; separable grid Gaussian with minimum 0.5 voxel sigma for orthogonal cells", "transition_contract": "adjacent assigned segments with stable source and target; unwrapped periodic site images when supplied", "backjump_contract": "next resolved stable transition of the same ion reverses sites and image translation within 5 ps", "timings_s": graph_timings}}


def _sdc(msd: np.ndarray, lag_times_ps: np.ndarray) -> np.ndarray:
    result = np.full_like(msd, np.nan, dtype=float)
    if len(msd) > 1:
        intervals = np.diff(np.asarray(lag_times_ps, dtype=float))
        if len(intervals) != len(msd) - 1 or np.any(intervals <= 0):
            raise ValueError("MSD lag times must be strictly increasing and match the MSD rows")
        scale = intervals.reshape((-1,) + (1,) * (msd.ndim - 1))
        result[1:] = np.diff(msd, axis=0) / scale
    return result


def _fit_transport(unit_msd: np.ndarray, lag_times: np.ndarray, replica_count: np.ndarray, temperature: float, cell: np.ndarray, unit_species: list[str], charges: dict[int, float], *, reference_multiplicity: int) -> dict[str, Any]:
    n_lag, n_unit, _ = unit_msd.shape
    fit_mask = (lag_times >= 10.0) & (lag_times <= 30.0)
    diff_xyz = np.full((n_unit, 3), np.nan); diff_total = np.full(n_unit, np.nan)
    raw_xyz = np.full((n_unit, 3), np.nan); raw_total = np.full(n_unit, np.nan)
    r2_xyz = np.full((n_unit, 3), np.nan); r2_total = np.full(n_unit, np.nan)
    sigma_xyz = np.full((n_unit, 3), np.nan); sigma_total = np.full(n_unit, np.nan)
    status = np.full(n_unit, "insufficient_window", dtype="U32"); charge_status = np.full(n_unit, "unresolved", dtype="U32")
    volume = abs(float(np.linalg.det(cell)))
    factor = 1e27 * ELEMENTARY_CHARGE_C ** 2 / (volume * BOLTZMANN_J_PER_K * max(float(temperature), 1e-12))
    for index in range(n_unit):
        if np.count_nonzero(fit_mask) < 3: continue
        for axis in range(3):
            slope, r2 = _linear_fit(lag_times[fit_mask], unit_msd[fit_mask, index, axis]); raw_xyz[index, axis] = slope / 2 / 1e4; diff_xyz[index, axis] = max(0.0, slope) / 2 / 1e4; r2_xyz[index, axis] = r2
        slope, r2 = _linear_fit(lag_times[fit_mask], np.sum(unit_msd[fit_mask, index], axis=1)); raw_total[index] = slope / 6 / 1e4; diff_total[index] = max(0.0, slope) / 6 / 1e4; r2_total[index] = r2
        charge = charges.get(index + 1)
        if charge is None or not np.isfinite(charge):
            status[index] = "low_linearity" if np.nanmin(np.r_[r2_xyz[index], r2_total[index]]) < 0.9 else ("clipped_negative_fit" if raw_total[index] < 0 else "usable")
            continue
        charge_status[index] = "resolved"
        reference_count = float(replica_count[index]) / float(reference_multiplicity)
        sigma_xyz[index] = diff_xyz[index] * charge ** 2 * factor * reference_count
        sigma_total[index] = diff_total[index] * charge ** 2 * factor * reference_count
        status[index] = "low_linearity" if min(np.nanmin(r2_xyz[index]), r2_total[index]) < 0.9 else ("clipped_negative_fit" if raw_total[index] < 0 else "usable")
    return {"unit_cell_fit_window_ps": np.asarray([10.0, 30.0]), "unit_cell_sdc_xyz_angstrom2_ps": _sdc(unit_msd, lag_times), "unit_cell_tracer_diffusion_fit_xyz_cm2_s": diff_xyz, "unit_cell_tracer_diffusion_fit_total_cm2_s": diff_total, "unit_cell_tracer_diffusion_fit_raw_xyz_cm2_s": raw_xyz, "unit_cell_tracer_diffusion_fit_raw_total_cm2_s": raw_total, "unit_cell_conductivity_xyz_mS_cm": sigma_xyz, "unit_cell_conductivity_total_mS_cm": sigma_total, "unit_cell_formal_charge_e": np.asarray([charges.get(i + 1, np.nan) for i in range(n_unit)]), "unit_cell_charge_resolution_status": charge_status, "unit_cell_transport_fit_status": status, "unit_cell_fit_r2_xyz": r2_xyz, "unit_cell_fit_r2_total": r2_total}


def _fit_transport_element(msd: np.ndarray, lag_times: np.ndarray, temperature: float, cell: np.ndarray, indices: np.ndarray, unit_fit: dict[str, Any]) -> dict[str, Any]:
    synthetic = msd[:, None, :]
    fit = _fit_transport(
        synthetic,
        lag_times,
        np.ones(1),
        temperature,
        cell,
        ["element"],
        {1: 1.0},
        reference_multiplicity=1,
    )
    charges_resolved = bool(np.all(unit_fit["unit_cell_charge_resolution_status"][indices] == "resolved"))
    sigma_xyz = (
        np.sum(unit_fit["unit_cell_conductivity_xyz_mS_cm"][indices], axis=0)
        if charges_resolved
        else np.full(3, np.nan)
    )
    sigma_total = (
        float(np.sum(unit_fit["unit_cell_conductivity_total_mS_cm"][indices]))
        if charges_resolved
        else float("nan")
    )
    return {"diff_xyz": fit["unit_cell_tracer_diffusion_fit_xyz_cm2_s"][0], "diff_total": fit["unit_cell_tracer_diffusion_fit_total_cm2_s"][0], "sigma_xyz": sigma_xyz, "sigma_total": sigma_total, "charge_status": "resolved" if charges_resolved else "unresolved", "fit_status": fit["unit_cell_transport_fit_status"][0]}


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)); ss_res = float(np.sum((y - fitted) ** 2))
    return float(slope), (1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot)


def write_unit_cell_graph_outputs(output_dir: Path, result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = result["arrays"]
    np.savez_compressed(output_dir / "unit_cell_graph_features.npz", **arrays)
    site_fields = ["site_id", "site_species", "unit_cell_atom_index", "fractional_x", "fractional_y", "fractional_z", "cartesian_x", "cartesian_y", "cartesian_z", "origin", "density_peak_detected", "density_count", "peak_voxel_fraction", "anchor_voxel_count", "anchor_voxel_fraction", "residence_time_ps", "mean_site_occupancy", "species_time_fraction", "stable_residence_time_ps", "stable_mean_site_occupancy", "stable_species_time_fraction", "exit_count", "exit_rate_ps_inv", "mean_stable_residence_ps", "match_status", "match_distance_angstrom"]
    with (output_dir / "migration_site.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=site_fields); writer.writeheader()
        for site in result["sites"]:
            row = {field: site.get(field, "") for field in site_fields}
            for coordinate in ("fractional", "cartesian"):
                row.update({f"{coordinate}_{axis}": float(value) for axis, value in zip("xyz", site[f"{coordinate}_xyz"])})
            writer.writerow(row)
    edge_fields = ["source_site_id", "target_site_id", "site_species", "target_periodic_image_translation", "translation_source", "jump_count", "system_event_rate_ps_inv", "species_per_ion_event_rate_ps_inv", "source_exposure_rate_ps_inv", "source_stable_residence_time_ps", "distance_angstrom", "backjump_fraction"]
    if "jumps" in result:
        jump_fields = ["atom_index", "site_species", "time_ps", "source_site_id", "target_site_id", "target_periodic_image_translation", "is_backjump"]
        with (output_dir / "migration_jumps.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=jump_fields)
            writer.writeheader()
            for jump in result["jumps"]:
                row = dict(jump)
                row["target_periodic_image_translation"] = " ".join(str(value) for value in row["target_periodic_image_translation"])
                writer.writerow(row)
    with (output_dir / "migration_edges.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=edge_fields); writer.writeheader()
        for edge in result["edges"]:
            row = dict(edge); row["target_periodic_image_translation"] = " ".join(str(value) for value in row["target_periodic_image_translation"]); writer.writerow(row)
    geometry = {"reference_cell": np.asarray(result["reference_cell"]).tolist(), "analysis_cell": np.asarray(result["analysis_cell"]).tolist(), "metadata": result.get("metadata", {})}
    graph = {"schema_version": "unit-cell-migration-site-graph-v1", **geometry, "sites": result["sites"], "edges": result["edges"]}
    (output_dir / "migration_site_graph.json").write_text(json.dumps(graph, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else value), encoding="utf-8")
    summary = {"schema_version": "unit-cell-graph-features-v1", **geometry, "site_count": len(result["sites"]), "edge_count": len(result["edges"]), "assignment_backend": result.get("metadata", {}).get("assignment_backend", "cpu"), "cpu_cuda_equivalent_first_frames": result.get("metadata", {}).get("cpu_cuda_equivalent_first_frames", "not_run"), "assignment_contract": result.get("metadata", {}).get("assignment_contract"), "outputs": ["unit_cell_graph_features.npz", "migration_site.csv", "migration_edges.csv", "migration_site_graph.json", "migration_summary.json"]}
    if "jumps" in result:
        summary["outputs"].append("migration_jumps.csv")
        summary["jump_count"] = len(result["jumps"])
    (output_dir / "migration_summary.json").write_text(json.dumps(summary, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else value), encoding="utf-8")


# Public spelling used by downstream post-processing callers.
compute_unit_cell_graph_features = build_unit_cell_graph_features
