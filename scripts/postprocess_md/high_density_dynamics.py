from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

try:
    from numba import cuda
except Exception:
    cuda = None

from .conductivity import BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C
from .gpumd_io import parse_run_in, read_model_xyz
from .stream_dynamics import _parse_lattice, _parse_time_ps

def process_high_density_dynamics(
    *,
    run_dir: Path,
    trajectory_file: str,
    output_dir: Path,
    mapping_file: str = "model.xyz.atom_mapping.csv",
    reference_cell_path: Path | None = None,
    max_frames: int | None = None,
    frame_stride: int = 1,
    trajectory_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-atom GPUMD-compatible MSD and conductivity."""
    total_start = time.perf_counter()
    timings: dict[str, float] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = parse_run_in(run_dir / "run.in")
    model = read_model_xyz(run_dir / "model.xyz")
    mapping_path = _locate_mapping(run_dir, mapping_file)
    mapping = _read_mapping(mapping_path, model.species)
    stage_start = time.perf_counter()
    if trajectory_cache is None:
        frames, times = _read_unwrapped_trajectory(
            run_dir / trajectory_file,
            model.species,
            model.cell,
            max_frames=max_frames,
            frame_stride=frame_stride,
        )
        trajectory_source = "file"
    else:
        frames = np.asarray(trajectory_cache["unwrapped_positions"], dtype=float)
        times = np.asarray(trajectory_cache["times_ps_array"], dtype=float)
        trajectory_source = "shared_cache"
    if len(frames) == 0:
        raise ValueError("high-density trajectory contains no frames")
    timings["trajectory_load_s"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    sample_dt_ps = _run_sample_dt_ps(run_config, times)
    window_size = _run_msd_window(run_config, sample_dt_ps)
    msd_xyz, lag_times = compute_gpumd_per_atom_msd(frames, window_size, sample_dt_ps)
    temperature = float(run_config.get("temperature_K") or 1.0)
    model_volume = abs(float(np.linalg.det(model.cell)))
    conductivity = _fit_per_atom_conductivity(
        msd_xyz,
        lag_times,
        volume_angstrom3=model_volume,
        temperature_K=temperature,
    )
    timings["msd_and_conductivity_s"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    unit_msd = _average_by_mapping(msd_xyz, mapping, atom_axis=1)
    unit_conductivity = _fit_per_atom_conductivity(
        unit_msd,
        lag_times,
        volume_angstrom3=model_volume,
        temperature_K=temperature,
    )

    np.savez_compressed(
        output_dir / "unit_cell_atom_msd.npz",
        lag_times_ps=lag_times,
        msd_xyz_angstrom2=unit_msd,
        msd_total_angstrom2=np.sum(unit_msd, axis=2),
        unit_cell_atom_index=np.unique(mapping),
    )
    _write_msd_summary(output_dir / "per_atom_msd_conductivity.csv", model.species, mapping, conductivity)
    _write_msd_summary(output_dir / "unit_cell_atom_msd_conductivity.csv", _unit_species(model.species, mapping), np.unique(mapping), unit_conductivity)
    timings["aggregate_and_write_s"] = time.perf_counter() - stage_start
    timings["total_s"] = time.perf_counter() - total_start

    summary = {
        "schema_version": "md-high-density-dynamics-v1",
        "trajectory_path": str(run_dir / trajectory_file),
        "trajectory_source": trajectory_source,
        "mapping_path": str(mapping_path),
        "reference_cell_path": str(reference_cell_path) if reference_cell_path else str(run_dir / "model.xyz"),
        "frame_count": int(len(frames)),
        "atom_count": int(model.atom_count),
        "unit_cell_atom_count": int(len(np.unique(mapping))),
        "msd_window_frames": int(window_size),
        "sample_dt_ps": float(sample_dt_ps),
        "conductivity_charge_model": "single-carrier monovalent |z|=1; per-atom volume normalization",
        "timings_s": timings,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
    }
    _write_json(output_dir / "dynamics_summary.json", summary)
    return summary


def compute_gpumd_per_atom_msd(
    positions: np.ndarray,
    window_size: int,
    sample_dt_ps: float,
    *,
    atom_chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Match GPUMD's circular-memory MSD: origins start only after the window fills."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("positions must have shape (frames, atoms, 3)")
    n_frames, n_atoms, _ = positions.shape
    window_size = int(window_size)
    if window_size <= 0 or n_frames < window_size:
        raise ValueError(f"MSD needs at least window_size={window_size} frames; got {n_frames}")
    n_origins = n_frames - window_size + 1
    msd = np.empty((window_size, n_atoms, 3), dtype=float)
    x = positions[window_size - 1 :]
    lag_times = np.arange(window_size, dtype=float) * float(sample_dt_ps)
    for start in range(0, n_atoms, max(1, int(atom_chunk))):
        stop = min(n_atoms, start + max(1, int(atom_chunk)))
        p = positions[:, start:stop, :]
        x_chunk = x[:, start:stop, :]
        sum_x2 = np.sum(x_chunk * x_chunk, axis=0)
        p2_prefix = np.concatenate(
            [np.zeros((1, stop - start, 3), dtype=float), np.cumsum(p * p, axis=0)], axis=0
        )
        lags = np.arange(window_size)
        starts = window_size - 1 - lags
        ends = n_frames - lags
        sum_y2 = p2_prefix[ends] - p2_prefix[starts]
        # fftconvolve(x, reverse(p)) gives sum_u x[u] * p[u + window - 1 - lag].
        correlations = fftconvolve(x_chunk, p[::-1], axes=0, mode="full")
        correlations = correlations[n_frames - window_size : n_frames : 1]
        correlations = correlations[:window_size]
        values = (sum_x2[None, :, :] + sum_y2 - 2.0 * correlations) / float(n_origins)
        msd[:, start:stop, :] = values
    msd[abs(msd) < 1e-12] = 0.0
    return msd, lag_times


def compute_same_element_rdf(
    positions: np.ndarray,
    cell: np.ndarray,
    species: list[str],
    cutoff_angstrom: float | None = None,
    bins: int | None = None,
    workers: int | None = None,
    backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-center same-element RDF over every trajectory frame."""
    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    requested_cutoff = float(cutoff_angstrom or 10.0)
    n_bins = int(bins or 200)
    if requested_cutoff <= 0 or n_bins <= 0:
        raise ValueError("RDF cutoff and bin count must be positive")
    face_heights = abs(float(np.linalg.det(cell))) / np.linalg.norm(np.cross(cell, np.roll(cell, -1, axis=0)), axis=1)
    dr = requested_cutoff / n_bins
    cutoff_limit = min(requested_cutoff, 0.45 * float(np.min(face_heights)))
    n_bins = max(1, int(np.floor(cutoff_limit / dr + 1e-12)))
    cutoff = n_bins * dr
    edges = np.linspace(0.0, cutoff, n_bins + 1)
    r = 0.5 * (edges[:-1] + edges[1:])
    result = np.full((len(species), n_bins), np.nan, dtype=float)
    gram = cell @ cell.T
    orthogonal = np.allclose(gram, np.diag(np.diag(gram)), atol=1e-8)
    lengths = np.linalg.norm(cell, axis=1) if orthogonal else None
    groups = {element: np.asarray([i for i, value in enumerate(species) if value == element], dtype=int) for element in dict.fromkeys(species)}
    if backend == "numba-cuda":
        if not orthogonal:
            raise ValueError("CUDA per-atom RDF currently requires an orthogonal model.xyz cell")
        accum = _accumulate_same_element_rdf_cuda(
            positions,
            cell,
            species,
            groups,
            cutoff,
            n_bins,
            lengths,
        )
    else:
        worker_count = min(int(workers or os.cpu_count() or 1), 8, len(positions))
        accum = _accumulate_same_element_rdf_threaded(
            positions,
            cell,
            groups,
            cutoff,
            n_bins,
            orthogonal,
            lengths,
            worker_count,
        )
    shell = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    frame_count = float(len(positions))
    volume = abs(float(np.linalg.det(cell)))
    for element, indices in groups.items():
        if len(indices) <= 1:
            continue
        density = (len(indices) - 1) / volume
        result[indices] = accum[element] / (frame_count * density * shell[None, :])
    return r, result


def _accumulate_same_element_rdf_threaded(
    positions: np.ndarray,
    cell: np.ndarray,
    groups: dict[str, np.ndarray],
    cutoff: float,
    n_bins: int,
    orthogonal: bool,
    lengths: np.ndarray | None,
    worker_count: int,
) -> dict[str, np.ndarray]:
    if worker_count > 1 and len(positions) >= worker_count * 4:
        chunks = np.array_split(positions, worker_count, axis=0)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            partials = list(
                executor.map(
                    lambda chunk: _accumulate_same_element_rdf(
                        chunk, cell, groups, cutoff, n_bins, orthogonal, lengths
                    ),
                    chunks,
                )
            )
        accum = partials[0]
        for partial in partials[1:]:
            for element in accum:
                accum[element] += partial[element]
    else:
        accum = _accumulate_same_element_rdf(
            positions, cell, groups, cutoff, n_bins, orthogonal, lengths
        )
    return accum


def _accumulate_same_element_rdf_cuda(
    positions: np.ndarray,
    cell: np.ndarray,
    species: list[str],
    groups: dict[str, np.ndarray],
    cutoff: float,
    n_bins: int,
    lengths: np.ndarray,
    *,
    frame_chunk: int = 32,
) -> dict[str, np.ndarray]:
    if cuda is None or not cuda.is_available():
        raise RuntimeError("CUDA per-atom RDF requested but CUDA is unavailable")
    max_count = len(positions) * max(len(indices) - 1 for indices in groups.values())
    if max_count > np.iinfo(np.int32).max:
        raise ValueError("per-atom RDF counts exceed CUDA int32 accumulation capacity")

    species_lookup = {element: index for index, element in enumerate(groups)}
    species_ids = np.asarray([species_lookup[element] for element in species], dtype=np.int32)
    d_species = cuda.to_device(species_ids)
    d_lengths = cuda.to_device(np.asarray(lengths, dtype=np.float64))
    d_counts = cuda.to_device(np.zeros((len(species), n_bins), dtype=np.int32))
    inv_cell = np.linalg.inv(cell)
    threads = (16, 16, 1)
    blocks_xy = (
        (len(species) + threads[0] - 1) // threads[0],
        (len(species) + threads[1] - 1) // threads[1],
    )
    for start in range(0, len(positions), frame_chunk):
        stop = min(len(positions), start + frame_chunk)
        fractional = (positions[start:stop] @ inv_cell) % 1.0
        orthogonal_positions = np.ascontiguousarray(fractional * lengths[None, None, :], dtype=np.float64)
        d_positions = cuda.to_device(orthogonal_positions)
        blocks = (blocks_xy[0], blocks_xy[1], stop - start)
        _same_element_rdf_cuda_kernel[blocks, threads](
            d_positions,
            d_species,
            d_lengths,
            cutoff * cutoff,
            cutoff / n_bins,
            d_counts,
        )
    counts = d_counts.copy_to_host()
    return {element: counts[indices].astype(float) for element, indices in groups.items() if len(indices) > 1}


def _accumulate_same_element_rdf(
    positions: np.ndarray,
    cell: np.ndarray,
    groups: dict[str, np.ndarray],
    cutoff: float,
    n_bins: int,
    orthogonal: bool,
    lengths: np.ndarray | None,
) -> dict[str, np.ndarray]:
    inv_cell = np.linalg.inv(cell)
    accum = {
        element: np.zeros((len(indices), n_bins), dtype=float)
        for element, indices in groups.items()
        if len(indices) > 1
    }
    for frame in positions:
        wrapped_fractional = (frame @ inv_cell) % 1.0
        wrapped = wrapped_fractional @ cell
        for element, indices in groups.items():
            if len(indices) <= 1:
                continue
            local = wrapped[indices]
            if orthogonal:
                local = wrapped_fractional[indices] * lengths
                tree = cKDTree(local, boxsize=np.asarray(lengths, dtype=float))
                pairs = tree.query_pairs(cutoff, output_type="ndarray")
                if len(pairs):
                    delta = local[pairs[:, 1]] - local[pairs[:, 0]]
                    delta -= np.round(delta / lengths) * lengths
                    distances = np.linalg.norm(delta, axis=1)
                    valid = (distances > 0) & (distances < cutoff)
                    pairs = pairs[valid]
                    distances = distances[valid]
                else:
                    distances = np.empty(0, dtype=float)
            else:
                pairs = _triclinic_pairs(local, cell, cutoff)
                if len(pairs):
                    delta = local[pairs[:, 1]] - local[pairs[:, 0]]
                    delta = (delta @ inv_cell - np.round(delta @ inv_cell)) @ cell
                    distances = np.linalg.norm(delta, axis=1)
                else:
                    distances = np.empty(0, dtype=float)
            if len(pairs) == 0:
                continue
            bin_ids = np.floor(distances / (cutoff / n_bins)).astype(int)
            valid = bin_ids < n_bins
            bin_ids = bin_ids[valid]
            pairs = pairs[valid]
            np.add.at(accum[element], (pairs[:, 0], bin_ids), 1.0)
            np.add.at(accum[element], (pairs[:, 1], bin_ids), 1.0)
    return accum


def _triclinic_pairs(positions: np.ndarray, cell: np.ndarray, cutoff: float) -> np.ndarray:
    fractional = positions @ np.linalg.inv(cell)
    pairs: list[tuple[int, int]] = []
    for i in range(len(positions) - 1):
        delta = fractional[i + 1 :] - fractional[i]
        delta -= np.round(delta)
        distances = np.linalg.norm(delta @ cell, axis=1)
        for offset in np.flatnonzero((distances > 0) & (distances < cutoff)):
            pairs.append((i, i + 1 + int(offset)))
    return np.asarray(pairs, dtype=int).reshape((-1, 2))


def _fit_per_atom_conductivity(msd_xyz: np.ndarray, lag_times_ps: np.ndarray, *, volume_angstrom3: float, temperature_K: float) -> dict[str, np.ndarray]:
    fit_mask = (lag_times_ps >= 10.0) & (lag_times_ps <= 30.0)
    if np.count_nonzero(fit_mask) < 3:
        raise ValueError("MSD trajectory is too short for conductivity fitting")
    slopes = np.asarray([np.polyfit(lag_times_ps[fit_mask], msd_xyz[fit_mask, :, axis], 1)[0] for axis in range(3)], dtype=float).T
    total_slope = np.sum(slopes, axis=1)
    diffusion = np.column_stack([slopes * 1e-4 / 2.0, total_slope * 1e-4 / 6.0])
    factor = 1e27 * ELEMENTARY_CHARGE_C**2 / (volume_angstrom3 * BOLTZMANN_J_PER_K * temperature_K)
    sigma = diffusion * factor
    return {
        "slope_xyz_angstrom2_ps": slopes,
        "diffusion_xyz_cm2_s": diffusion[:, :3],
        "diffusion_total_cm2_s": diffusion[:, 3],
        "conductivity_xyz_mS_cm": sigma[:, :3],
        "conductivity_total_mS_cm": sigma[:, 3],
    }


def _read_mapping(path: Path, species: list[str]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"required atom mapping is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"supercell_atom_index", "unit_cell_atom_index", "species"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"invalid atom mapping columns in {path}")
    indices = np.asarray([int(row["supercell_atom_index"]) for row in rows], dtype=int)
    if len(rows) != len(species) or not np.array_equal(indices, np.arange(1, len(species) + 1)):
        raise ValueError(f"atom mapping does not match model.xyz order/count: {path}")
    mapped_species = [row["species"] for row in rows]
    if mapped_species != species:
        raise ValueError(f"atom mapping species do not match model.xyz: {path}")
    values = np.asarray([int(row["unit_cell_atom_index"]) for row in rows], dtype=int)
    if np.any(values < 1):
        raise ValueError(f"unit_cell_atom_index must be positive: {path}")
    for unit_index in np.unique(values):
        group_species = {species[index] for index in np.flatnonzero(values == unit_index)}
        if len(group_species) != 1:
            raise ValueError(f"unit-cell atom {unit_index} maps to multiple species in {path}")
    return values


def _locate_mapping(run_dir: Path, mapping_file: str) -> Path:
    """Find the required mapping beside the run model or an inherited model source."""
    candidates = [run_dir / mapping_file]
    # The GPUMD benchmark preparation stores the validated mapping at the task
    # root as atom_mapping.csv, while older postprocessing runs used the
    # model.xyz.atom_mapping.csv name beside nvt/model.xyz.
    if mapping_file == "model.xyz.atom_mapping.csv":
        candidates.append(run_dir / "atom_mapping.csv")
    model_path = run_dir / "model.xyz"
    if model_path.is_symlink():
        candidates.append(model_path.resolve().with_name(mapping_file))
    current = run_dir
    for _ in range(8):
        candidates.append(current / mapping_file)
        if mapping_file == "model.xyz.atom_mapping.csv":
            candidates.append(current / "atom_mapping.csv")
        current = current.parent
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"required atom mapping is missing: {run_dir / mapping_file}")


def _read_unwrapped_trajectory(path: Path, species: list[str], model_cell: np.ndarray, *, max_frames: int | None, frame_stride: int) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as data:
            raw_positions = np.asarray(data["positions"], dtype=float)
            cells = np.asarray(data["cells"], dtype=float)
            # GPUMD stores info_Time in femtoseconds; the normalized contract uses ps.
            raw_times = (np.asarray(data["info_Time"], dtype=float) * 1e-3
                         if "info_Time" in data.files else np.arange(len(raw_positions), dtype=float))
        if raw_positions.ndim != 3 or raw_positions.shape[1:] != (len(species), 3):
            raise ValueError(f"compressed trajectory shape does not match model in {path}: {raw_positions.shape}")
        positions: list[np.ndarray] = []
        times: list[float] = []
        previous = None
        images = None
        for frame_index, (wrapped_cartesian, cell, time_ps) in enumerate(zip(raw_positions, cells, raw_times)):
            fractional = wrapped_cartesian @ np.linalg.inv(cell)
            fractional -= np.floor(fractional)
            if previous is None:
                images = np.zeros_like(fractional)
            else:
                assert images is not None
                images -= np.round(fractional - previous)
            previous = fractional
            if frame_index % max(1, int(frame_stride)) == 0:
                positions.append((fractional + images) @ model_cell)
                times.append(float(time_ps))
                if max_frames is not None and len(positions) >= max_frames:
                    break
        return np.asarray(positions, dtype=float), np.asarray(times, dtype=float)
    positions: list[np.ndarray] = []
    times: list[float] = []
    previous = None
    images = None
    frame_index = 0
    with path.open(encoding="utf-8") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            count = int(line)
            comment = handle.readline().strip()
            rows = [handle.readline().split() for _ in range(count)]
            if count != len(species) or [row[0] for row in rows] != species:
                raise ValueError(f"trajectory frame {frame_index} does not match model.xyz")
            wrapped = np.asarray([[float(value) for value in row[1:4]] for row in rows], dtype=float)
            fractional = wrapped @ np.linalg.inv(_parse_lattice(comment))
            fractional -= np.floor(fractional)
            if previous is None:
                images = np.zeros_like(fractional)
            else:
                images -= np.round(fractional - previous)
            previous = fractional
            if frame_index % max(1, int(frame_stride)) == 0:
                positions.append((fractional + images) @ model_cell)
                times.append(_parse_time_ps(comment, frame_index))
            frame_index += 1
            if max_frames is not None and len(positions) >= max_frames:
                break
    return np.asarray(positions, dtype=float), np.asarray(times, dtype=float)


def _run_msd_window(config: dict[str, Any], sample_dt_ps: float) -> int:
    correlation_points = int(config.get("compute_msd_correlation_steps") or 2000)
    compute_interval = config.get("compute_msd_interval_steps")
    dump_interval = config.get("dump_exyz_interval_steps")
    timestep_ps = config.get("timestep_ps")
    if compute_interval is None or dump_interval is None or timestep_ps is None:
        return correlation_points
    if int(compute_interval) <= 0 or int(dump_interval) <= 0 or sample_dt_ps <= 0:
        return correlation_points
    return max(1, int(round(correlation_points * compute_interval * timestep_ps / sample_dt_ps)))


def _run_sample_dt_ps(config: dict[str, Any], times: np.ndarray) -> float:
    interval = int(config.get("compute_msd_interval_steps") or 1)
    timestep = float(config.get("timestep_ps") or 0.001)
    if len(times) > 1:
        return float(np.median(np.diff(times)))
    return interval * timestep


def _average_by_mapping(values: np.ndarray, mapping: np.ndarray, *, atom_axis: int) -> np.ndarray:
    unique = np.unique(mapping)
    averaged = [np.mean(np.take(values, np.flatnonzero(mapping == unit_index), axis=atom_axis), axis=atom_axis) for unit_index in unique]
    return np.stack(averaged, axis=atom_axis)


def _unit_species(species: list[str], mapping: np.ndarray) -> list[str]:
    return [species[np.flatnonzero(mapping == unit_index)[0]] for unit_index in np.unique(mapping)]


def _write_msd_summary(path: Path, species: list[str], mapping: np.ndarray, values: dict[str, np.ndarray]) -> None:
    fields = ["atom_index", "unit_cell_atom_index", "species", "D_x_cm2_s", "D_y_cm2_s", "D_z_cm2_s", "D_total_cm2_s", "sigma_x_mS_cm", "sigma_y_mS_cm", "sigma_z_mS_cm", "sigma_total_mS_cm"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(species)):
            writer.writerow([i + 1, int(mapping[i]), species[i], *values["diffusion_xyz_cm2_s"][i], values["diffusion_total_cm2_s"][i], *values["conductivity_xyz_mS_cm"][i], values["conductivity_total_mS_cm"][i]])


def _write_json(path: Path, value: Any) -> None:
    import json
    path.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf-8")
