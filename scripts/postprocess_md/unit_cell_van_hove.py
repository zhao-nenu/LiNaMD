from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any, Iterator

import numpy as np
from scipy.spatial import cKDTree

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from postprocess_md.gpumd_io import _parse_properties, read_model_xyz
    from postprocess_md.high_density_dynamics import _locate_mapping, _read_mapping
    from postprocess_md.stream_dynamics import _parse_lattice, _parse_time_ps
else:
    from .gpumd_io import _parse_properties, read_model_xyz
    from .high_density_dynamics import _locate_mapping, _read_mapping
    from .stream_dynamics import _parse_lattice, _parse_time_ps


R_MAX_ANGSTROM = 10.0
N_BINS = 200
MAX_LAG_PS = 50.0
LATE_LAG_START_PS = 45.0
_ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr "
    "Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_ATOMIC_NUMBERS = {symbol: number for number, symbol in enumerate(_ELEMENTS) if number}


def _unit_cell_geometry(mapping_path: Path, unit_species: list[str], structure_path: Path | None = None) -> dict[str, np.ndarray]:
    from pymatgen.core import Structure

    structure_path = _mapped_source_structure(mapping_path, structure_path)
    structure = Structure.from_file(structure_path)
    if not structure.is_ordered:
        raise ValueError(f"source unit-cell structure is disordered: {structure_path}")
    structure_elements = [site.specie.symbol for site in structure]
    if structure_elements != unit_species:
        raise ValueError(
            f"source unit-cell elements/order does not match atom mapping: {structure_path}"
        )
    return {
        "schema_version": np.asarray("unit-cell-atom-van-hove-v3"),
        "unit_cell_source_structure_path": np.asarray(str(structure_path)),
        "unit_cell_lattice_angstrom": np.asarray(structure.lattice.matrix, dtype=float),
        "unit_cell_atom_coordinates_angstrom": np.asarray(structure.cart_coords, dtype=float),
        "unit_cell_atom_fractional_coordinates": np.asarray(structure.frac_coords, dtype=float),
    }


def _mapped_source_structure(mapping_path: Path, requested: Path | None = None) -> Path:
    """Use the exact normalized input used for expansion, never reparse raw symmetry."""
    from pymatgen.core import Structure

    directory = mapping_path.resolve().parent
    contracts = list(directory.glob("*.structure_contract.json"))
    if not contracts:
        if list(directory.glob("*.normalized.cif")):
            raise ValueError(f"normalized source is missing its structure contract: {directory}")
        return Path(requested).resolve() if requested is not None else _legacy_unit_cell_structure(mapping_path)
    if len(contracts) != 1:
        raise ValueError(f"ambiguous structure contracts: {directory}")
    contract = json.loads(contracts[0].read_text())
    if contract.get("schema") != "dpa4c-ordered-structure-contract-v1":
        raise ValueError(f"unsupported structure contract: {contracts[0]}")
    paths = {}
    for label in ("source", "normalized"):
        record = contract[label]
        path = directory / Path(record["path"]).name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"structure contract {label} hash mismatch or missing file: {path}")
        paths[label] = path.resolve()
    marker = directory / "model.xyz.source.sha256"
    if not marker.is_file() or marker.read_text().strip() != contract["normalized"]["sha256"]:
        raise ValueError(f"model normalized-source hash mismatch: {marker}")
    if requested is not None and Path(requested).resolve() not in paths.values():
        raise ValueError(f"requested reference is not the original mapped structure in the contract: {requested}")
    structure = Structure.from_file(paths["normalized"], primitive=False)
    if len(structure) != contract["atom_count"] or structure.composition.get_el_amt_dict() != contract["normalized_composition"]:
        raise ValueError("normalized source atom count/composition disagrees with structure contract")
    return paths["normalized"]


def _locate_unit_cell_structure(mapping_path: Path) -> Path:
    return _mapped_source_structure(mapping_path)


def _legacy_unit_cell_structure(mapping_path: Path) -> Path:
    suffixes = {".cif", ".vasp", ".poscar"}
    candidates: list[Path] = []
    current = mapping_path.parent
    for _ in range(8):
        preferred = [
            path
            for path in current.iterdir()
            if path.is_file()
            and path.suffix.lower() in suffixes
            and path.stem == current.name
        ]
        if len(preferred) == 1:
            return preferred[0]
        candidates.extend(
            path
            for path in current.iterdir()
            if path.is_file()
            and path.suffix.lower() in suffixes
            and "_SC_" not in path.name
            and ".candidate_" not in path.name
        )
        current = current.parent
    unique = list(dict.fromkeys(candidates))
    if len(unique) == 1:
        return unique[0]
    raise FileNotFoundError(f"cannot uniquely locate source unit-cell structure for {mapping_path}")


def process_unit_cell_van_hove(
    *,
    run_dir: Path,
    trajectory_file: str,
    output_dir: Path,
    origin_count: int,
    mapping_file: str = "model.xyz.atom_mapping.csv",
    unit_cell_structure: Path | None = None,
    write_plots: bool = True,
) -> dict[str, Any]:
    """Extract fixed-size unit-cell atom van Hove node features."""
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = run_dir / trajectory_file
    summary_path = output_dir / "unit_cell_atom_van_hove_summary.json"
    summary: dict[str, Any] = {
        "schema_version": "unit-cell-atom-van-hove-v3",
        "status": "failed",
        "run_dir": str(run_dir),
        "trajectory_path": str(trajectory_path),
        "origin_count_requested": int(origin_count),
        "maximum_lag_ps": MAX_LAG_PS,
        "late_average_window_ps": [LATE_LAG_START_PS, MAX_LAG_PS],
        "distinct_early_lag_window_ps": [0.0, 0.0],
    }
    timings: dict[str, float] = {}
    try:
        if int(origin_count) <= 0:
            raise ValueError("origin_count must be a positive integer")
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"trajectory is missing: {trajectory_path}")

        model = read_model_xyz(run_dir / "model.xyz")
        requested_mapping = Path(mapping_file)
        mapping_path = (
            requested_mapping
            if requested_mapping.is_absolute()
            else _locate_mapping(run_dir, mapping_file)
        )
        mapping = _read_mapping(mapping_path, model.species)
        unique_mapping = np.unique(mapping)
        unit_species = [
            model.species[np.flatnonzero(mapping == unit_index)[0]]
            for unit_index in unique_mapping
        ]
        unit_cell_data = _unit_cell_geometry(mapping_path, unit_species, unit_cell_structure)
        summary.update(
            {
                "input_size_bytes": trajectory_path.stat().st_size,
                "mapping_path": str(mapping_path),
                "model_cell_angstrom": np.asarray(model.cell).tolist(),
                "atom_count": model.atom_count,
                "unit_cell_lattice_angstrom": unit_cell_data[
                    "unit_cell_lattice_angstrom"
                ].tolist(),
                "unit_cell_atom_coordinates_angstrom": unit_cell_data[
                    "unit_cell_atom_coordinates_angstrom"
                ].tolist(),
                "unit_cell_atom_fractional_coordinates": unit_cell_data[
                    "unit_cell_atom_fractional_coordinates"
                ].tolist(),
                "unit_cell_source_structure_path": str(
                    unit_cell_data["unit_cell_source_structure_path"].item()
                ),
                "distance_algorithm": "periodic-image-kdtree-v2",
            }
        )

        stage = time.perf_counter()
        scan = _scan_trajectory(trajectory_path, model.species)
        trajectory_cell = scan["cell"]
        cell_check = _validate_model_cell(trajectory_cell)
        summary["trajectory_cell_angstrom"] = trajectory_cell.tolist()
        summary["cell_validation"] = cell_check
        selection = _select_frames(scan["times_ps"], origin_count=int(origin_count))
        timings["trajectory_scan_s"] = time.perf_counter() - stage

        stage = time.perf_counter()
        selected = _read_selected_unwrapped_frames(
            trajectory_path, model.species, trajectory_cell, selection["required_frame_indices"]
        )
        timings["trajectory_select_and_unwrap_s"] = time.perf_counter() - stage

        stage = time.perf_counter()
        result = _accumulate_grouped_van_hove(
            selected, trajectory_cell, model.species, mapping, selection
        )
        result.update(unit_cell_data)
        timings["accumulation_s"] = time.perf_counter() - stage

        stage = time.perf_counter()
        output_path = output_dir / "unit_cell_atom_van_hove_features.npz"
        np.savez_compressed(output_path, **result)
        timings["output_write_s"] = time.perf_counter() - stage

        stage = time.perf_counter()
        plot_paths = _write_van_hove_plots(output_dir, result) if write_plots else []
        timings["plot_write_s"] = time.perf_counter() - stage
        timings["total_s"] = time.perf_counter() - started

        unique_mapping, group_sizes = np.unique(mapping, return_counts=True)
        summary.update(
            {
                "status": "computed",
                "frame_count": scan["frame_count"],
                "start_time_ps": scan["start_time_ps"],
                "end_time_ps": scan["end_time_ps"],
                "sample_dt_ps": scan["sample_dt_ps"],
                "heatmap_lag_times_ps": result["heatmap_lag_times_ps"].tolist(),
                "early_lag_times_ps": result["early_lag_times_ps"].tolist(),
                "late_lag_times_ps": result["late_lag_times_ps"].tolist(),
                "origin_selection": {
                    "target_grid": "trajectory_native",
                    "first_candidate_target_ps": selection["first_candidate_target_ps"],
                    "early_average_slice_count": len(result["early_lag_times_ps"]),
                    "late_average_slice_count": len(result["late_lag_times_ps"]),
                    "target_frame_indices": result["origin_target_frame_indices"].tolist(),
                    "target_times_ps": result["origin_target_times_ps"].tolist(),
                    "early_source_frame_indices": result["early_source_frame_indices"].tolist(),
                    "late_source_frame_indices": result["late_source_frame_indices"].tolist(),
                    "early_source_times_ps": result["early_source_times_ps"].tolist(),
                    "late_source_times_ps": result["late_source_times_ps"].tolist(),
                },
                "unit_cell_atom_count": len(unique_mapping),
                "unit_cell_atom_index": unique_mapping.tolist(),
                "unit_cell_species": unit_species,
                "mapping_group_sizes": group_sizes.tolist(),
                "element_atom_counts": {
                    element: model.species.count(element) for element in dict.fromkeys(model.species)
                },
                "radial_axis": {
                    "r_min_angstrom": 0.0,
                    "r_max_angstrom": R_MAX_ANGSTROM,
                    "n_bins": N_BINS,
                    "dr_angstrom": R_MAX_ANGSTROM / N_BINS,
                    "value_semantics": "spherical-shell-normalized van Hove function in A^-3",
                },
                "timings_s": timings,
                "peak_memory_mib": _peak_memory_mib(),
                "outputs": [output_path.name, summary_path.name, *plot_paths],
            }
        )
        _write_json(summary_path, summary)
        _merge_into_graph_features(output_dir, output_path, summary)
        summary["status"] = "completed"
        _write_json(summary_path, summary)
        return summary
    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        summary["timings_s"] = {**timings, "total_s": time.perf_counter() - started}
        summary["peak_memory_mib"] = _peak_memory_mib()
        _write_json(summary_path, summary)
        raise


def _iter_xyz_frames(path: Path) -> Iterator[tuple[int, str, list[list[str]]]]:
    with path.open(encoding="utf-8") as handle:
        frame_index = 0
        while True:
            count_line = handle.readline()
            while count_line and not count_line.strip():
                count_line = handle.readline()
            if not count_line:
                return
            try:
                atom_count = int(count_line.strip())
            except ValueError as exc:
                raise ValueError(f"invalid atom count at trajectory frame {frame_index}") from exc
            comment = handle.readline()
            if not comment:
                raise ValueError(f"trajectory frame {frame_index} is missing its comment line")
            rows = []
            for atom_index in range(atom_count):
                row = handle.readline()
                if not row:
                    raise ValueError(
                        f"trajectory frame {frame_index} is truncated at atom {atom_index + 1}"
                    )
                fields = row.split()
                if len(fields) < 4:
                    raise ValueError(
                        f"trajectory frame {frame_index} atom {atom_index + 1} has fewer than 4 fields"
                    )
                rows.append(fields)
            yield frame_index, comment.strip(), rows
            frame_index += 1


def _scan_trajectory(path: Path, species: list[str]) -> dict[str, Any]:
    if path.suffix == ".npz":
        return _scan_npz_trajectory(path, species)

    times = []
    expected_count = len(species)
    trajectory_cell = None
    for frame_index, comment, rows in _iter_xyz_frames(path):
        _validate_xyz_layout(comment, rows, frame_index)
        if len(rows) != expected_count or [row[0] for row in rows] != species:
            raise ValueError(f"trajectory frame {frame_index} does not match model.xyz order/count")
        cell = _parse_lattice_checked(comment, frame_index)
        if trajectory_cell is None:
            trajectory_cell = cell
        elif not np.allclose(cell, trajectory_cell, rtol=1e-7, atol=1e-7):
            raise ValueError("trajectory cell must remain constant across selected NVT data")
        if "Time=" not in comment:
            raise ValueError(f"trajectory frame {frame_index} is missing Time")
        time_ps = _parse_time_ps(comment, frame_index)
        if times and time_ps <= times[-1]:
            raise ValueError("trajectory times must be strictly increasing")
        times.append(time_ps)
    if not times:
        raise ValueError("trajectory contains no frames")
    times_array = np.asarray(times, dtype=float)
    if len(times_array) < 2:
        raise ValueError("trajectory needs at least two frames")
    intervals = np.diff(times_array)
    sample_dt = float(np.median(intervals))
    if not np.allclose(intervals, sample_dt, rtol=1e-7, atol=1e-9):
        raise ValueError("trajectory sampling interval is not constant")
    return {
        "frame_count": len(times_array),
        "times_ps": times_array,
        "start_time_ps": float(times_array[0]),
        "end_time_ps": float(times_array[-1]),
        "sample_dt_ps": sample_dt,
        "cell": np.asarray(trajectory_cell, dtype=float),
    }


def _scan_npz_trajectory(path: Path, species: list[str]) -> dict[str, Any]:
    expected_numbers = np.asarray([_ATOMIC_NUMBERS[element] for element in species], dtype=int)
    with np.load(path) as data:
        _validate_npz_layout(data, path)
        if not np.array_equal(data["numbers"], expected_numbers):
            raise ValueError(f"compressed trajectory does not match model.xyz species/order: {path}")
        cells = np.asarray(data["cells"], dtype=float)
        trajectory_cell = cells[0]
        if not np.allclose(cells, trajectory_cell[None, :, :], rtol=1e-7, atol=1e-7):
            raise ValueError("compressed trajectory cell must remain constant across selected NVT data")
        if "info_Time" not in data.files:
            raise ValueError(f"compressed trajectory is missing info_Time: {path}")
        times_array = np.asarray(data["info_Time"], dtype=float) * 1e-3
    if not np.all(np.isfinite(times_array)):
        raise ValueError("trajectory contains non-finite times")
    if len(times_array) < 2:
        raise ValueError("trajectory needs at least two frames")
    intervals = np.diff(times_array)
    if np.any(intervals <= 0):
        raise ValueError("trajectory times must be strictly increasing")
    sample_dt = float(np.median(intervals))
    if not np.allclose(intervals, sample_dt, rtol=1e-7, atol=1e-9):
        raise ValueError("trajectory sampling interval is not constant")
    return {
        "frame_count": len(times_array),
        "times_ps": times_array,
        "start_time_ps": float(times_array[0]),
        "end_time_ps": float(times_array[-1]),
        "sample_dt_ps": sample_dt,
        "cell": trajectory_cell,
    }


def _validate_npz_layout(data: Any, path: Path) -> None:
    required = {"numbers", "cells", "positions"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"compressed trajectory is missing fields {sorted(missing)}: {path}")
    numbers = data["numbers"]
    cells = data["cells"]
    positions = data["positions"]
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"invalid compressed positions shape: {positions.shape}")
    if cells.shape != (positions.shape[0], 3, 3):
        raise ValueError(f"compressed cells/positions frame mismatch: {cells.shape}")
    if numbers.shape != (positions.shape[1],):
        raise ValueError(f"compressed numbers/positions atom mismatch: {numbers.shape}")
    if not np.all(np.isfinite(cells)) or not np.all(np.isfinite(positions)):
        raise ValueError("compressed trajectory contains non-finite cell or position values")


def _select_frames(
    times_ps: np.ndarray,
    *,
    origin_count: int,
) -> dict[str, Any]:
    if origin_count <= 0:
        raise ValueError("origin_count must be positive")
    times = np.asarray(times_ps, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("trajectory needs at least two time points")
    intervals = np.diff(times)
    if np.any(intervals <= 0):
        raise ValueError("trajectory times must be strictly increasing")
    dt = float(np.median(intervals))
    if not np.allclose(intervals, dt, rtol=1e-7, atol=1e-9):
        raise ValueError("trajectory sampling interval is not constant")

    max_lag_offset = int(round(MAX_LAG_PS / dt))
    if not np.isclose(max_lag_offset * dt, MAX_LAG_PS, rtol=0.0, atol=1e-7):
        raise ValueError(f"{MAX_LAG_PS:g} ps maximum lag does not lie on the trajectory time grid")
    if max_lag_offset >= len(times):
        raise ValueError(f"trajectory must span at least {MAX_LAG_PS:g} ps")

    heatmap_offsets = np.arange(max_lag_offset + 1, dtype=int)
    heatmap_lags = heatmap_offsets.astype(float) * dt
    early_offsets = np.asarray([0], dtype=int)
    early = np.asarray([0.0])
    late_mask = (heatmap_lags >= LATE_LAG_START_PS - 1e-7) & (
        heatmap_lags <= MAX_LAG_PS + 1e-7
    )
    late_offsets = heatmap_offsets[late_mask]
    late = heatmap_lags[late_mask]
    if not len(late) or not np.isclose(late[-1], MAX_LAG_PS, rtol=0.0, atol=1e-7):
        raise ValueError("late van Hove window does not include the 50 ps heatmap slice")

    candidate_frames = np.arange(max_lag_offset, len(times), dtype=int)
    candidate_times = times[candidate_frames]
    if len(candidate_frames) < origin_count:
        raise ValueError(
            f"only {len(candidate_frames)} target times are available for {origin_count} origins"
        )
    choice = np.rint(np.linspace(0, len(candidate_frames) - 1, origin_count)).astype(int)
    if len(np.unique(choice)) != origin_count:
        raise ValueError("uniform origin selection produced duplicate target times")
    target_frames = candidate_frames[choice]
    target_times = candidate_times[choice]
    early_sources = target_frames[:, None] - early_offsets[None, :]
    late_sources = target_frames[:, None] - late_offsets[None, :]
    early_source_times = times[early_sources]
    late_source_times = times[late_sources]
    required = np.unique(np.concatenate([target_frames, early_sources.ravel(), late_sources.ravel()]))
    return {
        "first_candidate_target_ps": float(candidate_times[0]),
        "heatmap_lag_times_ps": heatmap_lags,
        "early_lag_times_ps": early,
        "late_lag_times_ps": late,
        "target_frame_indices": target_frames,
        "target_times_ps": target_times,
        "early_source_frame_indices": early_sources,
        "late_source_frame_indices": late_sources,
        "early_source_times_ps": early_source_times,
        "late_source_times_ps": late_source_times,
        "required_frame_indices": required,
    }


def _read_selected_unwrapped_frames(
    path: Path, species: list[str], model_cell: np.ndarray, selected_indices: np.ndarray
) -> dict[int, np.ndarray]:
    if path.suffix == ".npz":
        return _read_selected_unwrapped_npz_frames(path, species, model_cell, selected_indices)

    wanted = {int(value) for value in selected_indices}
    selected: dict[int, np.ndarray] = {}
    previous_fractional = None
    images = None
    for frame_index, comment, rows in _iter_xyz_frames(path):
        _validate_xyz_layout(comment, rows, frame_index)
        if len(rows) != len(species) or [row[0] for row in rows] != species:
            raise ValueError(f"trajectory frame {frame_index} does not match model.xyz order/count")
        frame_cell = _parse_lattice_checked(comment, frame_index)
        positions = np.asarray([[float(value) for value in row[1:4]] for row in rows])
        fractional = positions @ np.linalg.inv(frame_cell)
        fractional -= np.floor(fractional)
        if previous_fractional is None:
            images = np.zeros_like(fractional)
        else:
            images -= np.round(fractional - previous_fractional)
        previous_fractional = fractional
        if frame_index in wanted:
            selected[frame_index] = (fractional + images) @ model_cell
    missing = wanted.difference(selected)
    if missing:
        raise ValueError(f"selected trajectory frames are missing: {sorted(missing)[:5]}")
    if not np.all(np.isfinite(np.asarray(list(selected.values())))):
        raise ValueError("trajectory contains non-finite coordinates")
    return selected


def _read_selected_unwrapped_npz_frames(
    path: Path, species: list[str], model_cell: np.ndarray, selected_indices: np.ndarray
) -> dict[int, np.ndarray]:
    wanted = {int(value) for value in selected_indices}
    selected: dict[int, np.ndarray] = {}
    expected_numbers = np.asarray([_ATOMIC_NUMBERS[element] for element in species], dtype=int)
    previous_fractional = None
    images = None
    with np.load(path) as data:
        _validate_npz_layout(data, path)
        if not np.array_equal(data["numbers"], expected_numbers):
            raise ValueError(f"compressed trajectory does not match model.xyz species/order: {path}")
        cells = data["cells"]
        positions = data["positions"]
        for frame_index in range(len(positions)):
            frame_cell = np.asarray(cells[frame_index], dtype=float)
            if not np.allclose(frame_cell, model_cell, rtol=1e-7, atol=1e-7):
                raise ValueError(f"trajectory frame {frame_index} cell does not match model.xyz")
            fractional = np.asarray(positions[frame_index], dtype=float) @ np.linalg.inv(frame_cell)
            fractional -= np.floor(fractional)
            if previous_fractional is None:
                images = np.zeros_like(fractional)
            else:
                images -= np.round(fractional - previous_fractional)
            previous_fractional = fractional
            if frame_index in wanted:
                selected[frame_index] = (fractional + images) @ model_cell
            if len(selected) == len(wanted) and frame_index >= max(wanted):
                break
    missing = wanted.difference(selected)
    if missing:
        raise ValueError(f"selected trajectory frames are missing: {sorted(missing)[:5]}")
    if not np.all(np.isfinite(np.asarray(list(selected.values())))):
        raise ValueError("trajectory contains non-finite coordinates")
    return selected


def _accumulate_grouped_van_hove(
    selected: dict[int, np.ndarray],
    cell: np.ndarray,
    species: list[str],
    mapping: np.ndarray,
    selection: dict[str, Any],
) -> dict[str, np.ndarray]:
    edges = np.linspace(0.0, R_MAX_ANGSTROM, N_BINS + 1)
    dr = R_MAX_ANGSTROM / N_BINS
    unique_mapping = np.unique(mapping)
    if not np.array_equal(unique_mapping, np.sort(unique_mapping)):
        raise ValueError("unit_cell_atom_index sorting failed")
    group_lookup = {value: index for index, value in enumerate(unique_mapping)}
    atom_groups = np.asarray([group_lookup[value] for value in mapping], dtype=int)
    group_sizes = np.bincount(atom_groups, minlength=len(unique_mapping)).astype(float)
    early_counts = np.zeros((len(unique_mapping), N_BINS), dtype=np.float64)
    late_counts = np.zeros_like(early_counts)
    self_counts = np.zeros_like(early_counts)
    element_indices = {
        element: np.flatnonzero(np.asarray(species) == element)
        for element in dict.fromkeys(species)
    }
    translations = np.asarray(
        [i * cell[0] + j * cell[1] + k * cell[2] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    )
    inv_cell = np.linalg.inv(cell)

    target_frames = selection["target_frame_indices"]
    for origin_index, target_frame in enumerate(target_frames):
        target = selected[int(target_frame)]
        target_fractional = (target @ inv_cell) % 1.0
        target_wrapped = target_fractional @ cell
        trees = {}
        tree_ids = {}
        tree_positions = {}
        for element, indices in element_indices.items():
            replicated = (target_wrapped[indices][None, :, :] + translations[:, None, :]).reshape(-1, 3)
            trees[element] = cKDTree(replicated)
            tree_ids[element] = np.tile(indices, len(translations))
            tree_positions[element] = replicated

        for phase, source_matrix, accumulator in (
            ("early", selection["early_source_frame_indices"], early_counts),
            ("late", selection["late_source_frame_indices"], late_counts),
        ):
            for source_frame in source_matrix[origin_index]:
                source = selected[int(source_frame)]
                source_wrapped = ((source @ inv_cell) % 1.0) @ cell
                if phase == "late":
                    distances = np.linalg.norm(target - source, axis=1)
                    bins = np.floor(distances / dr).astype(int)
                    valid = (bins >= 0) & (bins < N_BINS)
                    np.add.at(self_counts, (atom_groups[valid], bins[valid]), 1.0)
                for element, center_indices in element_indices.items():
                    neighbors = trees[element].query_ball_point(
                        source_wrapped[center_indices], R_MAX_ANGSTROM
                    )
                    ids = tree_ids[element]
                    for center_id, local_neighbors in zip(center_indices, neighbors):
                        if not local_neighbors:
                            continue
                        partner_ids = ids[np.asarray(local_neighbors, dtype=int)]
                        partner_positions = tree_positions[element][np.asarray(local_neighbors, dtype=int)]
                        keep = partner_ids != center_id
                        if not np.any(keep):
                            continue
                        partner_ids = partner_ids[keep]
                        partner_positions = partner_positions[keep]
                        distances = np.linalg.norm(partner_positions - source_wrapped[center_id], axis=1)
                        bins = np.floor(distances / dr).astype(int)
                        valid = (bins >= 0) & (bins < N_BINS)
                        np.add.at(
                            accumulator,
                            (np.full(np.count_nonzero(valid), atom_groups[center_id]), bins[valid]),
                            1.0,
                        )

    origin_count = len(target_frames)
    early_denominator = origin_count * len(selection["early_lag_times_ps"]) * group_sizes
    late_denominator = origin_count * len(selection["late_lag_times_ps"]) * group_sizes
    shell = 4.0 * np.pi / 3.0 * (edges[1:] ** 3 - edges[:-1] ** 3)
    early_mean = early_counts / early_denominator[:, None] / shell[None, :]
    late_mean = late_counts / late_denominator[:, None] / shell[None, :]
    self_mean = self_counts / late_denominator[:, None] / shell[None, :]
    unit_species = np.asarray(
        [species[np.flatnonzero(mapping == value)[0]] for value in unique_mapping], dtype="U"
    )
    return {
        "r_edges_angstrom": edges,
        "r_centers_angstrom": 0.5 * (edges[:-1] + edges[1:]),
        "unit_cell_atom_index": unique_mapping.astype(int),
        "species": unit_species,
        "self_late_mean_angstrom_minus3": self_mean,
        "distinct_early_mean_angstrom_minus3": early_mean,
        "distinct_late_mean_angstrom_minus3": late_mean,
        "distinct_late_minus_early_angstrom_minus3": late_mean - early_mean,
        "self_captured_probability": self_counts.sum(axis=1) / late_denominator,
        "distinct_early_captured_count": early_counts.sum(axis=1) / early_denominator,
        "distinct_late_captured_count": late_counts.sum(axis=1) / late_denominator,
        "heatmap_lag_times_ps": np.asarray(selection["heatmap_lag_times_ps"]),
        "early_lag_times_ps": np.asarray(selection["early_lag_times_ps"]),
        "late_lag_times_ps": np.asarray(selection["late_lag_times_ps"]),
        "origin_target_frame_indices": np.asarray(target_frames, dtype=int),
        "origin_target_times_ps": np.asarray(selection["target_times_ps"]),
        "early_source_frame_indices": np.asarray(selection["early_source_frame_indices"], dtype=int),
        "late_source_frame_indices": np.asarray(selection["late_source_frame_indices"], dtype=int),
        "early_source_times_ps": np.asarray(selection["early_source_times_ps"]),
        "late_source_times_ps": np.asarray(selection["late_source_times_ps"]),
    }


def _validate_model_cell(cell: np.ndarray) -> dict[str, Any]:
    cell = np.asarray(cell, dtype=float)
    volume = abs(float(np.linalg.det(cell)))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("model.xyz cell has invalid volume")
    face_heights = np.asarray(
        [volume / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    )
    lengths = np.linalg.norm(cell, axis=1)
    cosines = np.asarray(
        [
            abs(float(np.dot(cell[i], cell[j]) / (lengths[i] * lengths[j])))
            for i, j in ((0, 1), (0, 2), (1, 2))
        ]
    )
    cutoff_limit = 0.45 * float(np.min(face_heights))
    if R_MAX_ANGSTROM > cutoff_limit + 1e-12:
        raise ValueError(
            f"fixed 10 A cutoff exceeds 0.45 * minimum cell face height ({cutoff_limit:.6g} A)"
        )
    return {
        "volume_angstrom3": volume,
        "face_heights_angstrom": face_heights.tolist(),
        "max_absolute_axis_cosine": float(np.max(cosines)),
        "orthogonality_supported": True,
        "cutoff_angstrom": R_MAX_ANGSTROM,
        "cutoff_limit_angstrom": cutoff_limit,
        "passed": True,
    }


def _parse_lattice_checked(comment: str, frame_index: int) -> np.ndarray:
    try:
        cell = _parse_lattice(comment)
    except (ValueError, IndexError) as exc:
        raise ValueError(f"trajectory frame {frame_index} has invalid or missing Lattice") from exc
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        raise ValueError(f"trajectory frame {frame_index} has invalid Lattice")
    return cell


def _validate_xyz_layout(comment: str, rows: list[list[str]], frame_index: int) -> None:
    try:
        properties = _parse_properties(comment)
    except ValueError as exc:
        raise ValueError(f"trajectory frame {frame_index} has invalid Properties") from exc
    if (
        len(properties) < 2
        or properties[0].name != "species"
        or properties[0].count != 1
        or properties[1].name != "position"
        or properties[1].count != 3
    ):
        raise ValueError(
            f"trajectory frame {frame_index} must begin with species:S:1:pos:R:3"
        )
    expected_fields = sum(item.count for item in properties)
    if any(len(row) != expected_fields for row in rows):
        raise ValueError(f"trajectory frame {frame_index} rows do not match Properties")


def _peak_memory_mib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / 1024.0


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _merge_into_graph_features(output_dir: Path, source: Path, summary: dict[str, Any]) -> None:
    """Merge standalone van Hove arrays into an existing graph NPZ, if present."""
    target = output_dir / "unit_cell_graph_features.npz"
    if not target.is_file():
        return
    # Existing production graph files contain trusted object-dtype status
    # arrays. The standalone van Hove file remains restricted to non-object
    # arrays at this merge boundary.
    with np.load(target, allow_pickle=True) as graph_data:
        merged = {}
        for name in graph_data.files:
            value = graph_data[name]
            merged[name] = np.asarray(value, dtype=str) if value.dtype.hasobject else value
    with np.load(source, allow_pickle=False) as van_hove_data:
        for name in van_hove_data.files:
            merged[f"van_hove_{name}"] = van_hove_data[name]
    temporary = target.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(temporary, **merged)
        with np.load(temporary, allow_pickle=True) as check:
            if set(check.files) != set(merged):
                raise ValueError(f"merged graph key mismatch: {temporary}")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    source.unlink()
    summary["merged_into"] = target.name
    summary["outputs"] = [name for name in summary.get("outputs", []) if name != source.name]
    if target.name not in summary["outputs"]:
        summary["outputs"].append(target.name)


def _write_van_hove_plots(output_dir: Path, result: dict[str, np.ndarray]) -> list[str]:
    """Write the four stored radial curves for each unit-cell atom."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for obsolete in (
        "self_late_mean.png",
        "distinct_early_mean.png",
        "distinct_late_mean.png",
        "radial_curves_and_capture.png",
        "self_van_hove_heatmap_atom_0001.png",
        "distinct_van_hove_heatmap_atom_0001.png",
        "van_hove_four_curves.png",
        "van_hove_four_curves_atom_0001.png",
    ):
        (plot_dir / obsolete).unlink(missing_ok=True)
    per_atom_dir = plot_dir / "per_atom"
    per_atom_dir.mkdir(parents=True, exist_ok=True)
    radii = result["r_centers_angstrom"]
    indices = result["unit_cell_atom_index"]
    species = result["species"]
    written: list[str] = []
    curve_fields = (
        ("self_late_mean_angstrom_minus3", "self: 45-50 ps mean"),
        ("distinct_early_mean_angstrom_minus3", "distinct: lag 0"),
        ("distinct_late_mean_angstrom_minus3", "distinct: 45-50 ps mean"),
        ("distinct_late_minus_early_angstrom_minus3", "distinct: late mean - lag 0"),
    )
    for row, (unit_index, element) in enumerate(zip(indices, species)):
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, label in curve_fields:
            ax.plot(radii, result[name][row], lw=1.4, label=label)
        ax.axhline(0.0, color="black", lw=0.6, alpha=0.5)
        ax.set_title(f"Unit-cell atom {unit_index} ({element})")
        ax.set_xlabel("r (Angstrom)")
        ax.set_ylabel("van Hove function (A^-3)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        filename = f"unit_cell_atom_{int(unit_index):04d}_{element}.png"
        path = per_atom_dir / filename
        fig.savefig(path, dpi=180)
        plt.close(fig)
        written.append(str(Path("plots") / "per_atom" / filename))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract unit-cell atom van Hove node features")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trajectory-file", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--origin-count", type=int, required=True)
    parser.add_argument("--mapping-file", default="model.xyz.atom_mapping.csv")
    parser.add_argument("--unit-cell-structure", type=Path, default=None)
    parser.add_argument("--no-plots", action="store_true", help="skip PNG plot generation")
    args = parser.parse_args()
    summary = process_unit_cell_van_hove(
        run_dir=args.run_dir,
        trajectory_file=args.trajectory_file,
        output_dir=args.output_dir,
        origin_count=args.origin_count,
        mapping_file=args.mapping_file,
        unit_cell_structure=args.unit_cell_structure,
        write_plots=not args.no_plots,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
