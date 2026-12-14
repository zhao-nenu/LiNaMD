from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import sys
from typing import Any, Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from postprocess_md.gpumd_io import parse_run_in, read_model_xyz
    from postprocess_md.species import assign_species_roles, indices_for_role
else:
    from .gpumd_io import parse_run_in, read_model_xyz
    from .species import assign_species_roles, indices_for_role


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-cell", required=True)
    parser.add_argument("--mobile-species", default="Li")
    parser.add_argument("--grid-size", type=int, default=48)
    parser.add_argument("--max-sites", type=int, default=80)
    parser.add_argument("--min-site-distance", type=float, default=0.75)
    parser.add_argument("--assignment-radius", type=float, default=1.8)
    parser.add_argument("--min-residence-ps", type=float, default=0.1)
    parser.add_argument("--chunk-frames", type=int, default=200)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=1)
    args = parser.parse_args(argv)

    summary = process_stream_dynamics(
        run_dir=Path(args.run_dir),
        output_dir=Path(args.output_dir),
        reference_cell_path=Path(args.reference_cell),
        mobile_species=[item for item in args.mobile_species.split(",") if item],
        grid_size=args.grid_size,
        max_sites=args.max_sites,
        min_site_distance=args.min_site_distance,
        assignment_radius=args.assignment_radius,
        min_residence_ps=args.min_residence_ps,
        chunk_frames=args.chunk_frames,
        max_frames=args.max_frames or None,
        frame_stride=args.frame_stride,
    )
    print(json.dumps(summary, indent=2, default=_json_default))
    return 0


def process_stream_dynamics(
    *,
    run_dir: Path,
    output_dir: Path,
    reference_cell_path: Path,
    mobile_species: list[str],
    grid_size: int,
    max_sites: int,
    min_site_distance: float,
    assignment_radius: float,
    min_residence_ps: float,
    chunk_frames: int,
    max_frames: int | None = None,
    frame_stride: int = 1,
) -> dict[str, Any]:
    frame_stride = max(1, int(frame_stride))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    run_config = parse_run_in(run_dir / "run.in")
    model = read_model_xyz(run_dir / "model.xyz")
    reference_cell = _read_reference_cell(reference_cell_path)
    role_data = assign_species_roles(model.species, mobile_species=mobile_species)
    mobile_indices = indices_for_role(role_data, "M")
    if not mobile_indices:
        raise ValueError("No mobile ions were found")

    first_pass = _density_and_msd_pass(
        run_dir / "dump.xyz",
        mobile_indices,
        model.cell,
        reference_cell,
        grid_size,
        max_frames=max_frames,
        frame_stride=frame_stride,
    )
    times = first_pass["times_ps"]
    msd_total = first_pass["msd_total_angstrom2"]
    diffusion = _fit_diffusion(times, msd_total)
    sites = _detect_sites_from_grid(
        first_pass["density_counts"],
        reference_cell,
        max_sites=max_sites,
        min_site_distance=min_site_distance,
    )
    network = _assignment_pass(
        run_dir / "dump.xyz",
        mobile_indices,
        model.cell,
        reference_cell,
        sites,
        assignment_radius=assignment_radius,
        min_residence_ps=min_residence_ps,
        chunk_frames=chunk_frames,
        max_frames=max_frames,
        frame_stride=frame_stride,
    )

    _write_msd_csv(output_dir / "stream_msd_curve.csv", times, first_pass["msd_xyz_angstrom2"], msd_total)
    _write_density_npz(output_dir / "stream_density_grid.npz", first_pass["density_counts"], reference_cell)
    _write_sites(output_dir / "stream_sites.csv", output_dir / "stream_sites.json", sites)
    _write_edges(output_dir / "stream_edges.csv", network["edges"])
    _write_jumps(output_dir / "stream_jumps.csv", network["jumps"])
    graph_payload = {key: value for key, value in network.items() if key != "jumps"}
    graph_payload["jump_count"] = len(network["jumps"])
    graph_payload["jumps_file"] = "stream_jumps.csv"
    _write_json(output_dir / "stream_site_graph.json", graph_payload)

    _plot_msd(plot_dir / "stream_msd.png", times, msd_total, diffusion)
    _plot_density_projections(plot_dir, first_pass["density_counts"], sites)
    _plot_site_graph(plot_dir / "stream_site_graph_xy.png", sites, network["edges"])
    _plot_edge_rates(plot_dir / "stream_edge_counts.png", network["edges"])

    summary = {
        "schema_version": "md-stream-dynamics-v1",
        "run_dir": str(run_dir),
        "dump_path": str(run_dir / "dump.xyz"),
        "reference_cell_path": str(reference_cell_path),
        "frame_count": int(len(times)),
        "mobile_ion_count": len(mobile_indices),
        "time_start_ps": float(times[0]) if len(times) else None,
        "time_stop_ps": float(times[-1]) if len(times) else None,
        "dt_ps_median": float(np.median(np.diff(times))) if len(times) > 1 else None,
        "D_single_origin_cm2_s": diffusion["D_cm2_s"],
        "fit_r2": diffusion["fit_r2"],
        "site_count": len(sites),
        "assigned_fraction": network["assigned_fraction"],
        "jump_count": len(network["jumps"]),
        "edge_count": len(network["edges"]),
        "grid_size": grid_size,
        "frame_stride": frame_stride,
        "assignment_radius_angstrom": assignment_radius,
        "min_residence_ps": min_residence_ps,
        "run_config": run_config,
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
        "plots": sorted(path.name for path in plot_dir.iterdir() if path.is_file()),
    }
    _write_json(output_dir / "stream_summary.json", summary)
    return summary


def _density_and_msd_pass(
    dump_path: Path,
    mobile_indices: list[int],
    model_cell: np.ndarray,
    reference_cell: np.ndarray,
    grid_size: int,
    *,
    max_frames: int | None,
    frame_stride: int,
) -> dict[str, Any]:
    density = np.zeros((grid_size, grid_size, grid_size), dtype=np.int64)
    inv_reference = np.linalg.inv(reference_cell)
    previous_fractional = None
    image_offsets = None
    origin_unwrapped = None
    times = []
    msd_total = []
    msd_xyz = []

    for frame_index, time_ps, cell, mobile_positions in _iter_mobile_frames(dump_path, mobile_indices):
        if frame_index % frame_stride != 0:
            continue
        if max_frames is not None and len(times) >= max_frames:
            break
        fractional = mobile_positions @ np.linalg.inv(cell)
        wrapped_fractional = fractional - np.floor(fractional)
        reference_fractional = (wrapped_fractional @ model_cell @ inv_reference) % 1.0
        grid_indices = np.floor(reference_fractional * grid_size).astype(int) % grid_size
        np.add.at(density, (grid_indices[:, 0], grid_indices[:, 1], grid_indices[:, 2]), 1)

        if previous_fractional is None:
            image_offsets = np.zeros_like(wrapped_fractional)
            origin_unwrapped = wrapped_fractional.copy()
        else:
            delta = wrapped_fractional - previous_fractional
            image_offsets = image_offsets - np.round(delta)
        previous_fractional = wrapped_fractional

        unwrapped = wrapped_fractional + image_offsets
        displacement = (unwrapped - origin_unwrapped) @ model_cell
        squared_xyz = displacement**2
        times.append(time_ps)
        msd_xyz.append(np.mean(squared_xyz, axis=0))
        msd_total.append(float(np.mean(np.sum(squared_xyz, axis=1))))

    return {
        "density_counts": density,
        "times_ps": np.asarray(times, dtype=float),
        "msd_total_angstrom2": np.asarray(msd_total, dtype=float),
        "msd_xyz_angstrom2": np.asarray(msd_xyz, dtype=float),
    }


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
) -> dict[str, Any]:
    if not sites:
        return {
            "schema_version": "md-stream-site-graph-v1",
            "status": "no_sites",
            "sites": [],
            "edges": [],
            "jumps": [],
            "assigned_fraction": 0.0,
            "metadata": {"assignment_radius_angstrom": assignment_radius},
        }

    site_fractional = np.asarray([site["fractional_center"] for site in sites], dtype=float)
    inv_reference = np.linalg.inv(reference_cell)
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    residence_totals: dict[int, float] = defaultdict(float)
    jumps: list[dict[str, Any]] = []
    current_site: np.ndarray | None = None
    current_start: np.ndarray | None = None
    assigned_count = 0
    total_count = 0
    last_time = None
    chunk_fractional = []
    chunk_times = []

    for _frame_index, time_ps, cell, mobile_positions in _iter_mobile_frames(dump_path, mobile_indices):
        if _frame_index % frame_stride != 0:
            continue
        if max_frames is not None and total_count // len(mobile_indices) >= max_frames:
            break
        fractional = mobile_positions @ np.linalg.inv(cell)
        wrapped_fractional = fractional - np.floor(fractional)
        reference_fractional = (wrapped_fractional @ model_cell @ inv_reference) % 1.0
        chunk_fractional.append(reference_fractional)
        chunk_times.append(time_ps)
        if len(chunk_fractional) >= chunk_frames:
            current_site, current_start, last_time, assigned, total = _consume_assignment_chunk(
                np.asarray(chunk_fractional, dtype=float),
                np.asarray(chunk_times, dtype=float),
                site_fractional,
                reference_cell,
                assignment_radius,
                min_residence_ps,
                current_site,
                current_start,
                last_time,
                edge_counts,
                residence_totals,
                jumps,
                mobile_indices,
            )
            assigned_count += assigned
            total_count += total
            chunk_fractional = []
            chunk_times = []

    if chunk_fractional:
        current_site, current_start, last_time, assigned, total = _consume_assignment_chunk(
            np.asarray(chunk_fractional, dtype=float),
            np.asarray(chunk_times, dtype=float),
            site_fractional,
            reference_cell,
            assignment_radius,
            min_residence_ps,
            current_site,
            current_start,
            last_time,
            edge_counts,
            residence_totals,
            jumps,
            mobile_indices,
        )
        assigned_count += assigned
        total_count += total

    if current_site is not None and current_start is not None and last_time is not None:
        for site_index, start in zip(current_site, current_start):
            if site_index >= 0:
                residence_totals[int(site_index)] += max(0.0, float(last_time - start))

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
        },
    }


def _consume_assignment_chunk(
    fractional: np.ndarray,
    times: np.ndarray,
    site_fractional: np.ndarray,
    reference_cell: np.ndarray,
    assignment_radius: float,
    min_residence_ps: float,
    current_site: np.ndarray | None,
    current_start: np.ndarray | None,
    last_time: float | None,
    edge_counts: dict[tuple[int, int], int],
    residence_totals: dict[int, float],
    jumps: list[dict[str, Any]],
    mobile_indices: list[int],
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    delta = fractional[:, :, None, :] - site_fractional[None, None, :, :]
    delta -= np.round(delta)
    cartesian_delta = delta @ reference_cell
    distances = np.linalg.norm(cartesian_delta, axis=3)
    nearest = np.argmin(distances, axis=2)
    nearest_distance = np.take_along_axis(distances, nearest[:, :, None], axis=2)[:, :, 0]
    assignments = np.where(nearest_distance <= assignment_radius, nearest, -1)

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
                residence_totals[old_site] += max(0.0, duration)
            if old_site >= 0 and new_site >= 0 and duration >= min_residence_ps:
                edge_counts[(old_site, new_site)] += 1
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
    max_sites: int,
    min_site_distance: float,
) -> list[dict[str, Any]]:
    smooth = gaussian_filter(counts.astype(float), sigma=1.0, mode="wrap")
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
    grid_size = counts.shape[0]
    selected: list[dict[str, Any]] = []
    total_counts = float(np.sum(counts))
    for candidate_index in order:
        index = candidates[candidate_index]
        fractional = (index.astype(float) + 0.5) / grid_size
        if any(_pbc_distance(fractional, np.asarray(site["fractional_center"]), reference_cell) < min_site_distance for site in selected):
            continue
        cartesian = fractional @ reference_cell
        count = float(counts[tuple(index)])
        selected.append(
            {
                "site_index": len(selected),
                "site_id": f"site_{len(selected)}",
                "grid_index": index.astype(int).tolist(),
                "fractional_center": fractional.round(10).tolist(),
                "cartesian_center": cartesian.round(10).tolist(),
                "density_count": count,
                "smoothed_density": float(values[candidate_index]),
                "occupancy_fraction": count / total_counts if total_counts else 0.0,
            }
        )
        if len(selected) >= max_sites:
            break
    return selected


def _iter_mobile_frames(
    path: Path,
    mobile_indices: list[int],
) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    mobile_set = set(mobile_indices)
    frame_index = 0
    with path.open("r", encoding="utf-8") as handle:
        while True:
            count_line = handle.readline()
            if not count_line:
                break
            if not count_line.strip():
                continue
            atom_count = int(count_line.strip())
            comment = handle.readline().strip()
            cell = _parse_lattice(comment)
            positions = []
            for atom_index in range(atom_count):
                row = handle.readline().split()
                if atom_index in mobile_set:
                    positions.append([float(row[1]), float(row[2]), float(row[3])])
            yield frame_index, _parse_time_ps(comment, frame_index), cell, np.asarray(positions, dtype=float)
            frame_index += 1


def _fit_diffusion(times_ps: np.ndarray, msd_total: np.ndarray) -> dict[str, Any]:
    if len(times_ps) < 3:
        return {"D_cm2_s": float("nan"), "fit_r2": float("nan"), "fit_window_ps": None}
    elapsed = times_ps - times_ps[0]
    mask = (elapsed >= 10.0) & (elapsed <= 30.0)
    if np.count_nonzero(mask) < 3:
        return {"D_cm2_s": float("nan"), "fit_r2": float("nan"), "fit_window_ps": None}
    slope, intercept = np.polyfit(elapsed[mask], msd_total[mask], 1)
    fitted = slope * elapsed[mask] + intercept
    residual = msd_total[mask] - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((msd_total[mask] - np.mean(msd_total[mask])) ** 2))
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return {
        "D_cm2_s": float(slope / 6.0 / 1e4),
        "fit_r2": float(r2),
        "fit_slope_angstrom2_ps": float(slope),
        "fit_intercept_angstrom2": float(intercept),
        "fit_window_ps": [float(np.min(elapsed[mask])), float(np.max(elapsed[mask]))],
    }


def _read_reference_cell(path: Path) -> np.ndarray:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scale = float(lines[1].split()[0])
    return np.asarray([[float(value) for value in lines[index].split()[:3]] for index in range(2, 5)], dtype=float) * scale


def _parse_lattice(comment: str) -> np.ndarray:
    marker = 'Lattice="'
    start = comment.index(marker) + len(marker)
    stop = comment.index('"', start)
    values = [float(value) for value in comment[start:stop].split()]
    return np.asarray(values, dtype=float).reshape(3, 3)


def _parse_time_ps(comment: str, frame_index: int) -> float:
    marker = "Time="
    if marker not in comment:
        return float(frame_index)
    start = comment.index(marker) + len(marker)
    stop = comment.find(" ", start)
    raw_time = float(comment[start:] if stop < 0 else comment[start:stop])
    return raw_time * 1e-3


def _pbc_distance(left_fractional: np.ndarray, right_fractional: np.ndarray, cell: np.ndarray) -> float:
    delta = left_fractional - right_fractional
    delta -= np.round(delta)
    return float(np.linalg.norm(delta @ cell))


def _write_msd_csv(path: Path, times: np.ndarray, msd_xyz: np.ndarray, msd_total: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_ps", "msd_x_angstrom2", "msd_y_angstrom2", "msd_z_angstrom2", "msd_total_angstrom2"])
        for time_ps, xyz, total in zip(times, msd_xyz, msd_total):
            writer.writerow([float(time_ps), float(xyz[0]), float(xyz[1]), float(xyz[2]), float(total)])


def _write_density_npz(path: Path, density: np.ndarray, reference_cell: np.ndarray) -> None:
    np.savez_compressed(path, density_counts=density, reference_cell=reference_cell)


def _write_sites(csv_path: Path, json_path: Path | None, sites: list[dict[str, Any]]) -> None:
    if json_path is not None:
        _write_json(json_path, {"schema_version": "md-stream-sites-v1", "sites": sites})
    fieldnames = ["site_id", "fractional_x", "fractional_y", "fractional_z", "cartesian_x", "cartesian_y", "cartesian_z", "density_count", "occupancy_fraction", "residence_time_ps"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for site in sites:
            writer.writerow(
                {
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
                }
            )


def _write_edges(path: Path, edges: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["source", "target", "target_periodic_image_translation", "jump_count", "rate_ps_inv", "distance_angstrom"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for edge in edges:
            row = dict(edge)
            row["target_periodic_image_translation"] = " ".join(str(value) for value in edge.get("target_periodic_image_translation", [0, 0, 0]))
            writer.writerow(row)


def _write_jumps(path: Path, jumps: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["atom_index", "source", "target", "time_ps", "source_residence_ps"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for jump in jumps:
            writer.writerow(jump)


def _plot_msd(path: Path, times: np.ndarray, msd_total: np.ndarray, diffusion: dict[str, Any]) -> None:
    elapsed = times - times[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(elapsed, msd_total, lw=1.2)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("single-origin MSD (A$^2$)")
    ax.set_title(f"D = {diffusion['D_cm2_s']:.3e} cm$^2$/s")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_density_projections(plot_dir: Path, density: np.ndarray, sites: list[dict[str, Any]]) -> None:
    projections = {
        "xy": np.sum(density, axis=2),
        "xz": np.sum(density, axis=1),
        "yz": np.sum(density, axis=0),
    }
    for name, values in projections.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(values.T, origin="lower", cmap="magma", interpolation="nearest")
        ax.set_title(f"Li density projection {name}")
        ax.set_xlabel(name[0])
        ax.set_ylabel(name[1])
        fig.tight_layout()
        fig.savefig(plot_dir / f"stream_density_{name}.png", dpi=180)
        plt.close(fig)


def _plot_site_graph(path: Path, sites: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    site_lookup = {site["site_id"]: site for site in sites}
    if sites:
        xy = np.asarray([[site["fractional_center"][0], site["fractional_center"][1]] for site in sites], dtype=float)
        sizes = 40 + 800 * np.asarray([site.get("occupancy_fraction", 0.0) for site in sites], dtype=float)
        ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c="tab:blue", alpha=0.8)
    for edge in edges:
        source = site_lookup.get(edge["source"])
        target = site_lookup.get(edge["target"])
        if not source or not target:
            continue
        start = np.asarray(source["fractional_center"][:2], dtype=float)
        stop = np.asarray(target["fractional_center"][:2], dtype=float)
        translation = np.asarray(edge.get("target_periodic_image_translation", [0, 0, 0])[:2], dtype=float)
        stop = stop + translation
        ax.plot([start[0], stop[0]], [start[1], stop[1]], c="tab:red", alpha=0.25 + 0.75 * min(1.0, edge["jump_count"] / 100.0), lw=0.5 + min(4.0, edge["jump_count"] / 20.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("fractional x")
    ax.set_ylabel("fractional y")
    ax.set_title("Migration site graph projection")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_edge_rates(path: Path, edges: list[dict[str, Any]]) -> None:
    top_edges = sorted(edges, key=lambda edge: edge["jump_count"], reverse=True)[:20]
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{edge['source']}->{edge['target']}" for edge in top_edges]
    values = [edge["jump_count"] for edge in top_edges]
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("jump count")
    ax.set_title("Top migration edges")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    raise SystemExit(main())
