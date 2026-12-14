"""Fold MD samples into the original mapped crystallographic unit cell."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from pymatgen.core import Lattice, Structure

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from postprocess_md.gpumd_io import read_model_xyz
    from postprocess_md.high_density_dynamics import _locate_mapping, _read_mapping
    from postprocess_md.unit_cell_van_hove import _mapped_source_structure
else:
    from .gpumd_io import read_model_xyz
    from .high_density_dynamics import _locate_mapping, _read_mapping
    from .unit_cell_van_hove import _mapped_source_structure


POSITION_TOLERANCE_ANGSTROM = 1e-4


def _validated_transform(transform, model, source, mapping) -> float:
    transform = np.asarray(transform, dtype=int)
    multiplicity = abs(int(round(np.linalg.det(transform))))
    if not multiplicity or model.atom_count != len(source) * multiplicity:
        raise ValueError("density reference transform has inconsistent atom multiplicity")
    expected_cell = transform @ source.lattice.matrix
    if not np.allclose(model.cell @ model.cell.T, expected_cell @ expected_cell.T, rtol=1e-7, atol=1e-5):
        raise ValueError("initial model lattice does not match the recorded source-cell transform")
    fractional = model.positions @ np.linalg.inv(model.cell) @ transform
    delta = fractional - source.frac_coords[mapping - 1]
    delta -= np.rint(delta)
    error = float(np.max(np.linalg.norm(delta @ source.lattice.matrix, axis=1)))
    if error > POSITION_TOLERANCE_ANGSTROM:
        raise ValueError(f"mapped original-CIF coordinates disagree with initial model ({error:.6g} A)")
    counts = np.bincount(mapping, minlength=len(source) + 1)[1:]
    if not np.all(counts == multiplicity):
        raise ValueError("density reference requires equal complete replicas of every source atom")
    return error


def load_density_reference(run_dir: Path, source_path: Path | None = None) -> dict[str, Any]:
    """Resolve recorded topology and validate every initial MD atom against its source."""
    run_dir = Path(run_dir)
    mapping_path = _locate_mapping(run_dir, "model.xyz.atom_mapping.csv").resolve()
    source_path = _mapped_source_structure(mapping_path, source_path)
    if "_SC_" in source_path.name:
        raise ValueError(f"density source must be the original mapped structure, not an SC file: {source_path}")
    source = Structure.from_file(source_path, primitive=False)
    if not source.is_ordered:
        raise ValueError(f"original density reference has unresolved partial occupancies: {source_path}")
    source_species = [site.specie.symbol for site in source]
    initial_model_path = mapping_path.with_name("model.xyz").resolve()
    model = read_model_xyz(initial_model_path)
    run_model = read_model_xyz(run_dir / "model.xyz")
    if model.species != run_model.species:
        raise ValueError("initial and current model atom species/order differ")
    mapping = _read_mapping(mapping_path, model.species)
    if not np.array_equal(np.unique(mapping), np.arange(1, len(source) + 1)):
        raise ValueError("mapping atom indices do not cover the original source structure")
    if [source_species[index - 1] for index in mapping] != model.species:
        raise ValueError("mapping species/order do not match the original source structure")
    with mapping_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    candidates = []
    replica_fields = ("replica_i", "replica_j", "replica_k")
    if all(field in rows[0] for field in replica_fields):
        replicas = np.asarray([[int(row[field]) for field in replica_fields] for row in rows])
        if np.any(replicas < 0):
            raise ValueError("mapping contains negative replica indices")
        repeats = np.max(replicas, axis=0) + 1
        for path in sorted(source_path.parent.glob("*SC*")):
            if path.suffix.lower() not in {".cif", ".vasp", ".poscar"}:
                continue
            with path.open(encoding="utf-8") as handle:
                match = re.search(r"Transformation\s+Matrix\s*:\s*\[([^]]+)\]", handle.readline(), re.I)
            if match:
                values = [int(value) for value in re.findall(r"[-+]?\d+", match.group(1))]
                if len(values) != 9:
                    raise ValueError(f"invalid recorded transformation matrix: {path}")
                candidates.append((np.diag(repeats) @ np.asarray(values).reshape(3, 3), path))

    valid = {}
    failures = []
    for transform, path in candidates:
        try:
            error = _validated_transform(transform, model, source, mapping)
            valid.setdefault(tuple(transform.ravel()), (transform, path, error))
        except ValueError as exc:
            failures.append(f"{path.name}: {exc}")
    if candidates and not valid:
        raise ValueError("no recorded source-cell transform passes mapping validation: " + "; ".join(failures))
    if not candidates:
        direct = np.rint(model.cell @ np.linalg.inv(source.lattice.matrix)).astype(int)
        try:
            error = _validated_transform(direct, model, source, mapping)
            valid[tuple(direct.ravel())] = (direct, None, error)
        except ValueError:
            # Rotated direct supercells must be constrained by every mapped atom;
            # ambiguous crystallographic rotations are not silently selected.
            for _, _, transform in source.lattice.find_all_mappings(Lattice(model.cell), ltol=1e-7, atol=1e-5, skip_rotation_matrix=True):
                try:
                    error = _validated_transform(transform, model, source, mapping)
                    valid.setdefault(tuple(transform.ravel()), (transform, None, error))
                except ValueError:
                    continue
    if len(valid) != 1:
        raise ValueError(f"cannot uniquely validate original-cell projection ({len(valid)} transforms)")
    transform, transform_path, error = next(iter(valid.values()))
    result = {
        "source_cell": np.asarray(source.lattice.matrix, dtype=float),
        "source_species": source_species,
        "source_fractional": np.asarray(source.frac_coords, dtype=float) % 1.0,
        "supercell_transform": np.asarray(transform, dtype=int),
        "replica_count": abs(int(round(np.linalg.det(transform)))),
        "mapping": mapping,
        "model_species": model.species,
        "mapping_max_error_angstrom": error,
    }
    for label, path in (("source", source_path), ("mapping", mapping_path), ("initial_model", initial_model_path), ("transform", transform_path)):
        result[f"{label}_path"] = str(path) if path else ""
        result[f"{label}_sha256"] = sha256(path.read_bytes()).hexdigest() if path else ""
    return result


def density_arrays(reference: dict[str, Any], positions, cells, species, grid_spacing: float = 0.1) -> dict[str, np.ndarray]:
    """Histogram all samples in source-cell fractional coordinates, conserving counts."""
    species = list(species)
    if species != list(reference["model_species"]):
        raise ValueError("density trajectory species/order do not match validated initial model")
    if len(positions) != len(cells) or not len(positions):
        raise ValueError("density trajectory needs matching nonempty positions and cells")
    if not np.isfinite(grid_spacing) or grid_spacing <= 0:
        raise ValueError("density grid spacing must be positive and finite")
    cell = np.asarray(reference["source_cell"], dtype=float)
    shape = np.maximum(1, np.ceil(np.linalg.norm(cell, axis=1) / grid_spacing).astype(int))
    elements = sorted(set(species))
    groups = [np.flatnonzero(np.asarray(species) == element) for element in elements]
    counts = np.zeros((len(elements), *shape), dtype=np.int64)
    transform = reference["supercell_transform"]
    for frame, frame_cell in zip(positions, cells):
        frame = np.asarray(frame, dtype=float)
        frame_cell = np.asarray(frame_cell, dtype=float)
        if frame.shape != (len(species), 3) or frame_cell.shape != (3, 3) or not np.all(np.isfinite(frame)) or not np.all(np.isfinite(frame_cell)):
            raise ValueError("invalid density trajectory frame dimensions or nonfinite coordinates")
        fractional = (frame @ np.linalg.inv(frame_cell) @ transform) % 1.0
        indices = np.floor(fractional * shape).astype(int) % shape
        for element_index, group in enumerate(groups):
            selected = indices[group]
            np.add.at(counts[element_index], tuple(selected.T), 1)
    frame_count = len(positions)
    atom_counts = np.asarray([len(group) for group in groups], dtype=int)
    totals = counts.sum(axis=(1, 2, 3))
    if not np.array_equal(totals, frame_count * atom_counts):
        raise ValueError("density count conservation failed")
    voxel_volume = abs(float(np.linalg.det(cell))) / int(np.prod(shape))
    origin = 0.5 / shape
    result = {
        "density_grid_cell": cell,
        "density_grid_shape": shape,
        "density_grid_origin_fractional": origin,
        "density_grid_origin_cartesian": origin @ cell,
        "density_grid_sampling": np.asarray("bin_center"),
        "density_voxel_volume_angstrom3": np.asarray(voxel_volume),
        "density_element_species": np.asarray(elements),
        "density_element_counts": counts,
        "density_element_probability": counts / totals[:, None, None, None],
        "density_element_number_per_angstrom3": counts / (frame_count * reference["replica_count"] * voxel_volume),
        "density_element_atom_count_supercell": atom_counts,
        "density_element_atom_count_unit_cell": atom_counts // reference["replica_count"],
        "density_element_frame_count": np.full(len(elements), frame_count, dtype=int),
        "density_number_normalization": np.asarray("per_reference_cell"),
        "density_number_normalization_formula": np.asarray("counts / (frames * source_cell_replicas * voxel_volume_angstrom3)"),
        "density_reference_contract": np.asarray("original-mapped-source-cell-v1"),
        "density_reference_cell": cell,
        "density_reference_species": np.asarray(reference["source_species"]),
        "density_reference_fractional_xyz": reference["source_fractional"],
        "density_reference_cartesian_xyz": reference["source_fractional"] @ cell,
        "density_reference_supercell_transform": np.asarray(transform, dtype=int),
        "density_reference_replica_count": np.asarray(reference["replica_count"]),
        "density_replica_count": np.asarray(reference["replica_count"]),
        "density_reference_structure_path": np.asarray(reference["source_path"]),
        "density_reference_structure_sha256": np.asarray(reference["source_sha256"]),
        "density_reference_mapping_max_error_angstrom": np.asarray(reference["mapping_max_error_angstrom"]),
    }
    for label in ("source", "mapping", "initial_model", "transform"):
        for suffix in ("path", "sha256"):
            result[f"density_reference_{label}_{suffix}"] = np.asarray(reference[f"{label}_{suffix}"])
    return result


def validate_density_arrays(data) -> dict[str, Any]:
    """Validate the source geometry, bin convention, and all density normalizations."""
    required = {
        "density_reference_contract", "density_reference_cell", "density_reference_species",
        "density_reference_fractional_xyz", "density_reference_cartesian_xyz",
        "density_reference_supercell_transform", "density_replica_count",
        "density_grid_cell", "density_grid_shape", "density_grid_sampling",
        "density_grid_origin_fractional", "density_grid_origin_cartesian",
        "density_voxel_volume_angstrom3", "density_element_species", "density_element_counts",
        "density_element_probability", "density_element_number_per_angstrom3",
        "density_element_atom_count_supercell", "density_element_atom_count_unit_cell",
        "density_element_frame_count", "density_number_normalization",
    }
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"density output is missing required fields: {missing}")
    if str(np.asarray(data["density_reference_contract"]).item()) != "original-mapped-source-cell-v1":
        raise ValueError("density reference contract does not identify the original mapped source cell")
    cell = np.asarray(data["density_grid_cell"], dtype=float)
    reference_cell = np.asarray(data["density_reference_cell"], dtype=float)
    if cell.shape != (3, 3) or reference_cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or not np.allclose(cell, reference_cell, rtol=0, atol=1e-12):
        raise ValueError("density grid cell does not equal the original reference cell")
    volume = abs(float(np.linalg.det(cell)))
    if volume <= 0:
        raise ValueError("density reference cell is singular")
    shape = np.asarray(data["density_grid_shape"])
    if shape.shape != (3,) or not np.issubdtype(shape.dtype, np.integer) or np.any(shape <= 0):
        raise ValueError("density grid shape must contain three positive integers")
    source_species = np.asarray(data["density_reference_species"])
    fractional = np.asarray(data["density_reference_fractional_xyz"], dtype=float)
    cartesian = np.asarray(data["density_reference_cartesian_xyz"], dtype=float)
    if source_species.ndim != 1 or not len(source_species) or fractional.shape != (len(source_species), 3) or cartesian.shape != fractional.shape:
        raise ValueError("density reference atom species/coordinate dimensions disagree")
    if not np.all(np.isfinite(fractional)) or np.any(fractional < 0) or np.any(fractional >= 1) or not np.allclose(cartesian, fractional @ cell, rtol=0, atol=1e-10):
        raise ValueError("density reference atom coordinates are inconsistent")
    replica_value = np.asarray(data["density_replica_count"])
    if replica_value.shape != () or not np.issubdtype(replica_value.dtype, np.integer) or int(replica_value) <= 0:
        raise ValueError("density replica count must be a positive integer")
    replicas = int(replica_value)
    transform = np.asarray(data["density_reference_supercell_transform"])
    if transform.shape != (3, 3) or not np.issubdtype(transform.dtype, np.integer) or abs(int(round(np.linalg.det(transform)))) != replicas:
        raise ValueError("density supercell transform disagrees with replica count")
    elements = np.asarray(data["density_element_species"])
    if elements.ndim != 1 or len(set(elements)) != len(elements) or set(elements) != set(source_species):
        raise ValueError("density element species do not cover the original reference atoms")
    element_unit_counts = np.asarray([np.count_nonzero(source_species == element) for element in elements])
    vector_fields = ("density_element_atom_count_supercell", "density_element_atom_count_unit_cell", "density_element_frame_count")
    for field in vector_fields:
        values = np.asarray(data[field])
        if values.shape != elements.shape or not np.issubdtype(values.dtype, np.integer) or np.any(values <= 0):
            raise ValueError(f"invalid integer density metadata: {field}")
    unit_counts = np.asarray(data["density_element_atom_count_unit_cell"])
    super_counts = np.asarray(data["density_element_atom_count_supercell"])
    frames = np.asarray(data["density_element_frame_count"])
    if not np.array_equal(unit_counts, element_unit_counts) or not np.array_equal(super_counts, unit_counts * replicas):
        raise ValueError("density element atom counts disagree with original-cell multiplicity")
    if not np.all(frames == frames[0]):
        raise ValueError("density element frame counts disagree")
    counts = np.asarray(data["density_element_counts"])
    if counts.shape != (len(elements), *shape) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("density counts must be nonnegative integers on the recorded grid")
    totals = counts.sum(axis=(1, 2, 3))
    if not np.array_equal(totals, frames * super_counts):
        raise ValueError("density counts do not conserve frame-by-atom samples")
    voxel = float(np.asarray(data["density_voxel_volume_angstrom3"]).item())
    if not np.isclose(voxel, volume / int(np.prod(shape)), rtol=1e-12, atol=0):
        raise ValueError("density voxel volume disagrees with original reference lattice")
    probability = np.asarray(data["density_element_probability"], dtype=float)
    if probability.shape != counts.shape or not np.allclose(probability, counts / totals[:, None, None, None], rtol=1e-12, atol=1e-15) or not np.allclose(probability.sum(axis=(1, 2, 3)), 1, rtol=1e-12, atol=1e-12):
        raise ValueError("density probability does not match normalized counts")
    number_density = np.asarray(data["density_element_number_per_angstrom3"], dtype=float)
    if number_density.shape != counts.shape or not np.allclose(number_density, counts / (frames[:, None, None, None] * replicas * voxel), rtol=1e-12, atol=1e-15) or not np.allclose(number_density.sum(axis=(1, 2, 3)) * voxel, unit_counts, rtol=1e-12, atol=1e-12):
        raise ValueError("density number density does not integrate to original-cell atom counts")
    if str(np.asarray(data["density_grid_sampling"]).item()) != "bin_center" or str(np.asarray(data["density_number_normalization"]).item()) != "per_reference_cell":
        raise ValueError("density sampling or number normalization contract is invalid")
    origin = np.asarray(data["density_grid_origin_fractional"], dtype=float)
    cartesian_origin = np.asarray(data["density_grid_origin_cartesian"], dtype=float)
    if origin.shape != (3,) or cartesian_origin.shape != (3,) or not np.allclose(origin, 0.5 / shape, rtol=0, atol=1e-12) or not np.allclose(cartesian_origin, origin @ cell, rtol=0, atol=1e-12):
        raise ValueError("density grid origin is inconsistent with bin-center sampling")
    return {
        "status": "passed",
        "reference_contract": "original-mapped-source-cell-v1",
        "source_atom_count": len(source_species),
        "replica_count": replicas,
        "frame_count": int(frames[0]),
        "element_species": elements.tolist(),
        "element_sample_counts": totals.tolist(),
        "grid_shape": shape.tolist(),
        "number_density_integrals": (number_density.sum(axis=(1, 2, 3)) * voxel).tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and print the original mapped density reference structure.")
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    reference = load_density_reference(args.run_dir)
    print(reference["source_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
