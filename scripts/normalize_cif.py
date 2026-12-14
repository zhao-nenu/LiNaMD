#!/path/to/linamd/.venv/bin/python
"""Validate an ordered CIF and write one canonical P1 representation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifParser, CifWriter


SITE_TOLERANCES = (1e-6, 1e-5, 1e-4, 2e-4, 5e-4, 1e-3)
MAX_CELL_VOLUME_RELATIVE_ERROR = 0.05
MIN_VOLUME_PER_ATOM_A3 = 3.0
MAX_DENSITY_G_CM3 = 30.0
MIN_PAIR_DISTANCE_A = 0.2
NUMBER_RE = re.compile(r"^[\s'\"]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)")


class StructureContractError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cif_number(value: object, field: str) -> float:
    match = NUMBER_RE.match(str(value))
    if not match:
        raise StructureContractError(f"missing or non-numeric CIF field {field}: {value!r}")
    return float(match.group(1))


def _composition_dict(composition: Composition) -> dict[str, float]:
    return {
        element.symbol: float(amount)
        for element, amount in composition.element_composition.items()
    }


def _compositions_match(left: Composition, right: Composition) -> bool:
    left_values = _composition_dict(left)
    right_values = _composition_dict(right)
    elements = set(left_values) | set(right_values)
    return all(abs(left_values.get(el, 0.0) - right_values.get(el, 0.0)) <= 1e-6 for el in elements)


def _cell_volume(block: dict[str, object]) -> float:
    a = _cif_number(block.get("_cell_length_a"), "_cell_length_a")
    b = _cif_number(block.get("_cell_length_b"), "_cell_length_b")
    c = _cif_number(block.get("_cell_length_c"), "_cell_length_c")
    alpha = math.radians(_cif_number(block.get("_cell_angle_alpha"), "_cell_angle_alpha"))
    beta = math.radians(_cif_number(block.get("_cell_angle_beta"), "_cell_angle_beta"))
    gamma = math.radians(_cif_number(block.get("_cell_angle_gamma"), "_cell_angle_gamma"))
    factor = (
        1
        + 2 * math.cos(alpha) * math.cos(beta) * math.cos(gamma)
        - math.cos(alpha) ** 2
        - math.cos(beta) ** 2
        - math.cos(gamma) ** 2
    )
    if factor <= 0:
        raise StructureContractError("CIF lattice parameters do not define a positive cell volume")
    return a * b * c * math.sqrt(factor)


def _minimum_pair_distance(structure) -> float:
    if len(structure) < 2:
        return math.inf
    distances = np.asarray(structure.distance_matrix, dtype=float)
    np.fill_diagonal(distances, math.inf)
    return float(np.min(distances))


def _load_block(path: Path) -> dict[str, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blocks = CifParser(path).as_dict()
    if len(blocks) != 1:
        raise StructureContractError(f"expected one CIF data block, found {len(blocks)}")
    return next(iter(blocks.values()))


def _expected_composition(block: dict[str, object]) -> tuple[Composition, float]:
    formula = block.get("_chemical_formula_sum")
    if not formula:
        raise StructureContractError("missing CIF field _chemical_formula_sum")
    z = _cif_number(block.get("_cell_formula_units_Z"), "_cell_formula_units_Z")
    if z <= 0:
        raise StructureContractError("_cell_formula_units_Z must be positive")
    try:
        composition = Composition(str(formula).strip(" '\"")).element_composition * z
    except Exception as exc:
        raise StructureContractError(f"invalid _chemical_formula_sum: {formula!r}") from exc
    return composition, z


def _parse_candidate(path: Path, site_tolerance: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structures = CifParser(path, site_tolerance=site_tolerance).parse_structures(
            primitive=False
        )
    if len(structures) != 1:
        raise StructureContractError(
            f"site_tolerance={site_tolerance:g} produced {len(structures)} structures"
        )
    return structures[0]


def _select_structure(path: Path, expected: Composition):
    attempts = []
    selected = None
    for tolerance in SITE_TOLERANCES:
        try:
            structure = _parse_candidate(path, tolerance)
            composition = structure.composition.element_composition
            attempts.append(
                {
                    "site_tolerance": tolerance,
                    "atom_count": len(structure),
                    "composition": _composition_dict(composition),
                    "matches_formula_times_z": _compositions_match(composition, expected),
                }
            )
            if selected is None and _compositions_match(composition, expected):
                selected = (structure, tolerance)
        except Exception as exc:
            attempts.append({"site_tolerance": tolerance, "error": str(exc)})
    if selected is None:
        raise StructureContractError(
            "no allowed site_tolerance produced the composition declared by "
            "_chemical_formula_sum x _cell_formula_units_Z"
        )
    return *selected, attempts


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def normalize_cif(source: Path, output: Path, report_path: Path) -> dict[str, object]:
    source = source.resolve()
    block = _load_block(source)
    expected, z = _expected_composition(block)

    calculated_volume = _cell_volume(block)
    declared_volume = _cif_number(block.get("_cell_volume"), "_cell_volume")
    volume_error = abs(calculated_volume - declared_volume) / declared_volume
    if volume_error > MAX_CELL_VOLUME_RELATIVE_ERROR:
        raise StructureContractError(
            f"cell volume mismatch: lattice={calculated_volume:.6f} A^3, "
            f"declared={declared_volume:.6f} A^3, relative_error={volume_error:.3%}"
        )

    structure, selected_tolerance, attempts = _select_structure(source, expected)
    if not structure.is_ordered:
        raise StructureContractError("ordered workflow received a partial-occupancy structure")

    volume_per_atom = float(structure.volume / len(structure))
    density = float(structure.density)
    minimum_distance = _minimum_pair_distance(structure)
    if volume_per_atom < MIN_VOLUME_PER_ATOM_A3:
        raise StructureContractError(
            f"volume per atom {volume_per_atom:.6f} A^3 is below "
            f"{MIN_VOLUME_PER_ATOM_A3:.1f} A^3"
        )
    if density > MAX_DENSITY_G_CM3:
        raise StructureContractError(
            f"density {density:.6f} g/cm^3 exceeds {MAX_DENSITY_G_CM3:.1f} g/cm^3"
        )
    if minimum_distance < MIN_PAIR_DISTANCE_A:
        raise StructureContractError(
            f"minimum periodic pair distance {minimum_distance:.6f} A is below "
            f"{MIN_PAIR_DISTANCE_A:.1f} A"
        )

    # Expanded CIF labels repeat across symmetry-generated sites. Rebuild the
    # P1 structure so CifWriter emits unique labels without changing species,
    # coordinates, or their order.
    structure = Structure(
        structure.lattice,
        [site.species for site in structure],
        structure.frac_coords,
    )
    cif_text = str(CifWriter(structure, symprec=None, significant_figures=10))
    _write_atomic(output, cif_text)

    round_trip = []
    for tolerance in SITE_TOLERANCES:
        parsed = _parse_candidate(output, tolerance)
        if len(parsed) != len(structure) or not _compositions_match(
            parsed.composition.element_composition, expected
        ):
            output.unlink(missing_ok=True)
            raise StructureContractError(
                f"normalized P1 CIF is not stable at site_tolerance={tolerance:g}"
            )
        round_trip.append({"site_tolerance": tolerance, "atom_count": len(parsed)})

    report = {
        "schema": "dpa4c-ordered-structure-contract-v1",
        "source": {"path": str(source), "sha256": _sha256(source)},
        "normalized": {"path": str(output.resolve()), "sha256": _sha256(output)},
        "formula_units_z": z,
        "expected_composition": _composition_dict(expected),
        "normalized_composition": _composition_dict(structure.composition),
        "atom_count": len(structure),
        "selected_site_tolerance": selected_tolerance,
        "cell": {
            "calculated_volume_A3": calculated_volume,
            "declared_volume_A3": declared_volume,
            "relative_error": volume_error,
            "volume_per_atom_A3": volume_per_atom,
            "density_g_cm3": density,
            "minimum_pair_distance_A": minimum_distance,
        },
        "limits": {
            "max_cell_volume_relative_error": MAX_CELL_VOLUME_RELATIVE_ERROR,
            "min_volume_per_atom_A3": MIN_VOLUME_PER_ATOM_A3,
            "max_density_g_cm3": MAX_DENSITY_G_CM3,
            "min_pair_distance_A": MIN_PAIR_DISTANCE_A,
            "allowed_site_tolerances": list(SITE_TOLERANCES),
        },
        "source_parse_attempts": attempts,
        "normalized_round_trip": round_trip,
    }
    _write_atomic(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report_path = args.report or args.output.with_suffix(".structure_contract.json")
    try:
        report = normalize_cif(args.source, args.output, report_path)
    except (OSError, StructureContractError, ValueError) as exc:
        print(f"ERROR: CIF structure contract rejected {args.source}: {exc}", file=sys.stderr)
        return 2
    print(
        f"OK normalized CIF: atoms={report['atom_count']} "
        f"site_tolerance={report['selected_site_tolerance']:g} output={args.output}"
    )
    print(f"OK structure contract: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
