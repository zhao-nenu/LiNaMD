from __future__ import annotations

import argparse
import json
import hashlib
from dataclasses import asdict
import re
import shlex
import sys
import warnings
from pathlib import Path
from typing import Any

from pymatgen.io.vasp import Poscar
from pymatgen.core import Element, Structure
from pymatgen.core.periodic_table import DummySpecies
from pymatgen.io.cif import CifParser

from disorder_ordering.composition import source_composition, candidate_composition
from disorder_ordering.cell_plan import CellLimits, plan_md_cell
from disorder_ordering.occupancy import (
    ORDERED_CANDIDATE_MIN_DISTANCE_ANG,
    _has_invalid_short_contact,
    _sample_disordered_via_occupancy_result,
)


def read_text_with_fallback(path: str | Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return Path(path).read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


_CIF_SYMBOL_ALIASES_BY_STEM = {
    "ICSD-140544": {"M": "Al"},
}


_CIF_CELL_REPAIRS_BY_STEM = {
    "ICSD-49835": {
        "_cell_angle_alpha (11)": "_cell_angle_alpha 90.",
        "_cell_angle_gamma 90.": "_cell_angle_gamma 120.",
    },
}


def _sanitize_icsd_cif_text(cif_text: str) -> str:
    """Repair small ICSD syntax issues that make pymatgen drop the structure."""
    lines = cif_text.splitlines()
    repaired: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped == "_citation_doi":
            repaired.append("_citation_doi ?")
            index += 1
            continue

        if (
            stripped == "loop_"
            and index + 1 < len(lines)
            and lines[index + 1].strip().startswith("_atom_site_aniso_")
        ):
            index += 1
            while index < len(lines) and lines[index].strip().startswith("_atom_site_aniso_"):
                index += 1
            while index < len(lines):
                next_stripped = lines[index].strip()
                if (
                    not next_stripped
                    or next_stripped == "loop_"
                    or next_stripped.startswith("_")
                    or next_stripped.startswith("data_")
                    or next_stripped.startswith("#")
                ):
                    break
                index += 1
            continue

        repaired.append(line)
        index += 1
    return "\n".join(repaired)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast CIF disorder ordering for high-throughput MD inputs. "
            "This script does not run 0D analysis, enumlib, or ATAT/mcsqs."
        )
    )
    parser.add_argument(
        "cifs",
        nargs="+",
        help="One or more CIF files to order.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory where ordered POSCAR/VASP files will be written.",
    )
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=8,
        help="Number of deterministic ordered candidates to try and export.",
    )
    parser.add_argument(
        "--first-only",
        action="store_true",
        help="Export only the first valid ordered candidate.",
    )
    parser.add_argument(
        "--summary-jsonl",
        help="Optional JSONL file for per-CIF ordering status.",
    )
    parser.add_argument(
        "--show-cif-warnings",
        action="store_true",
        help="Show pymatgen CIF warnings. Hidden by default to keep batch logs readable.",
    )
    parser.add_argument('--md-min-length', type=float, default=27.0)
    parser.add_argument('--md-max-length', type=float, default=50.0)
    parser.add_argument('--md-max-atoms', type=int, default=5000)
    parser.add_argument('--max-reference-sites', type=int, default=500)
    return parser.parse_args()


def _repair_known_cif_symbol_aliases(cif_path: Path, cif_text: str) -> str:
    """Apply source-specific ICSD placeholder aliases before pymatgen parsing."""
    repaired = cif_text
    for raw_text, replacement in _CIF_CELL_REPAIRS_BY_STEM.get(cif_path.stem, {}).items():
        repaired = repaired.replace(raw_text, replacement)
    for raw_symbol, element_symbol in _CIF_SYMBOL_ALIASES_BY_STEM.get(cif_path.stem, {}).items():
        repaired = re.sub(
            rf"(?<![A-Za-z]){re.escape(raw_symbol)}(?=\d|[+\-]|\b)",
            element_symbol,
            repaired,
        )
    return repaired


def _clean_cif_number(value: str, *, default: float) -> float:
    cleaned = value.strip().strip("'\"")
    if cleaned in {"", ".", "?"}:
        return default
    cleaned = re.sub(r"\([^)]*\)$", "", cleaned)
    try:
        return float(cleaned)
    except ValueError:
        return default


def _split_cif_row(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _cif_element_symbol(raw: str) -> str | None:
    token = raw.strip().strip("'\"")
    if token in {"L", "L1", "L1+"}:
        return None
    if token in {"D", "D1", "D1+"}:
        return "H"
    match = re.match(r"([A-Z][a-z]?)", token)
    if not match:
        raise ValueError(f"Cannot infer element symbol from CIF token {raw!r}")
    symbol = match.group(1)
    Element(symbol)
    return symbol


def _parse_cif_atom_site_target_amounts(cif_path: Path, cif_text: str) -> dict[str, float]:
    """Use the raw CIF atom-site multiplicity/occupancy table as composition target."""
    lines = cif_text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip() != "loop_":
            index += 1
            continue

        index += 1
        headers: list[str] = []
        while index < len(lines) and lines[index].strip().startswith("_"):
            headers.append(lines[index].strip().split()[0])
            index += 1

        if (
            not headers
            or "_atom_site_symmetry_multiplicity" not in headers
            or "_atom_site_occupancy" not in headers
        ):
            while index < len(lines):
                stripped = lines[index].strip()
                if stripped == "loop_" or stripped.startswith("data_"):
                    break
                index += 1
            continue

        symbol_header = (
            "_atom_site_type_symbol"
            if "_atom_site_type_symbol" in headers
            else "_atom_site_label"
        )
        symbol_index = headers.index(symbol_header)
        multiplicity_index = headers.index("_atom_site_symmetry_multiplicity")
        occupancy_index = headers.index("_atom_site_occupancy")
        amounts: dict[str, float] = {}

        while index < len(lines):
            stripped = lines[index].strip()
            if (
                not stripped
                or stripped == "loop_"
                or stripped.startswith("_")
                or stripped.startswith("data_")
                or stripped.startswith("#")
            ):
                break
            tokens = _split_cif_row(stripped)
            index += 1
            if len(tokens) < len(headers):
                continue
            symbol = _cif_element_symbol(tokens[symbol_index])
            if symbol is None:
                continue
            multiplicity = _clean_cif_number(tokens[multiplicity_index], default=1.0)
            occupancy = _clean_cif_number(tokens[occupancy_index], default=1.0)
            amounts[symbol] = amounts.get(symbol, 0.0) + multiplicity * occupancy

        if amounts:
            for symbol, amount in list(amounts.items()):
                nearest_integer = round(amount)
                if amount >= 0.9 and abs(amount - nearest_integer) <= 0.08:
                    amounts[symbol] = float(nearest_integer)
            return amounts

    return {}


def _remove_oxidation_states_preserving_dummy_species(structure: Structure) -> Structure:
    """Drop oxidation states without forcing vacancy placeholders into real elements."""
    cleaned_species: list[dict[Any, float]] = []
    coords: list[Any] = []
    for site in structure:
        species_map: dict[Any, float] = {}
        for species, occupancy in site.species.items():
            if isinstance(species, DummySpecies):
                species_without_oxidation = species
            else:
                species_without_oxidation = Element(getattr(species, "symbol", str(species)))
            species_map[species_without_oxidation] = (
                species_map.get(species_without_oxidation, 0.0) + float(occupancy)
            )
        total_occupancy = sum(species_map.values())
        if total_occupancy > 1.0:
            species_map = {
                species: occupancy / total_occupancy
                for species, occupancy in species_map.items()
            }
        cleaned_species.append(species_map)
        coords.append(site.frac_coords)
    return Structure(
        lattice=structure.lattice,
        species=cleaned_species,
        coords=coords,
        coords_are_cartesian=False,
        site_properties=structure.site_properties,
    )


def _parse_cif_structure(cif_path: Path, *, show_warnings: bool):
    context = warnings.catch_warnings()
    with context:
        if not show_warnings:
            warnings.simplefilter("ignore", UserWarning)
        cif_text = _read_repaired_cif_text(cif_path)
        parser = CifParser.from_str(
            cif_text,
            occupancy_tolerance=1.0,
            site_tolerance=1.0e-4,
        )
        try:
            structures = parser.parse_structures(primitive=False)
        except ValueError as exc:
            if "Invalid CIF file with no structures" not in str(exc):
                raise
            parser = CifParser.from_str(
                cif_text,
                occupancy_tolerance=1.0,
                site_tolerance=1.0e-4,
            )
            structures = parser.parse_structures(primitive=False, check_occu=False)
    if len(structures) != 1:
        raise ValueError(f"Expected exactly one structure, found {len(structures)}")
    return _remove_oxidation_states_preserving_dummy_species(structures[0])


def _read_repaired_cif_text(cif_path: Path) -> str:
    return _repair_known_cif_symbol_aliases(
        cif_path,
        _sanitize_icsd_cif_text(read_text_with_fallback(cif_path)),
    )


def _export_structure(structure: Any, path: Path) -> None:
    if _has_invalid_short_contact(structure, min_distance_ang=ORDERED_CANDIDATE_MIN_DISTANCE_ANG)[0]:
        raise ValueError('Ordered candidate contains a non-H contact below 1 A')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(Poscar(structure, comment="dpa4c-ordering-v1 ordered reference cell").get_str())


def order_one_cif(
    cif_path: str | Path,
    *,
    out_dir: str | Path,
    candidate_pool: int,
    first_only: bool,
    show_warnings: bool,
    limits: CellLimits = CellLimits(),
) -> dict[str, Any]:
    source_cif = Path(cif_path).resolve()
    output_root = Path(out_dir).resolve()
    candidate_pool = max(1, int(candidate_pool))
    if output_root.exists() and (list(output_root.glob(f"{source_cif.stem}*.vasp"))
                                 or (output_root / f"{source_cif.stem}.ordering.json").exists()):
        raise FileExistsError('Existing candidates/ordering receipt; use a new output directory')

    structure = _parse_cif_structure(source_cif, show_warnings=show_warnings)
    target_amounts = _parse_cif_atom_site_target_amounts(
        source_cif,
        _read_repaired_cif_text(source_cif),
    )
    composition_source = source_composition(source_cif, structure, target_amounts)
    input_site_handling = {
        "mode": "preserve_split_sites_global_exclusion",
        "site_count": len(structure),
        "non_h_min_distance_ang": float(ORDERED_CANDIDATE_MIN_DISTANCE_ANG),
    }
    if structure.is_ordered:
        plan = plan_md_cell(structure.lattice.matrix, len(structure), limits)
        if plan is None:
            raise ValueError('Ordered input has no feasible MD cell within search bounds')
        plan.update(schema='dpa4c-ordering-cell-plan-v1', reference_scaling=[1, 1, 1],
                    source_to_reference_matrix=[[1,0,0],[0,1,0],[0,0,1]],
                    source_to_md_matrix=plan['reference_to_md_matrix'], limits=asdict(limits))
        output_path = output_root / f"{source_cif.stem}.candidate_0.vasp"
        composition_check = candidate_composition(structure, composition_source)
        _export_structure(structure, output_path)
        _write_ordering_receipt(source_cif, output_root, plan, [output_path], {"input_site_handling": input_site_handling, "source_composition": composition_source, "candidate_composition": [composition_check]})
        return {
            "source_cif": str(source_cif),
            "status": "ok",
            "input_ordered": True,
            "generation_method": "input_ordered",
            "candidate_count": 1,
            "exported": [str(output_path)],
            "formula": structure.composition.reduced_formula,
            "natoms": len(structure),
            "debug_info": {
                "input_site_handling": input_site_handling,
            },
        }

    result = _sample_disordered_via_occupancy_result(
        structure,
        source_cif=source_cif,
        sample_count=candidate_pool,
        target_amounts=target_amounts or None,
        limits=limits,
    )
    if not result.candidates:
        debug_info = dict(result.debug_info or {})
        debug_info["input_site_handling"] = input_site_handling
        return {
            "source_cif": str(source_cif),
            "status": "error",
            "input_ordered": False,
            "generation_method": result.method,
            "candidate_count": 0,
            "error_message": result.message or "No valid ordered candidate generated",
            "debug_info": debug_info,
        }

    candidates = result.candidates[:1] if first_only else result.candidates[:candidate_pool]
    composition_checks = [candidate_composition(c.structure, composition_source) for c in candidates]
    exported_paths: list[str] = []
    for index, candidate in enumerate(candidates):
        output_path = output_root / f"{source_cif.stem}.candidate_{index}.vasp"
        _export_structure(candidate.structure, output_path)
        exported_paths.append(str(output_path))

    first = candidates[0]
    debug_info = dict(result.debug_info or {})
    debug_info["input_site_handling"] = input_site_handling
    debug_info["source_composition"] = composition_source
    debug_info["candidate_composition"] = composition_checks
    _write_ordering_receipt(source_cif, output_root, debug_info['cell_plan'],
                            [Path(p) for p in exported_paths], debug_info)
    return {
        "source_cif": str(source_cif),
        "status": "ok",
        "input_ordered": False,
        "generation_method": first.generation_method,
        "candidate_count": len(result.candidates),
        "exported_count": len(exported_paths),
        "exported": exported_paths,
        "formula": first.structure.composition.reduced_formula,
        "natoms": len(first.structure),
        "debug_info": debug_info,
    }


def _write_ordering_receipt(source, output_root, plan, candidates, debug_info):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {
        'schema': 'dpa4c-ordering-v1',
        'source_cif': {'filename': str(source), 'sha256': sha(source)},
        'candidates': [{'filename': p.name, 'sha256': sha(p)} for p in candidates],
        'cell_plan': plan,
        'debug_info': debug_info,
        'code_sha256': {str(p.relative_to(Path(__file__).parent)): sha(p) for p in
                        [Path(__file__), *sorted((Path(__file__).parent/'disorder_ordering').glob('*.py'))]},
    }
    with (output_root / f'{source.stem}.ordering.json').open('x') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_jsonl).resolve() if args.summary_jsonl else None
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)

    limits = CellLimits(min_length=args.md_min_length, max_length=args.md_max_length,
                        max_atoms=args.md_max_atoms, max_reference_sites=args.max_reference_sites)
    records: list[dict[str, Any]] = []
    for cif in args.cifs:
        try:
            record = order_one_cif(
                cif,
                out_dir=args.out_dir,
                candidate_pool=args.candidate_pool,
                first_only=args.first_only,
                show_warnings=args.show_cif_warnings,
                limits=limits,
            )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            record = {
                "source_cif": str(Path(cif).resolve()),
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        records.append(record)
        print(json.dumps(record, ensure_ascii=False, separators=(",", ":")))

    if summary_path is not None:
        with summary_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if any(record["status"] != "ok" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
