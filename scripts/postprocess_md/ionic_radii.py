from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
import argparse
import json
import warnings

import numpy as np


RADIUS_MODEL = "shannon1976_os_cn_v1"
RADIUS_TABLE_VERSION = "Shannon1976"
MOBILE_RADII_ANGSTROM = {"Li": 0.76, "Na": 1.02}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve Shannon ionic radii from a complete reference structure.")
    parser.add_argument("--reference-structure", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    payload = resolve_ionic_radii(args.reference_structure)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"radius_resolution_status": payload["radius_resolution_status"]}, indent=2))
    return 0


def mobile_radius(species: list[str]) -> tuple[float | None, str]:
    unique = sorted(set(species))
    if len(unique) != 1:
        return None, "unsupported_mobile_species"
    radius = MOBILE_RADII_ANGSTROM.get(unique[0])
    if radius is None:
        return None, "missing_mobile_shannon_radius"
    return radius, "resolved"


def resolve_ionic_radii(reference_structure: str | Path) -> dict[str, Any]:
    """Resolve per-element median Shannon radii from oxidation state and CN."""
    try:
        from pymatgen.analysis.bond_valence import BVAnalyzer
        from pymatgen.analysis.local_env import CrystalNN
        from pymatgen.core import Structure
    except ImportError as exc:
        raise RuntimeError("pymatgen is required for Shannon radius resolution") from exc

    path = Path(reference_structure)
    structure = Structure.from_file(path)
    elements = sorted({element.symbol for element in structure.composition.elements})
    try:
        decorated = _decorate_oxidation_states(structure, BVAnalyzer)
    except Exception as exc:
        missing = {
            element: _missing_element_record(element, "oxidation_state_failed", str(exc))
            for element in elements
        }
        return _resolution_payload(path, missing, "oxidation_state_failed")

    site_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cnn = CrystalNN(weighted_cn=False, cation_anion=True)
    for site_index, site in enumerate(decorated):
        if not site.is_ordered:
            for element in site.species.elements:
                site_records[element.symbol].append(
                    _missing_site_record(site_index, element.symbol, "disordered_site")
                )
            continue

        specie = site.specie
        symbol = specie.symbol
        oxidation_state = float(specie.oxi_state)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coordination = int(round(float(cnn.get_cn(decorated, site_index, use_weights=False))))
        except Exception as exc:
            record = _missing_site_record(site_index, symbol, "coordination_failed")
            record.update({"oxidation_state": oxidation_state, "detail": str(exc)})
            site_records[symbol].append(record)
            continue

        radii = _lookup_shannon_radii(specie, coordination)
        if not radii:
            site_records[symbol].append(
                {
                    "site_index": site_index,
                    "element": symbol,
                    "oxidation_state": oxidation_state,
                    "coordination": coordination,
                    "radius_angstrom": None,
                    "source": RADIUS_TABLE_VERSION,
                    "status": "missing_shannon_radius",
                }
            )
            continue
        site_records[symbol].append(
            {
                "site_index": site_index,
                "element": symbol,
                "oxidation_state": oxidation_state,
                "coordination": coordination,
                "radius_angstrom": float(np.median(radii)),
                "source": RADIUS_TABLE_VERSION,
                "status": "resolved" if len(radii) == 1 else "ambiguous_spin_radius",
                "available_spin_radii_angstrom": radii if len(radii) > 1 else None,
            }
        )

    element_records = {
        element: _aggregate_element_records(element, site_records.get(element, []))
        for element in elements
    }
    statuses = {record["status"] for record in element_records.values()}
    if any(status.startswith("missing") or status.endswith("failed") or status == "disordered_site" for status in statuses):
        overall_status = "missing_radius"
    elif "ambiguous_radius" in statuses:
        overall_status = "ambiguous_radius"
    else:
        overall_status = "resolved"
    payload = _resolution_payload(path, element_records, overall_status)
    payload["sites"] = [record for element in elements for record in site_records.get(element, [])]
    return payload


def _decorate_oxidation_states(structure: Any, analyzer_type: Any) -> Any:
    if structure.is_ordered and all(getattr(site.specie, "oxi_state", None) is not None for site in structure):
        return structure
    return analyzer_type().get_oxi_state_decorated_structure(structure)


def _lookup_shannon_radii(specie: Any, coordination: int) -> list[float]:
    oxidation_key = str(int(float(specie.oxi_state)))
    coordination_key = _to_roman(coordination)
    try:
        spin_records = specie.element.data["Shannon radii"][oxidation_key][coordination_key]
    except (KeyError, TypeError, ValueError):
        return []
    return sorted(float(record["ionic_radius"]) for record in spin_records.values())


def _aggregate_element_records(element: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [record for record in records if record.get("radius_angstrom") is not None]
    invalid = [record for record in records if record.get("radius_angstrom") is None]
    if invalid:
        status = str(invalid[0]["status"])
        result = _missing_element_record(element, status)
        result["site_count"] = len(records)
        result["missing_site_count"] = len(invalid)
        return result
    if not valid:
        return _missing_element_record(element, "missing_structure_sites")

    radii = [float(record["radius_angstrom"]) for record in valid]
    oxidation_states = sorted({float(record["oxidation_state"]) for record in valid})
    coordinations = sorted({int(record["coordination"]) for record in valid})
    radius_span = max(radii) - min(radii)
    has_spin_ambiguity = any(record["status"] == "ambiguous_spin_radius" for record in valid)
    ambiguous = radius_span > 0.15 or len(oxidation_states) > 1 or has_spin_ambiguity
    return {
        "element": element,
        "oxidation_state": oxidation_states[0] if len(oxidation_states) == 1 else oxidation_states,
        "coordination": coordinations[0] if len(coordinations) == 1 else coordinations,
        "radius_angstrom": float(np.median(radii)),
        "radius_span_angstrom": float(radius_span),
        "source": RADIUS_TABLE_VERSION,
        "status": "ambiguous_radius" if ambiguous else "resolved",
        "site_count": len(records),
    }


def _missing_site_record(site_index: int, element: str, status: str) -> dict[str, Any]:
    return {
        "site_index": site_index,
        "element": element,
        "oxidation_state": None,
        "coordination": None,
        "radius_angstrom": None,
        "source": RADIUS_TABLE_VERSION,
        "status": status,
    }


def _missing_element_record(element: str, status: str, detail: str | None = None) -> dict[str, Any]:
    return {
        "element": element,
        "oxidation_state": None,
        "coordination": None,
        "radius_angstrom": None,
        "radius_span_angstrom": None,
        "source": RADIUS_TABLE_VERSION,
        "status": status,
        "detail": detail,
    }


def _resolution_payload(path: Path, elements: dict[str, Any], status: str) -> dict[str, Any]:
    return {
        "schema_version": "ionic-radii-resolution-v1",
        "radius_model": RADIUS_MODEL,
        "radius_table_version": RADIUS_TABLE_VERSION,
        "reference_structure": str(path),
        "radius_resolution_status": status,
        "elements": elements,
    }


def _to_roman(value: int) -> str:
    if value <= 0 or value > 20:
        return str(value)
    numerals = ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
    result = []
    remainder = value
    for number, numeral in numerals:
        while remainder >= number:
            result.append(numeral)
            remainder -= number
    return "".join(result)


if __name__ == "__main__":
    raise SystemExit(main())
