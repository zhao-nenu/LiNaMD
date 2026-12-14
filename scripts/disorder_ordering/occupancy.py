"""Localized upstream occupancy sampler; see UPSTREAM.json for provenance.

Only the fast occupancy-sampling dependency chain is retained. No ASE, enumlib,
ATAT executable, 0D analysis or upstream import is required.
"""
from __future__ import annotations
import math
import random
import zlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
import numpy as np
from pymatgen.core import Structure
from pymatgen.core.periodic_table import DummySpecies
from .cell_plan import CellLimits, reference_cell_plans, plan_md_cell, plan_key

@dataclass(frozen=True)
class OrderedStructureCandidate:
    candidate_index: int
    structure: Structure
    generation_method: str
    weight: float
    metadata: dict[str, Any]

DISORDER_TOLERANCE = 1.0e-6
MAX_SAMPLING_ATTEMPTS_FACTOR = 10
ORDERED_CANDIDATE_MIN_DISTANCE_ANG = 1.0
MOBILE_ION_SPECIES = frozenset({"Li", "Na", "K", "Rb", "Cs", "Ag", "Cu"})
ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE = 0.1

@dataclass(frozen=True)
class CandidateGenerationResult:
    """Structured outcome for one ordered-candidate generation attempt."""

    method: str
    candidates: list[Any]
    status: str
    message: str | None = None
    debug_info: dict[str, Any] | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "candidate_count": len(self.candidates),
            "message": self.message,
            "debug_info": self.debug_info,
        }

def _candidate_seed(source_cif: str | Path, index: int) -> int:
    """Build a deterministic seed per material and candidate slot."""
    payload = f"{Path(source_cif).resolve()}::{index}".encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF

def _normalize_weights(candidates: list[OrderedStructureCandidate]) -> list[OrderedStructureCandidate]:
    """Normalize candidate weights to sum to one."""
    if not candidates:
        return []

    total = sum(candidate.weight for candidate in candidates)
    if total <= 0.0:
        uniform_weight = 1.0 / len(candidates)
        return [
            OrderedStructureCandidate(
                candidate_index=candidate.candidate_index,
                structure=candidate.structure,
                generation_method=candidate.generation_method,
                weight=uniform_weight,
                metadata=candidate.metadata,
            )
            for candidate in candidates
        ]

    return [
        OrderedStructureCandidate(
            candidate_index=candidate.candidate_index,
            structure=candidate.structure,
            generation_method=candidate.generation_method,
            weight=candidate.weight / total,
            metadata=candidate.metadata,
        )
        for candidate in candidates
    ]

def _result_status_for_candidates(candidates: list[Any]) -> str:
    """Convert a candidate list into a stable generation status."""
    return "success" if candidates else "empty"

def _ordered_structure_fingerprint(structure: Structure) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Build a deterministic fingerprint so duplicate candidates can be removed."""
    return tuple(
        (
            site.species_string,
            tuple(round(float(value), 8) for value in site.frac_coords),
        )
        for site in structure
    )

def _dedupe_candidates(
    candidates: list[OrderedStructureCandidate],
) -> list[OrderedStructureCandidate]:
    """Drop duplicate ordered candidates while preserving order."""
    seen: set[tuple[tuple[str, tuple[float, float, float]], ...]] = set()
    unique: list[OrderedStructureCandidate] = []
    for candidate in candidates:
        fingerprint = _ordered_structure_fingerprint(candidate.structure)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(candidate)
    return unique

def _has_invalid_short_contact(
    structure: Structure,
    *,
    min_distance_ang: float,
) -> tuple[bool, float]:
    """Check short contacts while allowing normal X-H covalent distances."""
    if len(structure) <= 1:
        return False, float("inf")

    distances = structure.distance_matrix
    minimum_distance = float("inf")
    for left in range(len(structure)):
        left_symbol = _species_symbol(structure[left].specie)
        for right in range(left + 1, len(structure)):
            right_symbol = _species_symbol(structure[right].specie)
            distance = float(distances[left, right])
            minimum_distance = min(minimum_distance, distance)
            if "H" in {left_symbol, right_symbol}:
                continue
            if distance < min_distance_ang:
                return True, minimum_distance
    return False, minimum_distance

def _filter_candidates_by_min_distance(
    candidates: list[OrderedStructureCandidate],
    *,
    min_distance_ang: float = ORDERED_CANDIDATE_MIN_DISTANCE_ANG,
) -> tuple[list[OrderedStructureCandidate], dict[str, Any]]:
    """Drop ordered candidates that contain atoms closer than the allowed floor."""
    accepted: list[OrderedStructureCandidate] = []
    rejected: list[dict[str, Any]] = []

    for candidate in candidates:
        has_invalid_contact, minimum_distance = _has_invalid_short_contact(
            candidate.structure,
            min_distance_ang=min_distance_ang,
        )
        if not has_invalid_contact:
            accepted.append(candidate)
            continue
        rejected.append(
            {
                "candidate_index": candidate.candidate_index,
                "generation_method": candidate.generation_method,
                "minimum_distance_ang": minimum_distance,
            }
        )

    return _normalize_weights(accepted), {
        "min_distance_ang": float(min_distance_ang),
        "candidate_count_before_filtering": len(candidates),
        "candidate_count_after_filtering": len(accepted),
        "rejected_candidates": rejected,
    }

def _elemental_composition_amounts(structure: Structure) -> dict[str, float]:
    """Return non-dummy elemental amounts, preserving fractional occupancies."""
    amounts: dict[str, float] = {}
    for site in structure:
        for species, occupancy in site.species.items():
            if isinstance(species, DummySpecies):
                continue
            symbol = _species_symbol(species)
            amounts[symbol] = amounts.get(symbol, 0.0) + float(occupancy)
    return amounts

def _composition_ratio_errors(
    candidate_amounts: dict[str, float],
    target_amounts: dict[str, float],
) -> dict[str, Any]:
    """Compare ordered integer counts against the fractional target amounts."""
    target_total = sum(
        amount for amount in target_amounts.values()
        if amount > DISORDER_TOLERANCE
    )
    candidate_total = sum(
        amount for amount in candidate_amounts.values()
        if amount > DISORDER_TOLERANCE
    )
    target_symbols = {
        symbol for symbol, amount in target_amounts.items()
        if amount > DISORDER_TOLERANCE
    }
    candidate_symbols = {
        symbol for symbol, amount in candidate_amounts.items()
        if amount > DISORDER_TOLERANCE
    }
    missing_symbols = sorted(target_symbols - candidate_symbols)
    extra_symbols = sorted(candidate_symbols - target_symbols)

    element_errors: dict[str, dict[str, float]] = {}
    max_relative_error = 0.0
    for symbol in sorted(target_symbols & candidate_symbols):
        target_fraction = float(target_amounts[symbol]) / target_total
        candidate_fraction = float(candidate_amounts[symbol]) / candidate_total
        relative_error = abs(candidate_fraction - target_fraction) / target_fraction
        max_relative_error = max(max_relative_error, relative_error)
        element_errors[symbol] = {
            "target": float(target_amounts[symbol]),
            "candidate": float(candidate_amounts[symbol]),
            "target_fraction": target_fraction,
            "candidate_fraction": candidate_fraction,
            "relative_error": relative_error,
        }

    return {
        "missing_symbols": missing_symbols,
        "extra_symbols": extra_symbols,
        "element_errors": element_errors,
        "max_relative_error": max_relative_error,
    }

def _filter_candidates_by_composition(
    candidates: list[OrderedStructureCandidate],
    *,
    target_amounts: dict[str, float],
    relative_tolerance: float,
) -> tuple[list[OrderedStructureCandidate], dict[str, Any]]:
    """Drop candidates that lose elements or drift from the target composition."""
    accepted: list[OrderedStructureCandidate] = []
    rejected: list[dict[str, Any]] = []

    for candidate in candidates:
        candidate_amounts = _elemental_composition_amounts(candidate.structure)
        errors = _composition_ratio_errors(candidate_amounts, target_amounts)
        if (
            not errors["missing_symbols"]
            and not errors["extra_symbols"]
            and errors["max_relative_error"] <= relative_tolerance + DISORDER_TOLERANCE
        ):
            accepted.append(candidate)
            continue
        rejected.append(
            {
                "candidate_index": candidate.candidate_index,
                "generation_method": candidate.generation_method,
                "candidate_amounts": candidate_amounts,
                **errors,
            }
        )

    return _normalize_weights(accepted), {
        "relative_tolerance": float(relative_tolerance),
        "target_amounts": target_amounts,
        "candidate_count_before_filtering": len(candidates),
        "candidate_count_after_filtering": len(accepted),
        "rejected_candidates": rejected[:20],
        "rejected_candidate_count": len(rejected),
    }

FRAMEWORK_OCCUPANCY_SNAP_TOLERANCE = 5.0e-3

FRAMEWORK_OCCUPANCY_SNAP_MAX_DENOMINATOR = 16

COMMON_FORMAL_CHARGES = {
    "Li": 1,
    "Na": 1,
    "K": 1,
    "Rb": 1,
    "Cs": 1,
    "Ag": 1,
    "Cu": 1,
    "Be": 2,
    "Mg": 2,
    "Ca": 2,
    "Sr": 2,
    "Ba": 2,
    "Al": 3,
    "Ga": 3,
    "In": 3,
    "Sc": 3,
    "Y": 3,
    "La": 3,
    "Ce": 3,
    "Pr": 3,
    "Nd": 3,
    "Sm": 3,
    "Eu": 3,
    "Gd": 3,
    "Tb": 3,
    "Dy": 3,
    "Ho": 3,
    "Er": 3,
    "Tm": 3,
    "Yb": 3,
    "Lu": 3,
    "Ti": 4,
    "Zr": 4,
    "Hf": 4,
    "Si": 4,
    "Ge": 4,
    "Sn": 4,
    "P": 5,
    "V": 5,
    "Nb": 5,
    "Ta": 5,
    "O": -2,
    "S": -2,
    "Se": -2,
    "Te": -2,
    "F": -1,
    "Cl": -1,
    "Br": -1,
    "I": -1,
    "N": -3,
}

def _species_symbol(species: Any) -> str:
    """Return an element-like symbol for pymatgen Species/Element objects."""
    return str(getattr(species, "symbol", str(species)))

def _clean_occupancy(value: float) -> float:
    """Keep ATAT occupancy text stable instead of leaking binary float noise."""
    cleaned = round(float(value), 10)
    if abs(cleaned) <= DISORDER_TOLERANCE:
        return 0.0
    if abs(cleaned - 1.0) <= DISORDER_TOLERANCE:
        return 1.0
    return cleaned

def _snap_fractional_occupancy(value: float) -> tuple[float, dict[str, Any] | None]:
    """Snap a fractional occupancy to a low-denominator rational when it is clearly a refinement artifact."""
    raw = float(value)
    if raw <= DISORDER_TOLERANCE:
        return 0.0, None
    if raw >= 1.0 - DISORDER_TOLERANCE:
        return 1.0, None

    fraction = Fraction(f"{raw:.8f}").limit_denominator(FRAMEWORK_OCCUPANCY_SNAP_MAX_DENOMINATOR)
    snapped = float(fraction)
    if abs(snapped - raw) <= FRAMEWORK_OCCUPANCY_SNAP_TOLERANCE:
        return _clean_occupancy(snapped), {
            "raw": raw,
            "snapped": float(snapped),
            "fraction": str(fraction),
            "delta": abs(snapped - raw),
        }
    return _clean_occupancy(raw), None

def _mobile_vacancy_site_payload(
    site: Any,
    *,
    vacancy_species: DummySpecies | None = None,
) -> tuple[str, Any, float] | None:
    """Return the mobile species and occupancy for one mobile-ion/vacancy site."""
    non_vacancy_items = [
        (species, float(occupancy))
        for species, occupancy in site.species.items()
        if vacancy_species is None or str(species) != str(vacancy_species)
    ]
    if len(non_vacancy_items) != 1:
        return None

    species_obj, occupancy = non_vacancy_items[0]
    species_symbol = _species_symbol(species_obj)
    if species_symbol not in MOBILE_ION_SPECIES:
        return None
    if occupancy >= 1.0 - DISORDER_TOLERANCE:
        return None
    return species_symbol, species_obj, occupancy

def _mobile_ion_neutral_count_target(
    structure: Structure,
    *,
    mobile_species: str,
    site_indices: list[int],
) -> tuple[float | None, dict[str, Any]]:
    """Infer a near-integer mobile-ion count from simple charge neutrality."""
    current_mobile_count = 0.0
    framework_charge = 0.0
    unknown_species: set[str] = set()
    mobile_charge = COMMON_FORMAL_CHARGES.get(mobile_species)

    if mobile_charge is None or mobile_charge == 0:
        return None, {
            "mobile_species": mobile_species,
            "reason": "unknown_mobile_valence",
        }

    site_index_set = set(site_indices)
    for site_index, site in enumerate(structure):
        for species, occupancy in site.species.items():
            if isinstance(species, DummySpecies):
                continue
            species_symbol = _species_symbol(species)
            amount = float(occupancy)
            if site_index in site_index_set and species_symbol == mobile_species:
                current_mobile_count += amount
                continue
            charge = COMMON_FORMAL_CHARGES.get(species_symbol)
            if charge is None:
                unknown_species.add(species_symbol)
                continue
            framework_charge += charge * amount

    if unknown_species:
        return None, {
            "mobile_species": mobile_species,
            "reason": "unknown_framework_valence",
            "unknown_species": sorted(unknown_species),
            "current_mobile_count": current_mobile_count,
        }

    neutral_target = -framework_charge / float(mobile_charge)
    rounded_target = round(neutral_target)
    if rounded_target < 0:
        return None, {
            "mobile_species": mobile_species,
            "reason": "negative_neutral_target",
            "framework_charge": framework_charge,
            "current_mobile_count": current_mobile_count,
            "neutral_target": neutral_target,
        }
    if rounded_target > len(site_indices):
        return None, {
            "mobile_species": mobile_species,
            "reason": "neutral_target_exceeds_site_count",
            "framework_charge": framework_charge,
            "current_mobile_count": current_mobile_count,
            "neutral_target": neutral_target,
            "site_count": len(site_indices),
        }

    target_delta = abs(current_mobile_count - rounded_target)
    neutral_delta = abs(neutral_target - rounded_target)
    if target_delta > ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE:
        return None, {
            "mobile_species": mobile_species,
            "reason": "target_not_near_refined_count",
            "framework_charge": framework_charge,
            "current_mobile_count": current_mobile_count,
            "neutral_target": neutral_target,
            "rounded_target": rounded_target,
            "target_delta": target_delta,
            "tolerance": ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE,
        }

    return float(rounded_target), {
        "mobile_species": mobile_species,
        "reason": "charge_neutrality",
        "framework_charge": framework_charge,
        "mobile_charge": mobile_charge,
        "current_mobile_count": current_mobile_count,
        "neutral_target": neutral_target,
        "rounded_target": rounded_target,
        "target_delta": target_delta,
        "neutral_delta": neutral_delta,
        "tolerance": ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE,
    }

def _denoise_mobile_ion_occupancies(
    structure: Structure,
    *,
    vacancy_species: DummySpecies | None = None,
) -> tuple[Structure, dict[str, Any]]:
    """Snap obvious mobile-ion refinement noise before integer ordering."""
    denoised = structure.copy()
    mobile_site_groups: dict[str, list[int]] = {}
    mobile_species_objects: dict[str, Any] = {}

    for index, site in enumerate(denoised):
        if site.is_ordered:
            continue
        payload = _mobile_vacancy_site_payload(site, vacancy_species=vacancy_species)
        if payload is None:
            continue
        mobile_species, species_obj, _ = payload
        mobile_site_groups.setdefault(mobile_species, []).append(index)
        mobile_species_objects.setdefault(mobile_species, species_obj)

    group_debug: list[dict[str, Any]] = []
    for mobile_species, site_indices in mobile_site_groups.items():
        if len(site_indices) <= 1:
            continue
        target_count, target_debug = _mobile_ion_neutral_count_target(
            denoised,
            mobile_species=mobile_species,
            site_indices=site_indices,
        )
        total_mobile_occupancy = sum(
            float(denoised[site_index].species[mobile_species_objects[mobile_species]])
            for site_index in site_indices
        )
        if target_count is None:
            rounded_mobile_count = round(total_mobile_occupancy)
            if abs(total_mobile_occupancy - rounded_mobile_count) <= ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE:
                target_count = float(rounded_mobile_count)
                target_debug = {
                    **target_debug,
                    "reason": "near_integer_total",
                    "current_mobile_count": total_mobile_occupancy,
                    "rounded_target": rounded_mobile_count,
                    "target_delta": abs(total_mobile_occupancy - rounded_mobile_count),
                    "tolerance": ATAT_MOBILE_ION_COUNT_SNAP_TOLERANCE,
                }
        if target_count is None or total_mobile_occupancy <= DISORDER_TOLERANCE:
            group_debug.append(
                {
                    **target_debug,
                    "site_count": len(site_indices),
                    "applied": False,
                }
            )
            continue

        occupancy_scale = target_count / total_mobile_occupancy
        mobile_species_obj = mobile_species_objects[mobile_species]
        for site_index in site_indices:
            site = denoised[site_index]
            original_mobile_occupancy = float(site.species[mobile_species_obj])
            scaled_mobile_occupancy = min(
                1.0,
                max(0.0, original_mobile_occupancy * occupancy_scale),
            )
            species_map = {
                species: float(occupancy)
                for species, occupancy in site.species.items()
                if vacancy_species is None or str(species) != str(vacancy_species)
            }
            species_map[mobile_species_obj] = _clean_occupancy(scaled_mobile_occupancy)
            if vacancy_species is not None:
                species_map[vacancy_species] = _clean_occupancy(max(0.0, 1.0 - scaled_mobile_occupancy))
            denoised.replace(
                site_index,
                species_map,
                coords=site.frac_coords,
                properties=dict(site.properties),
            )

        group_debug.append(
            {
                **target_debug,
                "site_count": len(site_indices),
                "applied": True,
                "occupancy_scale": occupancy_scale,
            }
        )

    return denoised, {
        "mobile_ion_denoise_version": "charge_neutral_v1",
        "groups": group_debug,
    }

def _snap_framework_substitution_occupancies(
    structure: Structure,
    *,
    vacancy_species: DummySpecies | None = None,
) -> tuple[Structure, dict[str, Any]]:
    """Snap same-valence framework substitution occupancies to simple ratios."""
    snapped = structure.copy()
    site_debug: list[dict[str, Any]] = []

    for index, site in enumerate(snapped):
        if site.is_ordered:
            continue

        items = [
            (species, float(occupancy))
            for species, occupancy in site.species.items()
            if vacancy_species is None or str(species) != str(vacancy_species)
        ]
        if len(items) < 2:
            continue

        species_symbols = [_species_symbol(species) for species, _ in items]
        if any(symbol in MOBILE_ION_SPECIES for symbol in species_symbols):
            continue

        charges = [COMMON_FORMAL_CHARGES.get(symbol) for symbol in species_symbols]
        if any(charge is None for charge in charges) or len(set(charges)) != 1:
            continue

        total_occupancy = sum(occupancy for _, occupancy in items)
        if abs(total_occupancy - 1.0) > FRAMEWORK_OCCUPANCY_SNAP_TOLERANCE:
            continue

        snapped_payload: list[tuple[Any, float, dict[str, Any]]] = []
        applied = False
        for species, occupancy in items:
            snapped_occupancy, snap_debug = _snap_fractional_occupancy(occupancy)
            if snap_debug is None:
                break
            snapped_payload.append((species, snapped_occupancy, snap_debug))
            applied = applied or abs(snapped_occupancy - occupancy) > DISORDER_TOLERANCE
        else:
            snapped_total = sum(occupancy for _, occupancy, _ in snapped_payload)
            if abs(snapped_total - 1.0) > FRAMEWORK_OCCUPANCY_SNAP_TOLERANCE:
                continue
            if not applied:
                continue

            normalized_species_map = {
                species: _clean_occupancy(occupancy / snapped_total)
                for species, occupancy, _ in snapped_payload
            }
            snapped.replace(
                index,
                normalized_species_map,
                coords=site.frac_coords,
                properties=dict(site.properties),
            )
            site_debug.append(
                {
                    "site_index": index,
                    "species": species_symbols,
                    "charge": charges[0],
                    "original_total_occupancy": total_occupancy,
                    "snapped": [
                        {
                            "species": _species_symbol(species),
                            **snap_debug,
                        }
                        for species, _, snap_debug in snapped_payload
                    ],
                }
            )

    return snapped, {
        "framework_substitution_snap_version": "same_valence_low_denominator_v1",
        "tolerance": FRAMEWORK_OCCUPANCY_SNAP_TOLERANCE,
        "max_denominator": FRAMEWORK_OCCUPANCY_SNAP_MAX_DENOMINATOR,
        "sites": site_debug,
        "applied": bool(site_debug),
    }

def _force_pool_mobile_ion_site_types_for_atat(
    structure: Structure,
    *,
    vacancy_species: DummySpecies | None,
) -> Structure:
    """Replace same-species mobile-ion site probabilities with one pooled probability."""
    pooled = structure.copy()
    mobile_site_groups: dict[str, list[int]] = {}

    for index, site in enumerate(pooled):
        if site.is_ordered:
            continue
        species_names = {str(species) for species in site.species}
        non_vacancy_species = [
            species_name
            for species_name in species_names
            if vacancy_species is None or species_name != str(vacancy_species)
        ]
        if len(non_vacancy_species) != 1:
            continue
        mobile_species = non_vacancy_species[0]
        if mobile_species not in MOBILE_ION_SPECIES:
            continue
        total_occupancy = float(
            sum(
                occupancy
                for species, occupancy in site.species.items()
                if vacancy_species is None or str(species) != str(vacancy_species)
            )
        )
        if total_occupancy >= 1.0 - DISORDER_TOLERANCE:
            continue
        mobile_site_groups.setdefault(mobile_species, []).append(index)

    for mobile_species, site_indices in mobile_site_groups.items():
        if len(site_indices) <= 1:
            continue

        mobile_species_obj = None
        total_mobile_occupancy = 0.0
        for site_index in site_indices:
            site = pooled[site_index]
            for species, occupancy in site.species.items():
                if str(species) == mobile_species:
                    mobile_species_obj = species
                    total_mobile_occupancy += float(occupancy)
                    break

        if mobile_species_obj is None:
            continue

        pooled_occupancy = _clean_occupancy(min(1.0, max(0.0, total_mobile_occupancy / len(site_indices))))
        pooled_species_map = {mobile_species_obj: pooled_occupancy}
        if vacancy_species is not None:
            pooled_species_map[vacancy_species] = _clean_occupancy(max(0.0, 1.0 - pooled_occupancy))

        for site_index in site_indices:
            site = pooled[site_index]
            pooled.replace(
                site_index,
                pooled_species_map,
                coords=site.frac_coords,
                properties=dict(site.properties),
            )

    return pooled

def _classify_generation_failure(message: str | None) -> str:
    """Classify one generation failure into a stable bucket for debugging."""
    text = (message or "").lower()
    if not text:
        return "unknown"
    if "exited before timeout reached" in text:
        return "tool_exited_without_output"
    if "not found" in text or "requires the executables" in text:
        return "tool_not_found"
    if "unable to enumerate structure" in text or "enumerror" in text:
        return "enumeration_failed"
    if "supercell atom count" in text or "atat_supercell_too_large" in text:
        return "supercell_too_large"
    if "minimum-distance filtering" in text or "atoms that are too close" in text:
        return "candidate_sites_too_close"
    if "iterable argument is empty" in text or "empty" in text:
        return "empty_result"
    if "permissionerror" in text or "winerror 32" in text:
        return "tempdir_cleanup_failed"
    if "timeout" in text:
        return "timeout"
    return "tool_runtime_error"

_SAMPLING_VACANCY_LABEL = "__vacancy__"

_COMPOSITION_RELATIVE_TOLERANCE = 0.05





def _normalized_site_sampling_weights(
    site: Any,
) -> list[tuple[str, Any | None, float]]:
    """Return one site's normalized sampling options, including vacancy if needed."""
    weighted_species: list[tuple[str, Any | None, float]] = []
    vacancy_weight = 0.0
    for species, occupancy in sorted(site.species.items(), key=lambda item: str(item[0])):
        weight = float(occupancy)
        if weight <= DISORDER_TOLERANCE:
            continue
        if isinstance(species, DummySpecies):
            vacancy_weight += weight
        else:
            weighted_species.append((str(species), species, weight))
    total_occupancy = sum(weight for _, _, weight in weighted_species) + vacancy_weight

    if total_occupancy <= DISORDER_TOLERANCE:
        return []

    if total_occupancy > 1.0 + DISORDER_TOLERANCE:
        scale = 1.0 / total_occupancy
        normalized = [
            (label, species, weight * scale)
            for label, species, weight in weighted_species
        ]
        vacancy_weight *= scale
        if vacancy_weight > DISORDER_TOLERANCE:
            normalized.append((_SAMPLING_VACANCY_LABEL, None, vacancy_weight))
        return normalized

    normalized = list(weighted_species)
    vacancy_weight += max(0.0, 1.0 - total_occupancy)
    if vacancy_weight > DISORDER_TOLERANCE:
        normalized.append((_SAMPLING_VACANCY_LABEL, None, vacancy_weight))
    return normalized

def _integerize_expected_group_counts(
    expected_counts: dict[str, float],
    *,
    total_sites: int,
) -> dict[str, int]:
    """Round one disordered group to exact integer quotas with largest remainders."""
    if total_sites <= 0:
        return {label: 0 for label in expected_counts}

    total_expected = sum(expected_counts.values())
    if total_expected <= DISORDER_TOLERANCE:
        return {label: 0 for label in expected_counts}

    scale = total_sites / total_expected
    scaled_counts = {
        label: max(0.0, value * scale)
        for label, value in expected_counts.items()
    }

    integer_counts = {
        label: int(math.floor(value + DISORDER_TOLERANCE))
        for label, value in scaled_counts.items()
    }
    assigned = sum(integer_counts.values())
    remainder_slots = total_sites - assigned
    ranked_labels = sorted(
        scaled_counts,
        key=lambda label: (
            scaled_counts[label] - integer_counts[label],
            label != _SAMPLING_VACANCY_LABEL,
            label,
        ),
        reverse=True,
    )

    for label in ranked_labels[: max(0, remainder_slots)]:
        integer_counts[label] += 1

    return integer_counts

def _assign_group_species_exactly(
    group_entries: list[dict[str, Any]],
    *,
    rng: random.Random,
) -> dict[int, Any]:
    """Assign exact per-species quotas within one disordered-site group."""
    expected_counts: dict[str, float] = {}
    for entry in group_entries:
        for label, option in entry["options"].items():
            expected_counts[label] = expected_counts.get(label, 0.0) + option["weight"]

    remaining_counts = _integerize_expected_group_counts(
        expected_counts,
        total_sites=len(group_entries),
    )

    shuffled_indices = list(range(len(group_entries)))
    rng.shuffle(shuffled_indices)
    assignment_order = sorted(
        shuffled_indices,
        key=lambda idx: (
            max(
                option["weight"]
                for option in group_entries[idx]["options"].values()
            ),
            -len(group_entries[idx]["options"]),
        ),
        reverse=True,
    )

    assigned_species: dict[int, Any] = {}
    for entry_index in assignment_order:
        entry = group_entries[entry_index]
        available_labels = [
            label
            for label in entry["options"]
            if remaining_counts.get(label, 0) > 0
        ]
        if not available_labels:
            continue

        weights = [
            entry["options"][label]["weight"] * remaining_counts[label]
            for label in available_labels
        ]
        if sum(weights) <= DISORDER_TOLERANCE:
            weights = [remaining_counts[label] for label in available_labels]

        chosen_label = rng.choices(available_labels, weights=weights, k=1)[0]
        remaining_counts[chosen_label] -= 1
        chosen_species = entry["options"][chosen_label]["species"]
        if chosen_species is not None:
            assigned_species[entry["site_index"]] = chosen_species

    return assigned_species

def _assign_single_species_vacancy_group_exactly(
    structure: Structure,
    group_entries: list[dict[str, Any]],
    *,
    rng: random.Random,
    min_distance_ang: float = ORDERED_CANDIDATE_MIN_DISTANCE_ANG,
) -> dict[int, Any]:
    """Assign a global mobile-ion quota while avoiding obvious close contacts."""
    payloads: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for entry in group_entries:
        payload = _single_species_vacancy_payload(entry)
        if payload is None:
            return _assign_group_species_exactly(group_entries, rng=rng)
        payloads.append((entry, payload))

    expected_occupied = sum(float(payload["occupancy_weight"]) for _, payload in payloads)
    occupied_count = round(expected_occupied)
    occupied_count = max(0, min(int(occupied_count), len(group_entries)))
    if occupied_count <= 0:
        return {}

    selected_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
    distances = structure.distance_matrix
    remaining = list(payloads)
    for _ in range(occupied_count):
        compatible = [
            (entry, payload)
            for entry, payload in remaining
            if all(
                distances[entry["site_index"], selected_entry["site_index"]] >= min_distance_ang
                for selected_entry, _ in selected_entries
            )
        ]
        if not compatible:
            # Preserve the quota as a proposal; the global assignment below
            # must resolve conflicts before a structure can be returned.
            return _assign_group_species_exactly(group_entries, rng=rng)
        choices = compatible
        weights = [max(float(payload["occupancy_weight"]), DISORDER_TOLERANCE) for _, payload in choices]
        chosen_index = rng.choices(range(len(choices)), weights=weights, k=1)[0]
        chosen = choices[chosen_index]
        selected_entries.append(chosen)
        remaining.remove(chosen)

    return {
        entry["site_index"]: payload["species"]
        for entry, payload in selected_entries
        if payload["species"] is not None
    }

def _single_species_vacancy_payload(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return one entry's real-species payload when it is a species-or-vacancy site."""
    non_vacancy_labels = [
        label for label in entry["options"] if label != _SAMPLING_VACANCY_LABEL
    ]
    if len(non_vacancy_labels) != 1:
        return None

    species_label = non_vacancy_labels[0]
    species_option = entry["options"][species_label]
    occupancy_weight = float(species_option["weight"])
    if occupancy_weight <= DISORDER_TOLERANCE:
        return None

    vacancy_weight = float(
        entry["options"].get(_SAMPLING_VACANCY_LABEL, {}).get("weight", 0.0)
    )
    return {
        "species_label": species_label,
        "species": species_option["species"],
        "occupancy_weight": occupancy_weight,
        "vacancy_weight": vacancy_weight,
    }

def _vacancy_site_payload(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return occupancy payload for a split site that includes an implicit/explicit vacancy."""
    non_vacancy_options = {
        label: option
        for label, option in entry["options"].items()
        if label != _SAMPLING_VACANCY_LABEL
    }
    if not non_vacancy_options:
        return None

    occupancy_weight = sum(float(option["weight"]) for option in non_vacancy_options.values())
    vacancy_weight = float(
        entry["options"].get(_SAMPLING_VACANCY_LABEL, {}).get("weight", 0.0)
    )
    if occupancy_weight <= DISORDER_TOLERANCE or vacancy_weight <= DISORDER_TOLERANCE:
        return None

    return {
        "species_labels": tuple(sorted(non_vacancy_options)),
        "species_options": non_vacancy_options,
        "occupancy_weight": occupancy_weight,
        "vacancy_weight": vacancy_weight,
    }

def _split_correlated_vacancy_clusters(
    structure: Structure,
    group_entries: list[dict[str, Any]],
    *,
    min_distance_ang: float = ORDERED_CANDIDATE_MIN_DISTANCE_ANG,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split out mutually exclusive close-contact vacancy clusters from one site group."""
    if len(group_entries) <= 1:
        return [], list(group_entries)

    payloads: dict[int, dict[str, Any]] = {}
    for entry in group_entries:
        payload = _vacancy_site_payload(entry)
        if payload is not None:
            payloads[entry["site_index"]] = payload

    if len(payloads) <= 1:
        return [], list(group_entries)

    adjacency: dict[int, set[int]] = {site_index: set() for site_index in payloads}
    site_indices = sorted(payloads)
    for left_pos, left_index in enumerate(site_indices):
        left_payload = payloads[left_index]
        for right_index in site_indices[left_pos + 1 :]:
            right_payload = payloads[right_index]
            if left_payload["species_labels"] != right_payload["species_labels"]:
                continue
            if structure.get_distance(left_index, right_index) >= min_distance_ang:
                continue
            adjacency[left_index].add(right_index)
            adjacency[right_index].add(left_index)

    entry_by_index = {entry["site_index"]: entry for entry in group_entries}
    cluster_site_indices: list[list[int]] = []
    residual_site_indices = {
        entry["site_index"] for entry in group_entries if entry["site_index"] not in payloads
    }
    visited: set[int] = set()
    for site_index in site_indices:
        if site_index in visited:
            continue
        neighbors = adjacency.get(site_index, set())
        if not neighbors:
            residual_site_indices.add(site_index)
            visited.add(site_index)
            continue

        stack = [site_index]
        component: list[int] = []
        visited.add(site_index)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                stack.append(neighbor)

        total_expected_occupancy = sum(
            float(payloads[index]["occupancy_weight"]) for index in component
        )
        species_labels = {payloads[index]["species_labels"] for index in component}
        if len(component) <= 1 or len(species_labels) != 1:
            residual_site_indices.update(component)
            continue
        if total_expected_occupancy > 1.0 + DISORDER_TOLERANCE:
            residual_site_indices.update(component)
            continue
        cluster_site_indices.append(sorted(component))

    clusters = [
        [entry_by_index[site_index] for site_index in component]
        for component in cluster_site_indices
    ]
    residual_entries = [
        entry_by_index[site_index]
        for site_index in sorted(residual_site_indices)
    ]
    return clusters, residual_entries

def _assign_correlated_vacancy_clusters(
    clusters: list[list[dict[str, Any]]],
    *,
    rng: random.Random,
) -> dict[int, Any]:
    """Assign at most one occupied site per correlated close-contact cluster."""
    assigned_species: dict[int, Any] = {}
    if not clusters:
        return assigned_species

    single_species_clusters: dict[str, list[dict[str, Any]]] = {}
    generic_clusters: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
    for cluster_entries in clusters:
        single_payloads = []
        for entry in cluster_entries:
            payload = _single_species_vacancy_payload(entry)
            if payload is None:
                single_payloads = []
                break
            single_payloads.append((entry, payload))
        if single_payloads:
            species_label = str(single_payloads[0][1]["species_label"])
            total_weight = sum(float(payload["occupancy_weight"]) for _, payload in single_payloads)
            single_species_clusters.setdefault(species_label, []).append(
                {
                    "entries": cluster_entries,
                    "payloads": single_payloads,
                    "total_weight": total_weight,
                }
            )
            continue

        generic_payloads = []
        for entry in cluster_entries:
            payload = _vacancy_site_payload(entry)
            if payload is None:
                generic_payloads = []
                break
            generic_payloads.append((entry, payload))
        if generic_payloads:
            generic_clusters.append(generic_payloads)

    for species_clusters in single_species_clusters.values():
        if not species_clusters:
            continue

        expected_occupied = sum(
            float(cluster["total_weight"]) for cluster in species_clusters
        )
        occupied_count = int(math.floor(expected_occupied + DISORDER_TOLERANCE))
        fractional = max(0.0, expected_occupied - occupied_count)
        if fractional > DISORDER_TOLERANCE and rng.random() < fractional:
            occupied_count += 1
        occupied_count = min(occupied_count, len(species_clusters))
        if occupied_count <= 0:
            continue

        remaining_clusters = list(species_clusters)
        selected_clusters: list[dict[str, Any]] = []
        for _ in range(occupied_count):
            if not remaining_clusters:
                break
            weights = [max(float(cluster["total_weight"]), DISORDER_TOLERANCE) for cluster in remaining_clusters]
            chosen_index = rng.choices(range(len(remaining_clusters)), weights=weights, k=1)[0]
            selected_clusters.append(remaining_clusters.pop(chosen_index))

        for cluster in selected_clusters:
            payloads = cluster["payloads"]
            weights = [float(payload["occupancy_weight"]) for _, payload in payloads]
            chosen_entry, chosen_payload = rng.choices(payloads, weights=weights, k=1)[0]
            chosen_species = chosen_payload["species"]
            if chosen_species is not None:
                assigned_species[chosen_entry["site_index"]] = chosen_species

    for cluster_payloads in generic_clusters:
        total_weight = sum(float(payload["occupancy_weight"]) for _, payload in cluster_payloads)
        if total_weight <= DISORDER_TOLERANCE:
            continue
        if total_weight < 1.0 - DISORDER_TOLERANCE and rng.random() >= total_weight:
            continue

        weights = [max(float(payload["occupancy_weight"]), DISORDER_TOLERANCE) for _, payload in cluster_payloads]
        chosen_entry, chosen_payload = rng.choices(cluster_payloads, weights=weights, k=1)[0]
        species_options = list(chosen_payload["species_options"].values())
        species_weights = [max(float(option["weight"]), DISORDER_TOLERANCE) for option in species_options]
        chosen_species_option = rng.choices(species_options, weights=species_weights, k=1)[0]
        chosen_species = chosen_species_option["species"]
        if chosen_species is not None:
            assigned_species[chosen_entry["site_index"]] = chosen_species

    return assigned_species

class OccupancyAssignmentError(ValueError):
    """No validated global assignment was obtained for these exact quotas."""


def _resolve_global_short_contacts(structure, assigned, grouped_sites, *, rng):
    """Repair a proposal with exact quotas and periodic, cross-group exclusions."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    distances = structure.distance_matrix
    close_pairs = list(zip(*np.where(np.triu(distances < ORDERED_CANDIDATE_MIN_DISTANCE_ANG, 1))))
    if not any(i in assigned and j in assigned and
               'H' not in {_species_symbol(assigned[i]), _species_symbol(assigned[j])}
               for i, j in close_pairs):
        return assigned

    for i, j in close_pairs:
        if (structure[i].is_ordered and structure[j].is_ordered
                and 'H' not in {_species_symbol(structure[i].specie), _species_symbol(structure[j].specie)}):
            raise OccupancyAssignmentError(
                f'global_short_contact_assignment_infeasible: fixed sites {i}/{j} '
                f'({structure[i].specie}/{structure[j].specie}) at {distances[i, j]:.6f} A')

    variables = []
    site_columns = {}
    costs = []
    for i, site in enumerate(structure):
        options = _normalized_site_sampling_weights(site)
        if not options:
            options = [(_SAMPLING_VACANCY_LABEL, None, 1.0)]
        site_columns[i] = []
        for label, species, weight in options:
            site_columns[i].append(len(variables))
            variables.append((i, label, species))
            # Seeded perturbations retain candidate diversity without relaxing constraints.
            costs.append(-math.log(max(weight, DISORDER_TOLERANCE))
                         + math.log(-math.log(max(rng.random(), 1e-15))))

    rows, cols, values, lower, upper = [], [], [], [], []
    def constrain(columns, lo, hi):
        index = len(lower)
        rows.extend([index] * len(columns))
        cols.extend(columns)
        values.extend([1.0] * len(columns))
        lower.append(lo)
        upper.append(hi)

    for columns in site_columns.values():
        constrain(columns, 1, 1)
    for entries in grouped_sites.values():
        indices = {entry['site_index'] for entry in entries}
        for label in entries[0]['options']:
            quota = sum((str(assigned[i]) if i in assigned else _SAMPLING_VACANCY_LABEL) == label
                        for i in indices)
            columns = [k for i in indices for k in site_columns[i] if variables[k][1] == label]
            constrain(columns, quota, quota)
    for i, j in close_pairs:
        columns = [k for site in (i, j) for k in site_columns[site]
                   if variables[k][2] is not None and _species_symbol(variables[k][2]) != 'H']
        if columns:
            constrain(columns, 0, 1)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), len(variables))).tocsc()
    result = milp(np.asarray(costs), integrality=np.ones(len(variables)),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lower, upper),
                  options={'time_limit': 30.0})
    if result.x is None:
        reason = 'infeasible' if result.status == 2 else 'unresolved'
        raise OccupancyAssignmentError(f'global_short_contact_assignment_{reason}: {result.message}')
    chosen = np.rint(result.x)
    totals = matrix @ chosen
    if (not np.isfinite(result.x).all() or not np.allclose(result.x, chosen, atol=1e-6, rtol=0)
            or np.any(chosen < 0) or np.any(chosen > 1)
            or np.any(totals < np.asarray(lower) - 1e-7)
            or np.any(totals > np.asarray(upper) + 1e-7)):
        raise OccupancyAssignmentError('global_short_contact_assignment_unresolved: invalid solver incumbent')
    return {i: species for keep, (i, _, species) in zip(chosen, variables)
            if keep and species is not None}


def _sample_disordered_structure(
    structure: Structure,
    *,
    seed: int,
    split_close_contacts: bool = True,
) -> Structure:
    """Sample one ordered approximant while preserving global species counts."""
    from collections import defaultdict

    rng = random.Random(seed)
    retained_sites: list[tuple[Any, Any, dict[str, Any]]] = []
    grouped_sites: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    assigned_species_by_index: dict[int, Any] = {}

    for site_index, site in enumerate(structure):
        if site.is_ordered:
            assigned_species_by_index[site_index] = site.specie
            continue

        options = _normalized_site_sampling_weights(site)
        if not options:
            continue

        group_key = tuple(label for label, _, _ in options)
        grouped_sites.setdefault(group_key, []).append(
            {
                "site_index": site_index,
                "options": {
                    label: {"species": species, "weight": weight}
                    for label, species, weight in options
                },
            }
        )

    for group_entries in grouped_sites.values():
        residual_entries = group_entries
        if split_close_contacts:
            correlated_clusters, residual_entries = _split_correlated_vacancy_clusters(
                structure,
                group_entries,
            )
            assigned_species_by_index.update(
                _assign_correlated_vacancy_clusters(correlated_clusters, rng=rng)
            )
            if not residual_entries:
                continue
        if split_close_contacts:
            assigned_species_by_index.update(
                _assign_group_species_exactly(residual_entries, rng=rng)
            )
        else:
            assigned_species_by_index.update(
                _assign_single_species_vacancy_group_exactly(
                    structure,
                    residual_entries,
                    rng=rng,
                )
            )

    assigned_species_by_index = _resolve_global_short_contacts(
        structure, assigned_species_by_index, grouped_sites, rng=rng,
    )
    for site_index, site in enumerate(structure):
        chosen_species = assigned_species_by_index.get(site_index)
        if chosen_species is None:
            continue
        retained_sites.append(
            (
                chosen_species,
                site.frac_coords,
                dict(site.properties),
            )
        )

    sampled = Structure(
        lattice=structure.lattice,
        species=[item[0] for item in retained_sites],
        coords=[item[1] for item in retained_sites],
        site_properties=defaultdict(list),
        coords_are_cartesian=False,
    )
    for key in structure.site_properties:
        sampled.add_site_property(
            key,
            [item[2].get(key) for item in retained_sites],
        )
    sampled.remove_oxidation_states()
    if _has_invalid_short_contact(sampled, min_distance_ang=ORDERED_CANDIDATE_MIN_DISTANCE_ANG)[0]:
        raise OccupancyAssignmentError('global_short_contact_assignment_unresolved: final distance check failed')
    return sampled

def _sample_disordered_via_occupancy(
    structure: Structure,
    *,
    source_cif: str | Path,
    sample_count: int,
    split_close_contacts: bool = True,
    assignment_failures: list[dict[str, Any]] | None = None,
) -> list[OrderedStructureCandidate]:
    """Generate deterministic Monte Carlo-like occupancy samples without external tools."""
    candidates: list[OrderedStructureCandidate] = []
    max_attempts = max(sample_count * MAX_SAMPLING_ATTEMPTS_FACTOR, sample_count)

    for attempt_index in range(max_attempts):
        try:
            ordered_structure = _sample_disordered_structure(
                structure,
                seed=_candidate_seed(source_cif, attempt_index),
                split_close_contacts=split_close_contacts,
            )
        except OccupancyAssignmentError as exc:
            if assignment_failures is not None:
                assignment_failures.append({'sampling_attempt': attempt_index,
                                            'split_close_contacts': split_close_contacts,
                                            'reason': str(exc)})
            # The ordinary path uses the same exact group quotas for every seed.
            if ('fixed sites' in str(exc) or 'assignment_unresolved:' in str(exc)
                    or (not split_close_contacts and 'assignment_infeasible:' in str(exc))):
                break
            continue
        candidates.append(
            OrderedStructureCandidate(
                candidate_index=len(candidates),
                structure=ordered_structure,
                generation_method="occupancy_sampling",
                weight=1.0,
                metadata={"sampling_attempt": attempt_index},
            )
        )
        if len(candidates) >= sample_count:
            break

    return _normalize_weights(_dedupe_candidates(candidates))

def _make_diagonal_supercell(
    structure: Structure,
    scaling: tuple[int, int, int],
) -> Structure:
    """Create one diagonal supercell without mutating the input structure."""
    expanded = structure.copy()
    if scaling != (1, 1, 1):
        expanded.make_supercell(scaling)
    return expanded

def _sample_disordered_via_occupancy_result(
    structure: Structure,
    *,
    source_cif: str | Path,
    sample_count: int,
    target_amounts: dict[str, float] | None = None,
    limits: CellLimits = CellLimits(),
) -> CandidateGenerationResult:
    """Return structured outcome for occupancy sampling."""
    supercell_attempts: list[dict[str, Any]] = []
    message = None
    debug_info: dict[str, Any] = {}
    source_target_amounts = target_amounts or _elemental_composition_amounts(structure)
    plans = reference_cell_plans(
        structure, source_target_amounts, limits, _COMPOSITION_RELATIVE_TOLERANCE,
        estimated_counts_only=True,
    )
    if not plans:
        message = (
            "occupancy sampling skipped because no supercell satisfies "
            "composition, reference-site, final MD atom/size and bounded orthogonalization constraints"
        )
        return CandidateGenerationResult(
            method="occupancy_sampling",
            candidates=[],
            status="empty",
            message=message,
            debug_info={"failure_category": _classify_generation_failure(message)},
        )

    best_result = None
    best_key = None
    for retry_index, plan in enumerate(plans):
        scaling = tuple(plan["reference_scaling"])
        current_structure = _make_diagonal_supercell(structure, scaling)
        multiplier = math.prod(scaling)
        current_target_amounts = {
            symbol: amount * multiplier
            for symbol, amount in source_target_amounts.items()
        }
        sampling_structure, framework_snap_debug = _snap_framework_substitution_occupancies(current_structure)
        sampling_structure, sampling_preprocess_debug = _denoise_mobile_ion_occupancies(sampling_structure)
        sampling_structure = _force_pool_mobile_ion_site_types_for_atat(
            sampling_structure,
            vacancy_species=None,
        )
        assignment_failures = []
        candidates = _sample_disordered_via_occupancy(
            sampling_structure,
            source_cif=source_cif,
            sample_count=sample_count,
            split_close_contacts=False,
            assignment_failures=assignment_failures,
        )
        candidates, distance_filter = _filter_candidates_by_min_distance(candidates)
        close_contact_retry_applied = False
        if not candidates:
            close_contact_candidates = _sample_disordered_via_occupancy(
                sampling_structure,
                source_cif=source_cif,
                sample_count=sample_count,
                split_close_contacts=True,
                assignment_failures=assignment_failures,
            )
            close_contact_candidates, close_contact_distance_filter = _filter_candidates_by_min_distance(
                close_contact_candidates
            )
            if close_contact_candidates:
                candidates = close_contact_candidates
                distance_filter = close_contact_distance_filter
                close_contact_retry_applied = True
        candidates, composition_filter = _filter_candidates_by_composition(
            candidates,
            target_amounts=current_target_amounts,
            relative_tolerance=_COMPOSITION_RELATIVE_TOLERANCE,
        )
        # Rank and validate using actual ordered counts, not rounded CIF totals.
        # All feasible reference shapes are considered: integerization and close-
        # site handling can change the estimate and therefore the winning shape.
        actual_groups = {}
        count_rejections = []
        for candidate in candidates:
            actual = plan_md_cell(candidate.structure.lattice.matrix, len(candidate.structure), limits)
            if actual is None:
                count_rejections.append(len(candidate.structure))
                continue
            actual.update({key: plan[key] for key in (
                'schema', 'reference_scaling', 'source_to_reference_matrix',
                'target_amounts', 'limits')})
            actual['source_to_md_matrix'] = (np.asarray(actual['reference_to_md_matrix'])
                                              @ np.diag(scaling)).tolist()
            key = plan_key(actual)
            actual_groups.setdefault(key, (actual, []))[1].append(candidate)
        candidates = []
        actual_plan = None
        if actual_groups:
            actual_plan, candidates = actual_groups[min(actual_groups)]
            candidates = _normalize_weights(candidates)
        message = None
        if not candidates:
            message = (
                "occupancy sampling returned no ordered candidates after "
                "minimum-distance, composition and actual MD-cell filtering"
            )

        attempt_debug = {
            "retry_index": retry_index,
            "supercell_scaling": list(scaling),
            "cell_plan": actual_plan or plan,
            "estimated_reference_atom_count": plan["reference_atom_count"],
            "feasible_plan_count": len(plans),
            "input_atom_count": len(current_structure),
            "lattice_abc": [float(value) for value in current_structure.lattice.abc],
            "framework_substitution_snap": framework_snap_debug,
            "occupancy_sampling_preprocess": sampling_preprocess_debug,
            "mobile_ion_pooling_applied": True,
            "global_assignment_failures": assignment_failures,
            "candidate_distance_filter": distance_filter,
            "candidate_composition_filter": composition_filter,
            "rejected_reference_atom_counts": count_rejections,
            "close_contact_retry_applied": close_contact_retry_applied,
            "candidate_count_after_filtering": len(candidates),
        }
        supercell_attempts.append(attempt_debug)
        debug_info = {
            **attempt_debug,
            "composition_supercell_attempts": supercell_attempts,
            "composition_relative_tolerance": _COMPOSITION_RELATIVE_TOLERANCE,
            "composition_target_source": "CIF atom-site multiplicity/occupancy table, with inherited near-integer snapping",
            "failure_category": (
                None if candidates else _classify_generation_failure(message)
            ),
        }

        if candidates and (best_key is None or plan_key(actual_plan) < best_key):
            best_key = plan_key(actual_plan)
            best_result = (candidates, dict(debug_info))

    if best_result is not None:
        candidates, selected_debug = best_result
        selected_debug['composition_supercell_attempts'] = supercell_attempts
        return CandidateGenerationResult(
            method="occupancy_sampling", candidates=candidates,
            status=_result_status_for_candidates(candidates), message=None,
            debug_info=selected_debug,
        )
    return CandidateGenerationResult(
        method="occupancy_sampling",
        candidates=[],
        status="empty",
        message=message or (
            "occupancy sampling returned no ordered candidates after "
            "minimum-distance and composition filtering"
        ),
        debug_info=debug_info,
    )
