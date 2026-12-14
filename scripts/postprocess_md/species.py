from __future__ import annotations

from typing import Any


CURATED_ANION_SET = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "H", "B"})


def assign_species_roles(
    species: list[str],
    *,
    mobile_species: list[str] | tuple[str, ...],
    oxidation_states: dict[str, float] | None = None,
) -> dict[str, Any]:
    mobile = set(mobile_species)
    oxidation_states = oxidation_states or {}
    primary_roles: list[str] = []
    role_groups: list[list[str]] = []
    used_oxidation_state = False

    for element in species:
        if element in mobile:
            primary_roles.append("M")
            role_groups.append(["M"])
            continue

        if element in oxidation_states:
            used_oxidation_state = True
            role = "A" if oxidation_states[element] < 0 else "C"
        else:
            role = "A" if element in CURATED_ANION_SET else "C"
        primary_roles.append(role)
        role_groups.append(["H", role])

    return {
        "species": list(species),
        "mobile_species": list(mobile_species),
        "primary_roles": primary_roles,
        "role_groups": role_groups,
        "metadata": {
            "role_source": "oxidation_state" if used_oxidation_state else "fallback_anion_set",
            "fallback_anion_set": sorted(CURATED_ANION_SET),
        },
    }


def indices_for_role(role_data: dict[str, Any], role: str) -> list[int]:
    return [index for index, groups in enumerate(role_data["role_groups"]) if role in groups]
