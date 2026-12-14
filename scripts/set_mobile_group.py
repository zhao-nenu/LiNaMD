#!/usr/bin/env python3
"""Make the requested mobile species group 0 in a GPUMD model.xyz file."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import tempfile


def element_symbol(label: str) -> str:
    match = re.match(r"^[A-Z][a-z]?", label)
    if match is None:
        raise ValueError(f"invalid chemical species label: {label}")
    return match.group(0)


def set_mobile_group(path: Path, mobile_species: str) -> dict[str, int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"invalid model.xyz: {path}")
    atom_count = int(lines[0].strip())
    atom_lines = lines[2 : 2 + atom_count]
    if len(atom_lines) != atom_count:
        raise ValueError(f"atom count mismatch in {path}")

    species_order: list[str] = []
    parsed: list[list[str]] = []
    counts: dict[str, int] = {}
    for line in atom_lines:
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"atom row does not contain a group column in {path}")
        species = element_symbol(fields[0])
        fields[0] = species
        if species not in counts:
            species_order.append(species)
            counts[species] = 0
        counts[species] += 1
        parsed.append(fields)

    mobile_species = element_symbol(mobile_species)
    if mobile_species not in counts:
        raise ValueError(f"mobile species {mobile_species} is absent from {path}")

    group_map = {mobile_species: 0}
    next_group = 1
    for species in species_order:
        if species == mobile_species:
            continue
        group_map[species] = next_group
        next_group += 1

    rewritten = lines[:2]
    for fields in parsed:
        fields[4] = str(group_map[fields[0]])
        rewritten.append(" ".join(fields))
    rewritten.extend(lines[2 + atom_count :])

    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(rewritten) + "\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_xyz", type=Path)
    parser.add_argument("mobile_species")
    args = parser.parse_args()
    counts = set_mobile_group(args.model_xyz, args.mobile_species)
    mobile_species = element_symbol(args.mobile_species)
    print(f"group0={mobile_species} count={counts[mobile_species]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
