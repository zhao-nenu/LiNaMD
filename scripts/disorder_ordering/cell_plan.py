"""Plan an ordered reference cell together with its final integer MD expansion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from math import gcd

import numpy as np


@dataclass(frozen=True)
class CellLimits:
    min_length: float = 27.0
    max_length: float = 50.0
    max_atoms: int = 5000
    max_reference_sites: int = 500
    angle_tolerance: float = 2.0
    max_matrix_entry: int = 5

    def __post_init__(self):
        if not (np.isfinite(self.min_length) and np.isfinite(self.max_length)
                and 0 < self.min_length <= self.max_length):
            raise ValueError('Require 0 < MD minimum length <= maximum length')
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in
               (self.max_atoms, self.max_reference_sites, self.max_matrix_entry)):
            raise ValueError('Atom/site limits and matrix bound must be positive integers')
        if not np.isfinite(self.angle_tolerance) or not 0 <= self.angle_tolerance < 90:
            raise ValueError('Invalid orthogonality tolerance')


def cell_geometry(lattice):
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise ValueError('Expected a finite 3x3 lattice')
    if abs(np.linalg.det(lattice)) < 1e-10:
        raise ValueError('Singular lattice')
    lengths = np.linalg.norm(lattice, axis=1)
    heights = 1.0 / np.linalg.norm(np.linalg.inv(lattice), axis=0)
    cosines = (lattice @ lattice.T) / np.outer(lengths, lengths)
    deviation = np.degrees(np.arcsin(np.clip(np.abs(cosines[np.triu_indices(3, 1)]), 0, 1))).max()
    return lengths, heights, float(deviation)


def _orthogonal_matrices(lattice, limits, atom_count):
    """Bounded integer search, evaluating every near-orthogonal direction triple."""
    _, _, deviation = cell_geometry(lattice)
    if deviation <= limits.angle_tolerance + 1e-9:
        yield np.eye(3, dtype=int)
        return
    bound = limits.max_matrix_entry
    rows = []
    for row in product(range(-bound, bound + 1), repeat=3):
        nonzero = [x for x in row if x]
        if not nonzero or nonzero[0] < 0 or gcd(gcd(abs(row[0]), abs(row[1])), abs(row[2])) != 1:
            continue
        rows.append(row)
    rows = np.asarray(rows, dtype=int)
    vectors = rows @ lattice
    lengths = np.linalg.norm(vectors, axis=1)
    keep = lengths <= limits.max_length + 1e-9
    rows, vectors, lengths = rows[keep], vectors[keep], lengths[keep]
    cosines = np.abs(vectors @ vectors.T / np.outer(lengths, lengths))
    compatible = cosines <= np.sin(np.radians(limits.angle_tolerance)) + 1e-10
    for i in range(len(rows)):
        for j in np.flatnonzero(compatible[i, i + 1:]) + i + 1:
            for k in np.flatnonzero(compatible[i, j + 1:] & compatible[j, j + 1:]) + j + 1:
                matrix = rows[[i, j, k]].copy()
                determinant = int(round(np.linalg.det(matrix)))
                if determinant == 0 or abs(determinant) * atom_count > limits.max_atoms:
                    continue
                if determinant < 0:
                    matrix[2] *= -1
                yield matrix


def _expansion_for_matrix(reference_lattice, atom_count, matrix, limits):
    orthogonal = matrix @ reference_lattice
    lengths, heights, deviation = cell_geometry(orthogonal)
    if deviation > limits.angle_tolerance + 1e-9:
        return None
    # For an oblique cell, the perpendicular thickness also has to reach 27 A.
    repeats = np.maximum(1, np.ceil(limits.min_length / heights - 1e-10)).astype(int)
    md_matrix = np.diag(repeats) @ matrix
    md_lattice = md_matrix @ reference_lattice
    md_lengths, md_heights, _ = cell_geometry(md_lattice)
    replicas = int(round(abs(np.linalg.det(md_matrix))))
    if (atom_count * replicas > limits.max_atoms
            or md_lengths.max() > limits.max_length + 1e-8
            or md_heights.min() < limits.min_length - 1e-8):
        return None
    return {
        'reference_atom_count': atom_count,
        'reference_lattice': reference_lattice.tolist(),
        'orthogonal_matrix': matrix.tolist(),
        'md_repeats': repeats.tolist(),
        'reference_to_md_matrix': md_matrix.tolist(),
        'md_lattice': md_lattice.tolist(),
        'md_lengths': md_lengths.tolist(),
        'md_heights': md_heights.tolist(),
        'md_atom_count': atom_count * replicas,
        'replica_count': replicas,
        'md_aspect': float(md_lengths.max() / md_heights.min()),
        'reference_aspect': float(np.linalg.norm(reference_lattice, axis=1).max()
                                  / cell_geometry(reference_lattice)[1].min()),
        'angle_deviation_degrees': deviation,
    }


def plan_key(plan):
    # Round geometric ties so floating-point axis permutations remain deterministic.
    return (plan['md_atom_count'], plan['reference_atom_count'],
            round(plan['md_aspect'], 10), round(plan['reference_aspect'], 10),
            tuple(plan.get('reference_scaling', (1, 1, 1))),
            tuple(np.asarray(plan['reference_to_md_matrix']).flat))


@lru_cache(maxsize=4096)
def _plan_cached(lattice_tuple, atom_count, limits):
    lattice = np.asarray(lattice_tuple).reshape(3, 3)
    if atom_count < 1 or atom_count > limits.max_atoms:
        return None
    plans = (_expansion_for_matrix(lattice, atom_count, matrix, limits)
             for matrix in _orthogonal_matrices(lattice, limits, atom_count))
    return min((p for p in plans if p is not None), key=plan_key, default=None)


def plan_md_cell(reference_lattice, atom_count, limits=CellLimits()):
    lattice = np.asarray(reference_lattice, dtype=float)
    cell_geometry(lattice)
    if not isinstance(atom_count, (int, np.integer)) or atom_count < 1:
        raise ValueError('Reference atom count must be a positive integer')
    plan = _plan_cached(tuple(lattice.flat), int(atom_count), limits)
    return None if plan is None else dict(plan)


def reference_cell_plans(structure, source_amounts, limits=CellLimits(), relative_tolerance=0.05,
                         *, estimated_counts_only=False):
    """Rank all composition-compatible diagonal reference cells by final MD cost.

    Search is finite: at most max_reference_sites expanded input sites; for
    oblique references, orthogonalization entries are bounded explicitly.
    An empty result means no solution in these bounds, not mathematical impossibility.
    """
    amounts = np.asarray(list(source_amounts.values()), dtype=float)
    if not len(amounts) or not np.isfinite(amounts).all() or np.any(amounts <= 0):
        raise ValueError('Composition targets must be finite and positive')
    if not np.isfinite(relative_tolerance) or not 0 <= relative_tolerance < 1:
        raise ValueError('Invalid composition tolerance')
    lattice = np.asarray(structure.lattice.matrix)
    cell_geometry(lattice)
    max_multiplier = limits.max_reference_sites // len(structure)
    plans = []
    for multiplier in range(1, max_multiplier + 1):
        target = amounts * multiplier
        counts = np.rint(target).astype(int)
        if np.any(counts <= 0) or np.any(np.abs(counts - target) / target > relative_tolerance + 1e-10):
            continue
        for a in range(1, multiplier + 1):
            if multiplier % a:
                continue
            for b in range(1, multiplier // a + 1):
                if multiplier % (a * b):
                    continue
                scaling = (a, b, multiplier // (a * b))
                reference = np.diag(scaling) @ lattice
                # Before occupancy sampling, the target count is only an estimate:
                # merged split sites and correlated vacancies can change the total.
                # Geometry-only screening must not discard a feasible actual count.
                plan = plan_md_cell(reference, 1 if estimated_counts_only else int(counts.sum()), limits)
                if plan is None:
                    continue
                if estimated_counts_only:
                    plan['reference_atom_count'] = int(counts.sum())
                    plan['md_atom_count'] = int(counts.sum()) * plan['replica_count']
                plan.update(reference_scaling=list(scaling),
                            source_to_reference_matrix=np.diag(scaling).tolist(),
                            source_to_md_matrix=(np.asarray(plan['reference_to_md_matrix']) @ np.diag(scaling)).tolist(),
                            target_amounts={k: float(v * multiplier) for k, v in source_amounts.items()},
                            limits=asdict(limits), schema='dpa4c-ordering-cell-plan-v1')
                plans.append(plan)
    return sorted(plans, key=plan_key)
