"""Consume a recorded ordering plan without changing its reference-cell basis."""
from __future__ import annotations

import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.io.vasp import Poscar

from .cell_plan import CellLimits, cell_geometry


def load_plan(material, candidate):
    material = Path(material)
    receipts = list(material.glob('*.ordering.json'))
    if not receipts:
        if candidate.read_text().splitlines()[0].startswith("dpa4c-ordering-v1"):
            raise ValueError("Missing ordering receipt for planned candidate")
        return None
    if len(receipts) != 1:
        raise ValueError('Ambiguous ordering receipts')
    path = receipts[0]
    receipt = json.loads(path.read_text())
    if receipt['schema'] != 'dpa4c-ordering-v1':
        raise ValueError('Unsupported ordering receipt')
    matches = [r for r in receipt['candidates'] if r['filename'] == candidate.name]
    if len(matches) != 1 or sha256(candidate.read_bytes()).hexdigest() != matches[0]['sha256']:
        raise ValueError('Ordering candidate hash mismatch')
    plan = receipt['cell_plan']
    if plan['schema'] != 'dpa4c-ordering-cell-plan-v1':
        raise ValueError('Unsupported cell plan')
    reference = Poscar.from_file(candidate).structure
    validate_plan(reference, plan)
    return path, plan


def validate_plan(reference, plan):
    limits = CellLimits(**plan['limits'])
    reference_lattice = np.asarray(plan['reference_lattice'])
    if len(reference) != plan['reference_atom_count'] or not np.allclose(
            reference.lattice.matrix @ reference.lattice.matrix.T,
            reference_lattice @ reference_lattice.T, atol=1e-6, rtol=1e-8):
        raise ValueError('Reference cell/count differs from ordering plan')
    matrices = {}
    for key in ('orthogonal_matrix', 'reference_to_md_matrix', 'source_to_reference_matrix', 'source_to_md_matrix'):
        value = np.asarray(plan[key], dtype=float)
        if value.shape != (3,3) or not np.isfinite(value).all() or not np.allclose(value, np.rint(value), atol=1e-10, rtol=0):
            raise ValueError('Invalid integer cell transform')
        matrices[key] = np.rint(value).astype(int)
        if np.linalg.det(matrices[key]) <= 0:
            raise ValueError('Cell transform must have positive determinant')
    repeats = np.asarray(plan['md_repeats'], dtype=float)
    if repeats.shape != (3,) or not np.isfinite(repeats).all() or np.any(repeats < 1) or not np.equal(repeats, np.rint(repeats)).all():
        raise ValueError('Invalid MD repeats')
    transform = matrices['reference_to_md_matrix']
    if not np.array_equal(np.diag(repeats.astype(int)) @ matrices['orthogonal_matrix'], transform):
        raise ValueError('MD transform is inconsistent with repeats')
    if not np.array_equal(transform @ matrices['source_to_reference_matrix'], matrices['source_to_md_matrix']):
        raise ValueError('Source-to-MD transform is inconsistent')
    lattice = transform @ reference.lattice.matrix
    lengths, heights, angle = cell_geometry(lattice)
    recorded_lattice = np.asarray(plan['md_lattice'])
    if (not np.allclose(lattice @ lattice.T, recorded_lattice @ recorded_lattice.T, atol=1e-5, rtol=1e-8)
            or not np.allclose(lengths, plan['md_lengths'], atol=1e-7, rtol=1e-8)
            or not np.allclose(heights, plan['md_heights'], atol=1e-7, rtol=1e-8)):
        raise ValueError('Recorded MD geometry differs from integer transform')
    replicas = int(round(np.linalg.det(transform)))
    if (replicas != plan['replica_count'] or len(reference) * replicas != plan['md_atom_count']
            or len(reference) * replicas > limits.max_atoms
            or lengths.max() > limits.max_length + 1e-7
            or heights.min() < limits.min_length - 1e-7
            or angle > limits.angle_tolerance + 1e-7):
        raise ValueError('Final MD cell violates ordering plan/limits')
    return limits


def build_model(material, candidate):
    """Write structure and mapping only; no MD inputs or scheduler actions."""
    material = Path(material).resolve()
    loaded = load_plan(material, Path(candidate))
    if loaded is None:
        raise ValueError('Missing ordering plan')
    _, plan = loaded
    source = material / 'resolved.normalized.cif'
    reference = Structure.from_file(source, primitive=False)
    validate_plan(reference, plan)
    paths = [material / name for name in ('model.xyz', 'model.xyz.atom_mapping.csv',
             'model.xyz.source.sha256', 'resolved.normalized_SC_Planned.cif')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Planned model outputs exist; use a fresh material directory')
    reference.add_site_property('unit_cell_atom_index', list(range(1, len(reference) + 1)))
    orthogonal = reference.copy()
    orthogonal.make_supercell(plan['orthogonal_matrix'])
    # CIF and the orthogonal indices use the same species grouping.
    symbols = list(dict.fromkeys(site.specie.symbol for site in orthogonal))
    orthogonal = Structure.from_sites(sorted(orthogonal, key=lambda site: symbols.index(site.specie.symbol)))
    reps = plan['md_repeats']
    lattice = np.diag(reps) @ orthogonal.lattice.matrix
    species = list(dict.fromkeys(site.specie.symbol for site in orthogonal))
    species = [s for s in ('Li', 'Na') if s in species] + [s for s in species if s not in ('Li', 'Na')]
    groups = {s: i for i, s in enumerate(species)}
    rows = []
    for replica in product(*(range(r) for r in reps)):
        shift = np.asarray(replica) @ orthogonal.lattice.matrix
        for index, site in enumerate(orthogonal, 1):
            rows.append((groups[site.specie.symbol], site.specie.symbol, site.coords + shift,
                         index, site.properties['unit_cell_atom_index'], replica))
    rows.sort(key=lambda row: row[0])
    if len(rows) != plan['md_atom_count']:
        raise ValueError('Generated MD atom count differs from plan')
    cif = CifWriter(orthogonal, symprec=None, significant_figures=12)
    next(iter(cif.cif_file.data.values())).data['_cell_formula_units_Z'] = '1'
    matrix_text = ', '.join(str(x) for x in np.asarray(plan['orthogonal_matrix']).flat)
    paths[3].write_text(f'# Transformation Matrix: [{matrix_text}]\n' + str(cif))
    with paths[0].open('x') as out, paths[1].open('x', newline='') as mapping:
        out.write(f'{len(rows)}\nLattice="' + ' '.join(f'{x:.12f}' for x in lattice.flat)
                  + '" Properties=species:S:1:pos:R:3:group:I:1 pbc="T T T"\n')
        writer = csv.writer(mapping)
        writer.writerow(['supercell_atom_index', 'orthogonal_atom_index', 'unit_cell_atom_index',
                         'replica_i', 'replica_j', 'replica_k', 'species'])
        for index, (group, symbol, xyz, orth_id, unit_id, replica) in enumerate(rows, 1):
            out.write(f'{symbol} ' + ' '.join(f'{x:.10f}' for x in xyz) + f' {group}\n')
            writer.writerow([index, orth_id, unit_id, *replica, symbol])
    paths[2].write_text(sha256(source.read_bytes()).hexdigest() + '\n')
    from postprocess_md.density_reference import load_density_reference
    load_density_reference(material)
