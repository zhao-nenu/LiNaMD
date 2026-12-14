#!/usr/bin/env python3
"""Use candidate_0 as the shared ordered structure for disorder production."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pymatgen.io.cif import CifWriter
from pymatgen.io.vasp import Poscar
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from adaptive_repeat import load_policy
from normalize_cif import normalize_cif
from disorder_ordering.composition import original_cif, source_composition, candidate_composition
from disorder_ordering.prepared_model import load_plan, build_model


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def selection(material):
    candidates = [p for p in material.glob('*.vasp')
                  if p.name == 'candidate_0.vasp' or p.name.endswith('.candidate_0.vasp')]
    if len(candidates) != 1:
        raise ValueError('expected exactly one candidate_0.vasp; no fallback to other candidates')
    source = candidates[0]
    payload = {'schema': 'dpa4c-disorder-selection-v2', 'selection': 'candidate_0',
            'reference': 'shared-resolved-candidate_0-cell',
            'source': {'filename': source.name, 'sha256': digest(source)}}
    planned = load_plan(material, source)
    if planned is not None:
        path, _ = planned
        payload['ordering_receipt'] = {'filename': path.name, 'sha256': digest(path)}
    ordering = json.loads(planned[0].read_text()) if planned is not None else None
    original = original_cif(material, source, ordering)
    composition = source_composition(original)
    payload['original_composition'] = composition
    payload['candidate_composition'] = candidate_composition(Poscar.from_file(source).structure, composition)
    return payload


def prepare(material):
    material = Path(material).resolve()
    payload = selection(material)
    receipt = material / 'disorder_selection.json'
    if receipt.exists() and json.loads(receipt.read_text()) != payload:
        raise ValueError('candidate selection changed or legacy three-configuration layout; use a new material/run directory')
    for case in ('0', '1', '2'):
        if (material / case / 'model.xyz').exists() or (material / case / 'resolved.cif').exists():
            raise ValueError('legacy case-specific structure; use a new material/run directory')
    if (material / 'runtime_manifest.json').exists():
        verify(material)
    if (material / 'model.xyz').exists():
        if not receipt.exists():
            raise ValueError('untrusted existing disorder model')
        from postprocess_md.density_reference import load_density_reference
        load_density_reference(material)
        return
    source = material / payload['source']['filename']
    structure = Poscar.from_file(source).structure
    if not structure.is_ordered or not np.isfinite(structure.cart_coords).all():
        raise ValueError('candidate must have finite resolved atomic positions')
    cif = material / 'resolved.cif'
    writer = CifWriter(structure, symprec=None, significant_figures=12)
    # The P1 output lists every atom explicitly, so its formula units per cell
    # must be one even when the full composition has a reducible formula.
    block = next(iter(writer.cif_file.data.values()))
    block.data['_cell_formula_units_Z'] = '1'
    writer.write_file(cif)
    normalize_cif(cif, material / 'resolved.normalized.cif', material / 'resolved.structure_contract.json')
    normalized = Structure.from_file(material / 'resolved.normalized.cif')
    if len(normalized) != len(structure) or not StructureMatcher(
        ltol=1e-7, stol=1e-6, angle_tol=1e-5, primitive_cell=False, scale=False
    ).fit(structure, normalized):
        raise ValueError(f'resolved CIF changed the candidate geometry: {source}')
    receipt.write_text(json.dumps(payload, indent=2) + '\n')


def build_planned_model(material):
    material = Path(material).resolve()
    record = selection(material)
    if json.loads((material / 'disorder_selection.json').read_text()) != record:
        raise ValueError('Candidate/ordering plan changed after preparation')
    build_model(material, material / record['source']['filename'])


def finalize(material):
    material = Path(material).resolve()
    manifest = material / 'runtime_manifest.json'
    payload = json.loads(manifest.read_text())
    payload['disorder_selection_sha256'] = digest(material / 'disorder_selection.json')
    payload['mapping_sha256'] = digest(material / 'model.xyz.atom_mapping.csv')
    manifest.write_text(json.dumps(payload, indent=2) + '\n')
    verify(material)


def verify(material):
    from postprocess_md.density_reference import load_density_reference
    material = Path(material).resolve()
    receipt = material / 'disorder_selection.json'
    if json.loads(receipt.read_text()) != selection(material):
        raise ValueError('candidate selection changed or legacy three-configuration layout')
    manifest = json.loads((material / 'runtime_manifest.json').read_text())
    if digest(receipt) != manifest['disorder_selection_sha256']:
        raise ValueError('disorder selection hash mismatch')
    if digest(material / 'model.xyz') != manifest['model_xyz_sha256']:
        raise ValueError('model hash mismatch')
    contract = manifest['structure_contract']
    if digest(material / contract['filename']) != contract['sha256']:
        raise ValueError('structure contract hash mismatch')
    if digest(material / 'model.xyz.atom_mapping.csv') != manifest['mapping_sha256']:
        raise ValueError('mapping hash mismatch')
    if load_policy(material) is None:
        raise ValueError('candidate_0 production requires the ordered adaptive-repeat policy')
    reference = load_density_reference(material)
    selected = selection(material)
    if 'ordering_receipt' in selected:
        _, plan = load_plan(material, material / selected['source']['filename'])
        if (len(reference['model_species']) != plan['md_atom_count'] or not np.array_equal(
                reference['supercell_transform'], plan['reference_to_md_matrix'])):
            raise ValueError('Prepared model differs from recorded ordering/MD plan')
    if len(reference['model_species']) != manifest['structure']['atom_count']:
        raise ValueError('atom count mismatch')
    ion = next((part for part in reversed(material.parts[:-1]) if part in {'Li', 'Na'}), None)
    if ion is not None and reference['model_species'].count(ion) != manifest['structure']['mobile_count']:
        raise ValueError('mobile count mismatch')
    for case in ('0', '1', '2'):
        if (material / case / 'model.xyz').exists() or (material / case / 'model.xyz.atom_mapping.csv').exists():
            raise ValueError('case-specific model/mapping is invalid for shared candidate_0 production')
        for directory in (material / case).iterdir():
            if not directory.is_dir() or not directory.name.isdigit():
                continue
            model = directory / 'model.xyz'
            if model.resolve() == material / 'model.xyz':
                continue
            if not (material / 'temperature_exploration.json').exists():
                raise ValueError('all repeats must use the shared candidate_0 model')
            from temperature_exploration import validate_restart
            if not model.exists() and (directory / 'equilibration/model.xyz').resolve() == material / 'model.xyz':
                continue
            stage = json.loads((directory / 'stage_input.json').read_text())
            equil = directory / 'equilibration'
            if ((equil / 'model.xyz').resolve() != material / 'model.xyz'
                    or model.resolve() != (equil / 'restart.xyz').resolve()
                    or digest(model) != stage['source_sha256']):
                raise ValueError('production must continue the recorded shared-model equilibration')
            validate_restart(material / 'model.xyz', model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'build_planned_model', 'finalize', 'verify'])
    parser.add_argument('material', type=Path)
    args = parser.parse_args()
    globals()[args.action](args.material)
