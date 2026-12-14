"""Independent original-CIF composition checks, before and after ordering."""
from hashlib import sha256
from pathlib import Path

from pymatgen.core import Composition
from pymatgen.io.cif import CifParser, str2float

from .occupancy import _composition_ratio_errors

TOLERANCE = 0.05


def source_composition(path, structure=None, target_amounts=None):
    # Reuse the upstream-compatible syntax repairs and occupancy interpretation.
    from order_disordered_fast import (
        _read_repaired_cif_text, _parse_cif_structure, _parse_cif_atom_site_target_amounts,
    )
    path = Path(path)
    text = _read_repaired_cif_text(path)
    blocks = CifParser.from_str(text).as_dict()
    if len(blocks) != 1:
        raise ValueError('Original CIF must contain exactly one structure block')
    block = next(iter(blocks.values()))
    formula = block.get('_chemical_formula_sum')
    if not formula:
        raise ValueError('Original CIF is missing _chemical_formula_sum')
    declared = Composition(formula).element_composition.get_el_amt_dict()
    if not declared or any(v <= 0 for v in declared.values()):
        raise ValueError('Original CIF formula must contain positive element amounts')
    if structure is None:
        structure = _parse_cif_structure(path, show_warnings=False)
    parsed = structure.composition.element_composition.get_el_amt_dict()
    if target_amounts is None:
        target_amounts = _parse_cif_atom_site_target_amounts(path, text)
    target = {k: v for k, v in (target_amounts or parsed).items() if v > 0}
    for label, amounts in [('coordinates', parsed), ('site occupancies', target)]:
        missing = sorted(set(declared) - {k for k, v in amounts.items() if v > 0})
        extra = sorted(set(amounts) - set(declared))
        if missing or extra:
            raise ValueError(f'Original CIF formula/{label} element mismatch: missing={missing}, extra={extra}')
    formula_check = _composition_ratio_errors(target, declared)
    z = str2float(block['_cell_formula_units_Z']) if '_cell_formula_units_Z' in block else None
    return {'schema': 'dpa4c-source-composition-v1',
            'source_cif': {'filename': str(path.resolve()), 'sha256': sha256(path.read_bytes()).hexdigest()},
            'declared_formula': formula, 'formula_units_z': z,
            'declared_formula_amounts': declared, 'source_site_amounts': target,
            'parsed_site_amounts': parsed, 'candidate_relative_tolerance': TOLERANCE,
            'site_vs_declared_formula': formula_check,
            'declared_formula_ratio_status': 'within_tolerance' if formula_check['max_relative_error'] <= TOLERANCE else 'differs_from_site_occupancies',
            'target_basis': 'original CIF site multiplicities/occupancies; declared formula checked independently'}


def candidate_composition(structure, source):
    actual = structure.composition.element_composition.get_el_amt_dict()
    check = _composition_ratio_errors(actual, source['source_site_amounts'])
    if check['missing_symbols'] or check['extra_symbols'] or check['max_relative_error'] > TOLERANCE + 1e-8:
        raise ValueError(f'Candidate composition differs from original CIF sites: {check}')
    return {'candidate_amounts': actual, 'candidate_vs_original_sites': check,
            'candidate_vs_declared_formula': _composition_ratio_errors(actual, source['declared_formula_amounts']),
            'status': 'passed'}


def original_cif(material, candidate, ordering_receipt=None):
    material, candidate = Path(material), Path(candidate)
    if ordering_receipt is not None:
        source = ordering_receipt['source_cif']
        recorded = Path(source['filename'])
        local = material / recorded.name
        path = local if local.exists() else recorded
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Original CIF missing or hash changed since ordering')
        return path
    stem = candidate.name.removesuffix('.candidate_0.vasp')
    named = material / (stem + '.cif')
    if named.is_file():
        return named
    sources = [p for p in material.glob('*.cif') if not p.name.startswith('resolved')]
    if len(sources) != 1:
        raise ValueError('Exactly one original CIF is required for independent candidate composition validation')
    return sources[0]
