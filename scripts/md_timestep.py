"""Opt-in 1 fs retry, preserving physical durations and sampling windows."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def timestep(material):
    path = Path(material) / 'md_timestep.json'
    if not path.exists():
        return 2
    record = json.loads(path.read_text())
    if record.get('schema') != 'dpa4c-1fs-retry-v1' or record.get('timestep_fs') != 1:
        raise ValueError('Invalid material timestep record')
    return 1


def rescale(text, dt):
    """Convert a canonical 2 fs input, keeping correlation sample counts fixed."""
    if dt == 2:
        return text
    if dt != 1:
        raise ValueError('Only 1 and 2 fs are supported')
    lines = []
    source = [line.split()[1] for line in text.splitlines()
              if line.split() and line.split()[0] == 'time_step']
    if source != ['2']:
        raise ValueError('Rescaling requires exactly one canonical 2 fs timestep')
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith('#'):
            lines.append(line)
            continue
        key = fields[0]
        indices = []
        if key == 'time_step':
            fields[1] = '1'
        elif key in ('run', 'dump_thermo', 'dump_restart', 'dump_xyz', 'compute_msd', 'compute_dos'):
            indices = [1]
            if 'save_every' in fields:
                indices.append(fields.index('save_every') + 1)
        elif key == 'compute_rdf':
            indices = [3]
        elif key == 'ensemble':
            if fields[1] != 'nvt_bdp':
                raise ValueError('Retry supports the production NVT BDP ensemble only')
            indices = [4]  # GPUMD coupling time is expressed in timesteps.
        for index in indices:
            fields[index] = str(int(fields[index]) * 2)
        lines.append(' '.join(fields))
    return '\n'.join(lines) + '\n'


def _atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name, delete=False) as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')
        temporary = handle.name
    os.replace(temporary, path)


def enable_stability_retry(material, report_path):
    """Switch a fresh material to 1 fs only after a valid 2 fs stability failure."""
    material = Path(material).resolve()
    report_path = Path(report_path).resolve()
    if report_path != (material / 'smoke_status.json').resolve():
        raise ValueError('Stability retry requires this material’s smoke_status.json')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    stability_reasons = {
        'tail_mean_temperature_above_5000K',
        'tail_mean_frame_max_stress_above_100GPa',
        'tail_mean_frame_max_force_above_20eV_A',
    }
    reasons = set(filter(None, report.get('reason', '').split(',')))
    if (report.get('schema') != 'dpa4c-md-smoke-v5'
            or report.get('status') != 'unstable_md'
            or report.get('protocol', {}).get('timestep_fs') != 2
            or not reasons or not reasons <= stability_reasons):
        raise ValueError('Only a complete 2 fs smoke failing a stability threshold can trigger 1 fs')
    retry_path = material / 'md_timestep.json'
    if retry_path.exists():
        raise ValueError('A timestep retry is already recorded')

    exploration_path = material / 'temperature_exploration.json'
    state = json.loads(exploration_path.read_text(encoding='utf-8'))
    if (state.get('schema') != 'dpa4c-temperature-exploration-v1'
            or state.get('status') != 'prepared' or state.get('results')):
        raise ValueError('The 1 fs retry must precede temperature exploration')
    if any(any((material / case).rglob('stage_input.json')) for case in ('0', '1', '2')):
        raise ValueError('The 1 fs retry must precede all equilibration and production stages')

    manifest_path = material / 'runtime_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    protocol = manifest.get('temperature_protocol')
    if not isinstance(protocol, dict):
        protocol = dict(schema='dpa4c-temperature-exploration-v1',
                        mode=state.get('mode'),
                        temperature_bounds_K=[800, 1300] if state.get('mode') == 'high_temperature_supplement' else [400, 1300],
                        production_initial_state='same-repeat equilibration/restart.xyz')
        manifest['temperature_protocol'] = protocol
    if (protocol.get('timestep_fs') != 2
            or protocol.get('equilibration_steps') != 20000
            or protocol.get('production_steps') != 200000):
        raise ValueError('Runtime manifest does not describe the canonical 2 fs protocol')
    if protocol.get('production_initial_state') != 'same-repeat equilibration/restart.xyz':
        raise ValueError('Runtime manifest does not bind production to its equilibration restart')

    report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
    retry = dict(schema='dpa4c-1fs-retry-v1', timestep_fs=1,
                 trigger='2 fs material smoke failed a stability threshold',
                 trigger_reasons=sorted(reasons), smoke_report_sha256=report_hash)
    protocol.update(timestep_fs=1, equilibration_steps=40000, production_steps=400000)
    state.update(timestep_fs=1, equilibration_steps=40000, production_steps=400000)
    _atomic_json(retry_path, retry)
    _atomic_json(manifest_path, manifest)
    _atomic_json(exploration_path, state)
    sync_supplement_receipt(material)
    return retry


def sync_supplement_receipt(material):
    """Record the bounded timestep retry in an existing supplement receipt."""
    material = Path(material).resolve()
    receipt_path = material / 'high_temperature_supplement.json'
    retry_path = material / 'md_timestep.json'
    if not receipt_path.is_file() or not retry_path.is_file():
        return
    retry = json.loads(retry_path.read_text(encoding='utf-8'))
    manifest_path = material / 'runtime_manifest.json'
    state_path = material / 'temperature_exploration.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    state = json.loads(state_path.read_text(encoding='utf-8'))
    protocol = manifest.get('temperature_protocol', {})
    if (retry.get('schema') != 'dpa4c-1fs-retry-v1' or retry.get('timestep_fs') != 1
            or state.get('timestep_fs') != 1 or state.get('equilibration_steps') != 40000
            or state.get('production_steps') != 400000
            or protocol.get('timestep_fs') != 1 or protocol.get('equilibration_steps') != 40000
            or protocol.get('production_steps') != 400000):
        raise ValueError('Incomplete 1 fs stability-retry provenance')
    report_path = material / 'smoke_status.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
    if (report.get('schema') != 'dpa4c-md-smoke-v5'
            or report.get('protocol', {}).get('timestep_fs') not in (1, 2)
            or (report_hash != retry['smoke_report_sha256']
                and report['protocol']['timestep_fs'] != 1)):
        raise ValueError('Smoke report is inconsistent with the recorded stability retry')

    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    prepared = receipt.setdefault('prepared_sha256', {})
    prepared.update({name: hashlib.sha256((material / name).read_bytes()).hexdigest()
                     for name in ('runtime_manifest.json', 'md_timestep.json', 'smoke_status.json')})
    if receipt.get('layout') == 'in_place':
        for name in ('runtime_manifest.json', 'md_timestep.json', 'smoke_status.json'):
            digest = hashlib.sha256((material / name).read_bytes()).hexdigest()
            receipt.setdefault('source_evidence_sha256', {})[name] = digest
            receipt.setdefault('source_structure_sha256', {})[name] = digest
    receipt['stability_retry'] = dict(trigger_smoke_sha256=retry['smoke_report_sha256'],
                                      current_smoke_sha256=report_hash,
                                      status=report.get('status'))
    _atomic_json(receipt_path, receipt)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'retry-after-smoke':
        enable_stability_retry(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == 'sync-supplement-receipt':
        sync_supplement_receipt(sys.argv[2])
    else:
        material, filename = map(Path, sys.argv[1:])
        filename.write_text(rescale(filename.read_text(), timestep(material)))
