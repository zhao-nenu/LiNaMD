#!/usr/bin/env python3
"""Fail closed before reusing or processing a GPUMD production segment."""
import argparse
import json
import re
import shlex
from pathlib import Path

import numpy as np


def expected_xyz_contract(run: Path, filename: str) -> dict | None:
    """Return declared XYZ frame and atom counts, or None for standalone XYZ input."""
    run = Path(run)
    run_input = run / 'run.in'
    if not run_input.is_file():
        return None
    commands = [shlex.split(line, comments=True) for line in run_input.read_text().splitlines()]
    runs = [row for row in commands if row and row[0] == 'run']
    dumps = [row for row in commands if row and row[0] == 'dump_xyz'
             and len(row) >= 3 and Path(row[2]).name == Path(filename).name]
    if not dumps:
        return None
    if len(runs) != 1 or len(dumps) != 1:
        raise ValueError(f'Expected one run and one dump_xyz {filename}: {run}')
    steps, interval = int(runs[0][1]), int(dumps[0][1])
    if steps <= 0 or interval <= 0 or steps < interval:
        raise ValueError(f'Invalid trajectory sampling protocol: {run}')
    model = run / 'model.xyz'
    if not model.is_file():
        raise ValueError(f'Missing model.xyz for trajectory validation: {run}')
    with model.open() as handle:
        atoms = int(handle.readline())
    if atoms <= 0:
        raise ValueError(f'Invalid model atom count: {run}')
    return {'frames': steps // interval, 'atoms': atoms}


def validate_dump_npz(run: Path) -> dict:
    run = Path(run)
    expected = expected_xyz_contract(run, 'dump.xyz')
    if expected is None:
        raise ValueError(f'run.in does not declare dump.xyz: {run}')
    try:
        from compress_trajectory import validate_npz
    except ImportError:
        from .compress_trajectory import validate_npz
    return validate_npz(run / 'dump.npz', expected_frames=expected['frames'], expected_atoms=expected['atoms'])


def validate_high_density_summary(run: Path) -> dict:
    run = Path(run)
    expected = expected_xyz_contract(run, 'temp.xyz')
    if expected is None:
        raise ValueError(f'run.in does not declare temp.xyz: {run}')
    summary = json.loads((run / 'postprocess/migration_run_summary.json').read_text())
    atom_count = summary.get('atom_count')
    if atom_count is None and isinstance(summary.get('per_atom_dynamics'), dict):
        atom_count = summary['per_atom_dynamics'].get('atom_count')
    if summary.get('frame_count') != expected['frames'] or atom_count != expected['atoms']:
        raise ValueError(f'High-density output does not cover the declared trajectory: {run}')
    return {'status': 'complete', 'frames': expected['frames'], 'atoms': expected['atoms']}


def check_complete(run: Path) -> dict:
    run = Path(run)
    commands = [line.split('#', 1)[0].split() for line in (run / 'run.in').read_text().splitlines()]

    def value(key):
        rows = [row for row in commands if row and row[0] == key]
        if len(rows) != 1:
            raise ValueError(f'Expected one {key} command: {run}')
        return rows[0]

    steps = int(value('run')[1])
    interval = int(value('dump_thermo')[1])
    correlation = int(value('compute_msd')[2])
    if min(steps, interval, correlation) <= 0 or steps < interval:
        raise ValueError(f'Invalid production intervals: {run}')
    log = run / 'gpumd.log'
    with log.open('rb') as handle:
        handle.seek(max(0, log.stat().st_size - 8192))
        tail = handle.read().decode(errors='replace')
    if 'Finished running GPUMD.' not in tail or not re.search(rf'(?<!\d){steps} steps completed\.', tail):
        raise ValueError(f'MD did not finish {steps} steps: {run}')
    thermo = np.loadtxt(run / 'thermo.out', ndmin=2)
    msd = np.loadtxt(run / 'msd.out', ndmin=2)
    if thermo.shape[0] != steps // interval or thermo.shape[1] < 18 or not np.isfinite(thermo).all():
        raise ValueError(f'Incomplete or invalid thermo.out: {run}')
    if msd.shape[0] != correlation or msd.shape[1] < 4 or not np.isfinite(msd).all():
        raise ValueError(f'Incomplete or invalid msd.out: {run}')
    if not np.all(np.diff(msd[:, 0]) > 0):
        raise ValueError(f'Non-increasing MSD lag times: {run}')
    return {'status': 'complete', 'steps': steps, 'thermo_rows': len(thermo), 'msd_rows': len(msd)}


def md_complete(run: Path) -> bool:
    try:
        check_complete(run)
    except (OSError, ValueError, IndexError):
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--allow-empty', action='store_true', help='Permit a fresh run with no production outputs')
    parser.add_argument('--validate-dump-npz', action='store_true')
    parser.add_argument('--validate-high-density', action='store_true')
    args = parser.parse_args()
    outputs = ('gpumd.log', 'thermo.out', 'msd.out', 'cond.dat', 'temp.xyz', 'dump.xyz', 'dump.npz', 'postprocess')
    if args.allow_empty and not any((args.run / name).exists() for name in outputs):
        return 0
    try:
        result = check_complete(args.run)
        if args.validate_dump_npz:
            result['dump_npz'] = validate_dump_npz(args.run)
        if args.validate_high_density:
            result['high_density'] = validate_high_density_summary(args.run)
        print(json.dumps(result))
    except (OSError, ValueError, IndexError) as exc:
        parser.exit(1, f'Incomplete GPUMD segment; preserve outputs and recover explicitly: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
