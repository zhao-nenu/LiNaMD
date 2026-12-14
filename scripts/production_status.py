#!/usr/bin/env python3
"""Publish consistent scientific status and separate process execution evidence."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from classify_700k_screen import atomic_text, publish_status
from temperature_exploration import in_place_supplement


def override_status(material, root_status, icsd_id, status, reason, source=None):
    stem = 'high_temperature_screen_status' if in_place_supplement(material) else 'screen_status'
    if in_place_supplement(material):
        root_status = root_status.with_name('high_temperature_screen_status.tsv')
    path = source or material / f'{stem}.json'
    result = json.loads(path.read_text()) if path.exists() else {'cases': {}}
    previous = {'status': result.get('status'), 'reason': result.get('reason')}
    result.update({'ICSD-ID': icsd_id, 'status': status, 'reason': reason,
                   'previous_screen': previous, 'updated_at': datetime.now().astimezone().isoformat()})
    if source is not None:
        result['source_screen'] = str(source.resolve())
    publish_status(material, result, root_status, stem=stem)
    return result


def execution(material, phase, exit_code):
    if in_place_supplement(material):
        phase = 'high_temperature_supplement'
    scientific = material / ('high_temperature_screen_status.json'
        if in_place_supplement(material) else 'screen_status.json')
    result = json.loads(scientific.read_text()) if scientific.exists() else {}
    record = {'job_id': os.environ.get('SLURM_JOB_ID'), 'phase': phase,
              'recorded_at': datetime.now().astimezone().isoformat(), 'process_exit_code': exit_code,
              'process_state': 'running' if exit_code is None else ('exited_zero' if exit_code == 0 else 'failed_or_interrupted'),
              'scientific_status': result.get('status', 'not_classified'),
              'scheduler_state': 'not_queried',
              'note': 'Process exit zero is not scientific acceptance; scheduler accounting is authoritative for TIMEOUT/CANCELLED.'}
    atomic_text(material / f'execution_status_{phase}.json', json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['override', 'reconcile', 'execution'])
    parser.add_argument('material', type=Path)
    parser.add_argument('--root-status', type=Path)
    parser.add_argument('--icsd-id')
    parser.add_argument('--status')
    parser.add_argument('--reason')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--phase', default='first_pass')
    parser.add_argument('--exit-code', type=int)
    args = parser.parse_args()
    if args.mode == 'override':
        if not all((args.root_status, args.icsd_id, args.status, args.reason)):
            parser.error('override requires root-status, icsd-id, status and reason')
        override_status(args.material, args.root_status, args.icsd_id, args.status, args.reason, args.source)
    elif args.mode == 'reconcile':
        result = json.loads((args.material / 'screen_status.json').read_text())
        publish_status(args.material, result, args.root_status)
    else:
        execution(args.material, args.phase, args.exit_code)


if __name__ == '__main__':
    main()
