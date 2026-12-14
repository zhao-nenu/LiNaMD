"""Temperature selection for the 400–1300 K production exploration.

The caller supplies completed temperature verdicts, after equilibration and
production gates. Repeats do not count as additional temperature points.
"""

VERDICTS = {'eligible', 'non_diffusive', 'melted', 'unresolved'}

SCHEMA = 'dpa4c-temperature-exploration-v1'
FILENAME = 'temperature_exploration.json'
SUPPLEMENT_MODE = 'high_temperature_supplement'
SUPPLEMENT_TEMPERATURES = tuple(range(800, 1301, 100))


def next_temperature(results: dict[int, str]) -> int | None:
    """Return the next unvisited temperature, or None when exploration is done.

    Unresolved evidence must be resolved by the caller before more MD is run.
    This function neither reads nor changes production output.
    """
    if any(t not in range(400, 1301, 100) for t in results):
        raise ValueError('Temperature must be on the 400–1300 K, 100 K grid')
    if any(v not in VERDICTS for v in results.values()):
        raise ValueError('Unknown temperature verdict')
    if 'unresolved' in results.values():
        raise ValueError('Resolve inconclusive or failed evidence before continuing')
    if 700 not in results:
        return 700

    if results[700] != 'melted':
        if 1000 not in results:
            return 1000
        ceiling = 1000
        if results[1000] != 'melted':
            if 1300 not in results:
                return 1300
            ceiling = 1300
        if sum(v == 'eligible' for v in results.values()) < 3:
            for temperature in range(ceiling - 100, 700, -100):
                if temperature not in results:
                    return temperature

    if results[700] == 'non_diffusive':
        return None
    for temperature in (600, 500, 400):
        if temperature not in results:
            return temperature
        if results[temperature] == 'non_diffusive':
            return None
    return None


def next_supplement_temperature(results: dict[int, str]) -> int | None:
    """Explore 1000/1300 K, retreating after melting and never below 800 K."""
    if any(t not in SUPPLEMENT_TEMPERATURES for t in results):
        raise ValueError('Supplement temperature must be on the 800–1300 K, 100 K grid')
    if any(v not in VERDICTS for v in results.values()):
        raise ValueError('Unknown temperature verdict')
    if 'unresolved' in results.values():
        raise ValueError('Resolve inconclusive or failed evidence before continuing')
    if 1000 not in results:
        return 1000
    # Melting at 1000 K closes the hotter branch entirely.
    ceiling = 1000 if results[1000] == 'melted' else 1300
    for temperature in range(ceiling, 799, -100):
        if temperature not in results:
            return temperature
        if results[temperature] != 'melted':
            return None
    return None


def load_state(material):
    import json
    state = json.loads((material / FILENAME).read_text())
    if state.get('schema') != SCHEMA:
        raise ValueError('Unsupported exploration schema')
    from md_timestep import timestep
    dt = timestep(material)
    if (state.get('timestep_fs') != dt
            or state.get('equilibration_steps') != 40000 // dt
            or state.get('production_steps') != 400000 // dt):
        raise ValueError('Exploration timing does not match material timestep')
    if state.get('mode') not in (None, SUPPLEMENT_MODE):
        raise ValueError('Unsupported exploration mode')
    if state.get('mode') == SUPPLEMENT_MODE:
        if (state.get('temperatures_K') != list(SUPPLEMENT_TEMPERATURES)
                or state.get('anchors_K') != [1000, 1300]
                or state.get('minimum_fit_points') is not None):
            raise ValueError('Invalid high-temperature supplement protocol')
        if any(int(t) not in SUPPLEMENT_TEMPERATURES for t in state['results']):
            raise ValueError('Supplement results cannot contain temperatures outside 800–1300 K')
    return state


def _timing(material):
    from md_timestep import timestep
    dt = timestep(material)
    return dict(timestep_fs=dt, equilibration_steps=40000 // dt,
                production_steps=400000 // dt)


def planned_temperatures(material):
    """Return the permitted grid; the selector decides which points are visited."""
    return tuple(sorted(load_state(material)['temperatures_K'], reverse=True))


def next_for_state(state, results):
    if state.get('mode') == SUPPLEMENT_MODE:
        return next_supplement_temperature(results)
    return next_temperature(results)


def validate_temperature(material, temperature):
    state = load_state(material)
    if state.get('mode') == SUPPLEMENT_MODE and temperature not in SUPPLEMENT_TEMPERATURES:
        raise ValueError('Supplement temperature must be on the 800–1300 K, 100 K grid')
    return state


def initialize(material):
    """Enable the new protocol only on materials without legacy MD outputs."""
    import json
    from pathlib import Path
    from classify_700k_screen import atomic_text
    material = Path(material)
    path = material / FILENAME
    timing = _timing(material)
    if path.exists():
        state = json.loads(path.read_text())
        if state.get('schema') != SCHEMA:
            raise ValueError('Unsupported exploration schema')
        if any(state.get(key) != value for key, value in timing.items()):
            started = any(stage.is_file() for case in ('0', '1', '2')
                          for stage in (material / case).rglob('stage_input.json')) or bool(state.get('results'))
            if state.get('status') != 'prepared' or started:
                raise ValueError('Cannot change timestep after temperature exploration has started')
            state.update(timing)
            atomic_text(path, json.dumps(state, indent=2) + '\n')
        load_state(material)
        return
    if any(material.glob('[012]/*/gpumd.log')):
        return
    state = dict(schema=SCHEMA, **timing, temperatures_K=list(range(400, 1301, 100)),
                 minimum_fit_points=3, results={}, status='prepared')
    atomic_text(path, json.dumps(state, indent=2) + '\n')


def initialize_high_temperature_supplement(material, *, in_place=False):
    """Enable high-temperature MD, optionally alongside preserved legacy runs."""
    import json
    from pathlib import Path
    from classify_700k_screen import atomic_text
    material = Path(material)
    path = material / FILENAME
    if path.exists():
        if load_state(material).get('mode') != SUPPLEMENT_MODE:
            raise ValueError('Cannot convert an existing exploration; use a new run directory')
        load_results(material)
        return
    outputs = ('gpumd.log', 'thermo.out', 'msd.out', 'cond.dat', 'dump.xyz',
               'dump.npz', 'temp.xyz', 'restart.xyz', 'conductivity_quality.json')
    runs = [run for run in material.glob('[012]/*') if run.is_dir()
            and (not in_place or not run.name.isdigit() or int(run.name) > 700)]
    if any(any(run.rglob(name)) for run in runs for name in outputs):
        raise ValueError('Supplement requires a fresh material without MD outputs')
    timing = _timing(material)
    state = dict(schema=SCHEMA, mode=SUPPLEMENT_MODE, **timing,
                 temperatures_K=list(SUPPLEMENT_TEMPERATURES), anchors_K=[1000, 1300],
                 minimum_fit_points=None, results={}, status='prepared')
    if in_place:
        state['layout'] = 'in_place'
    atomic_text(path, json.dumps(state, indent=2) + '\n')


def in_place_supplement(material):
    import json
    from pathlib import Path
    path = Path(material) / FILENAME
    if not path.exists():
        return False
    state = json.loads(path.read_text())
    return state.get('mode') == SUPPLEMENT_MODE and state.get('layout') == 'in_place'


def digest(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host_gate(run):
    """An independent host gate, with missing/ambiguous evidence unresolved."""
    import classify_700k_screen as screen
    from gpumd_completion import check_complete
    check_complete(run)
    args = screen.parse_args([str(run.parent), '--icsd-id', 'host'])
    metrics = screen.host_metrics(run.parent, temp=run.name, mobile_group=0,
        fit_start_ps=args.fit_start_ps, fit_end_ps=args.fit_end_ps,
        alpha_window_fraction=args.alpha_window_fraction,
        alpha_min_points=args.alpha_min_points)
    keys = ('host_diffusion_r2', 'host_diffusive_alpha_min', 'host_diffusive_alpha_max',
            'host_diffusive_alpha_std_max', 'host_msd_slope_min', 'host_flat_alpha_max')
    thresholds = {key: getattr(args, key) for key in keys}
    label = screen.classify_host_case(metrics, **thresholds)
    return dict(classification=label, metrics=metrics, thresholds=thresholds,
                verdict={'diffusive': 'melted', 'flat': 'not_melted',
                         'ambiguous': 'not_melted'}.get(label, 'unresolved'))


def validate_restart(source, restart):
    import numpy as np
    from postprocess_md.gpumd_io import _read_extended_xyz
    original, = _read_extended_xyz(source)
    continued, = _read_extended_xyz(restart)
    if original['species'] != continued['species'] or original.get('group') != continued.get('group'):
        raise ValueError('Restart changed atom species/order or groups')
    # GPUMD restart lattice values use six significant digits (%g).
    # Allow their rounding error without accepting a physical cell change.
    if not np.allclose(original['cell'], continued['cell'], rtol=5e-6, atol=1e-8):
        raise ValueError('NVT restart changed cell')
    for field in ('position', 'velocity'):
        if field not in continued or not np.isfinite(continued[field]).all():
            raise ValueError(f'Restart missing finite {field}')


def prepare_segment(material, case, temperature, stage):
    """Write only fresh inputs; reject changed inputs on restart."""
    import json
    from pathlib import Path
    from classify_700k_screen import atomic_text
    material = Path(material).resolve()
    validate_temperature(material, temperature)
    run = material / str(case) / str(temperature)
    equil = run / 'equilibration'
    target = equil if stage == 'equilibration' else run
    target.mkdir(parents=True, exist_ok=True)
    source = material / 'model.xyz' if stage == 'equilibration' else equil / 'restart.xyz'
    if stage == 'production':
        if host_gate(equil)['verdict'] != 'not_melted':
            raise ValueError('Equilibration host gate did not pass')
        validate_restart(material / 'model.xyz', source)
    seed = (22, 42, 97)[int(case)]
    lines = ['potential dp_settings.txt potential.pt2', 'time_step 2']
    if stage == 'equilibration':
        lines.append(f'velocity {temperature} seed {seed}')
    lines += [f'ensemble nvt_bdp {temperature} {temperature} 200', 'dump_thermo 1000']
    if stage == 'equilibration':
        lines += ['dump_restart 20000', 'compute_msd 10 1000 all_groups 0 save_every 20000', 'run 20000']
    else:
        # Use the existing production observables and cadence, but keep restart velocities.
        lines += ['dump_restart 50000',
                  'dump_xyz 100 dump.xyz precision double force group_labels',
                  'dump_xyz 20 temp.xyz precision double velocity group_labels unwrapped_position',
                  'compute_msd 10 2000 all_groups 0 save_every 200000',
                  'compute_rdf 10.0 200 1000',
                  'compute_dos 2 2000 100.0 group 0 -1 num_dos_points 500', 'run 200000']
    from md_timestep import rescale, timestep
    text = rescale('\n'.join(lines) + '\n', timestep(material))
    manifest = json.loads((material / 'runtime_manifest.json').read_text())
    import os
    runtime = {
        'potential.pt2': Path(os.environ['POTENTIAL_FILE']).resolve(),
        'dp_settings.txt': Path(os.environ['DP_SETTINGS_FILE']).resolve(),
    }
    if digest(runtime['potential.pt2']) != manifest['runtime_model']['sha256']:
        raise ValueError('Runtime model hash mismatch')
    if digest(runtime['dp_settings.txt']) != manifest['type_map']['sha256']:
        raise ValueError('Type map hash mismatch')
    if digest(material / 'model.xyz') != manifest['model_xyz_sha256']:
        raise ValueError('Initial model hash mismatch')
    receipt = dict(schema=SCHEMA, stage=stage, temperature_K=int(temperature), case=str(case),
                   source=str(source), source_sha256=digest(source),
                   runtime_manifest_sha256=digest(material / 'runtime_manifest.json'),
                   run_input=text)
    receipt_path = target / 'stage_input.json'
    if receipt_path.exists():
        if json.loads(receipt_path.read_text()) != receipt:
            raise ValueError('Stage provenance changed; use a new run directory')
        if (target / 'run.in').read_text() != text or digest(target / 'model.xyz') != receipt['source_sha256']:
            raise ValueError('Stage inputs changed')
        for name, path in runtime.items():
            if digest(target / name) != digest(path):
                raise ValueError(f'Stage runtime changed: {name}')
        return
    if any((target / n).exists() for n in ('gpumd.log', 'thermo.out', 'msd.out', 'cond.dat')):
        raise ValueError('Legacy/unrecorded output cannot be mixed into exploration')
    for name, path in {'model.xyz': source, **runtime}.items():
        link = target / name
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise ValueError(f'Refuse to replace existing regular file: {link}')
        link.symlink_to(path)
    atomic_text(target / 'run.in', text)
    atomic_text(receipt_path, json.dumps(receipt, indent=2) + '\n')


def case_verdict(run):
    import json
    equil = host_gate(run / 'equilibration')
    result = {'equilibration': equil}
    if equil['verdict'] != 'not_melted':
        return dict(result, verdict=equil['verdict'])
    production = host_gate(run)
    result['production'] = production
    if production['verdict'] != 'not_melted':
        return dict(result, verdict=production['verdict'])
    quality = json.loads((run / 'conductivity_quality.json').read_text())
    for name, expected in quality['input_sha256'].items():
        if digest(run / name) != expected:
            raise ValueError('Stale conductivity quality evidence')
    result['transport'] = quality
    if quality['eligible_for_arrhenius']:
        return dict(result, verdict='eligible')
    alpha = quality['mobile'].get('alpha')
    # The existing adaptive policy uses alpha < 0.85 for no significant diffusion.
    if alpha is not None and alpha < 0.85:
        return dict(result, verdict='non_diffusive')
    return dict(result, verdict='unresolved')


def record_temperature(material, temperature, cases):
    import json
    from classify_700k_screen import atomic_text
    path = material / FILENAME
    state = validate_temperature(material, temperature)
    results = {str(case): case_verdict(material / str(case) / str(temperature)) for case in cases}
    labels = [r['verdict'] for r in results.values()]
    verdict = labels[0] if len(set(labels)) == 1 else 'unresolved'
    # A detected melting event in any performed repeat excludes this temperature.
    if 'melted' in labels:
        verdict = 'melted'
    if set(map(str, cases)) == {'0'} and verdict == 'non_diffusive':
        from adaptive_repeat import record_case0_non_diffusive
        record_case0_non_diffusive(material, temperature)
    if set(map(str, cases)) == {'0', '1', '2'} and verdict in ('eligible', 'non_diffusive'):
        from adaptive_repeat import decide_cases
        # Commit adaptive evidence before advancing the temperature cursor.
        # An interruption can replay this idempotent decision without skipping it.
        decide_cases(material, temperature)
    evidence = {}
    for case in cases:
        run = material / str(case) / str(temperature)
        for folder in (run, run / 'equilibration'):
            for name in ('stage_input.json', 'run.in', 'model.xyz', 'gpumd.log', 'msd.out',
                         'thermo.out', 'restart.xyz', 'conductivity_quality.json'):
                file = folder / name
                if file.is_file():
                    evidence[str(file.relative_to(material))] = digest(file)
    state['results'][str(temperature)] = dict(verdict=verdict, cases=results, evidence_sha256=evidence)
    state['status'] = 'unresolved' if verdict == 'unresolved' else 'exploring'
    atomic_text(path, json.dumps(state, indent=2, allow_nan=False) + '\n')
    write_conductivity_table(material, state)
    return verdict


def write_conductivity_table(material, state):
    import csv
    import io
    from classify_700k_screen import atomic_text
    output = io.StringIO()
    writer = csv.writer(output, delimiter='\t')
    writer.writerow(['temperature_K', 'case', 'verdict', 'sigma_estimate_mS_cm', 'sigma_accepted_mS_cm'])
    for temperature, item in sorted(state['results'].items(), key=lambda pair: int(pair[0])):
        for case, result in item['cases'].items():
            estimate = result.get('transport', {}).get('sigma_estimate_mS_cm')
            accepted = estimate if item['verdict'] == 'eligible' and result['verdict'] == 'eligible' else None
            writer.writerow([temperature, case, result['verdict'], estimate, accepted])
    atomic_text(material / 'exploration_conductivity.tsv', output.getvalue())


def load_results(material):
    state = load_state(material)
    for item in state['results'].values():
        for name, expected in item['evidence_sha256'].items():
            if digest(material / name) != expected:
                raise ValueError(f'Exploration evidence changed: {name}')
    return {int(t): item['verdict'] for t, item in state['results'].items()}


def publish_exploration_summary(material, state):
    from classify_700k_screen import publish_status
    results = state['results']
    melted = sorted((int(t) for t, item in results.items() if item['verdict'] == 'melted'), reverse=True)
    nonmelted = [int(t) for t, item in results.items() if item['verdict'] in ('eligible', 'non_diffusive')]
    selected = max(nonmelted) if nonmelted else max(map(int, results))
    cases = {}
    for case, result in results[str(selected)]['cases'].items():
        transport = result.get('transport', {})
        metrics = dict(transport.get('mobile', {}))
        metrics['host'] = result.get('production', result['equilibration'])['metrics']
        cases[case] = metrics
    publish_status(material, {
        'ICSD-ID': '/'.join(material.parts[-3:]), 'status': 'unconverged_or_mixed',
        'reason': state['status'], 'screen_temp': selected,
        'melting_status': ('melted_then_not_melted' if nonmelted else 'melted') if melted else 'not_melted',
        'highest_non_melted_temp': max(nonmelted) if nonmelted else None,
        'melted_temps': melted, 'eligible_temperatures_K': state['eligible_temperatures_K'],
        'cases': cases, 'exploration_record': FILENAME,
    }, stem='high_temperature_screen_status' if in_place_supplement(material) else 'screen_status')


def main():
    import argparse
    import json
    from pathlib import Path
    from classify_700k_screen import atomic_text
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['init', 'init-supplement', 'planned', 'next', 'prepare', 'host', 'probe', 'record', 'finish'])
    parser.add_argument('material', type=Path)
    parser.add_argument('--temperature', type=int)
    parser.add_argument('--case', choices=['0', '1', '2'])
    parser.add_argument('--cases', nargs='+', choices=['0', '1', '2'])
    parser.add_argument('--stage', choices=['equilibration', 'production'])
    args = parser.parse_args()
    material = args.material.resolve()
    if args.action == 'init':
        initialize(material)
    elif args.action == 'init-supplement':
        initialize_high_temperature_supplement(material)
    elif args.action == 'planned':
        print(' '.join(map(str, planned_temperatures(material))))
    elif args.action == 'prepare':
        prepare_segment(material, args.case, args.temperature, args.stage)
    elif args.action == 'host':
        gate = host_gate(material)
        atomic_text(material / 'host_gate.json', json.dumps(gate, indent=2) + '\n')
        print(gate['verdict'])
    elif args.action == 'record':
        print(record_temperature(material, args.temperature, args.cases))
    elif args.action == 'probe':
        validate_temperature(material, args.temperature)
        print(case_verdict(material / args.case / str(args.temperature))['verdict'])
    else:
        state = load_state(material)
        results = load_results(material)
        next_temp = next_for_state(state, results)
        if args.action == 'next':
            print(next_temp if next_temp is not None else 'done')
        else:
            if next_temp is not None:
                raise ValueError('Exploration is not complete')
            state['eligible_temperatures_K'] = sorted(t for t, v in results.items() if v == 'eligible')
            if state.get('mode') == SUPPLEMENT_MODE:
                state['status'] = 'supplement_complete'
            else:
                state['status'] = 'complete' if len(state['eligible_temperatures_K']) >= 3 else 'insufficient_fit_points'
            atomic_text(material / FILENAME, json.dumps(state, indent=2) + '\n')
            publish_exploration_summary(material, state)
            print(state['status'])


if __name__ == '__main__':
    main()
