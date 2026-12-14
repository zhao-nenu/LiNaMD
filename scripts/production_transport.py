#!/usr/bin/env python3
"""Shared production conductivity / Arrhenius quality contract (GPUMD only)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import linregress, t as student_t

import classify_700k_screen as screen
from gpumd_completion import check_complete

SCHEMA = 'production-transport-quality-v1'


def atomic_text(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name, delete=False) as handle:
        handle.write(text)
        name = handle.name
    os.replace(name, path)


def write_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, allow_nan=False) + '\n')


def conductivity(run, ion, temperature):
    run = Path(run)
    temperature = float(temperature)
    completion = check_complete(run)
    from postprocess_md.trajectory_quality import assess_trajectory_temperature
    temperature_gate = assess_trajectory_temperature(run)
    if temperature_gate['status'] != 'passed':
        raise ValueError('Actual temperature gate did not pass: ' + temperature_gate['status']
                         + ': ' + ', '.join(temperature_gate['reasons']))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    with (run / 'model.xyz').open() as handle:
        count = int(handle.readline())
        handle.readline()
        species = [handle.readline().split()[0] for _ in range(count)]
    mobile_count = species.count(ion)
    if not 0 < mobile_count < count:
        raise ValueError('Production transport requires mobile ions and host atoms')
    thermo = np.loadtxt(run / 'thermo.out', ndmin=2)
    volume = float(abs(np.linalg.det(thermo[-1, 9:18].reshape(3, 3))))
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError('Invalid MD cell volume')
    args = screen.parse_args([str(run.parent.parent), '--icsd-id', 'transport', '--temp', run.name])
    fit_start_ps = screen.TRANSPORT_FIT_START_PS
    fit_end_ps = screen.TRANSPORT_FIT_END_PS
    times, msd = screen.load_msd_series(run / 'msd.out', 0)
    metrics = screen.msd_metrics_from_series(times, msd, fit_start_ps=fit_start_ps,
        fit_end_ps=fit_end_ps,
        alpha_window_fraction=args.alpha_window_fraction, alpha_min_points=args.alpha_min_points)
    if metrics['fit_slope'] is None:
        raise ValueError('Insufficient MSD data')
    # A^2/ps -> m^2/s: 1e-8; A^3 -> m^3: 1e-30; S/m -> mS/cm: 10.
    factor = mobile_count / (volume * 1e-30) * (1.602176634e-19)**2 / (1.380649e-23 * temperature) * 1e-8 / 6 * 10
    sigma = float(metrics['fit_slope'] * factor)
    table = np.loadtxt(run / 'msd.out', ndmin=2)
    mask = (table[:, 0] >= fit_start_ps) & (table[:, 0] <= fit_end_ps)
    slopes_xyz = [screen.linear_fit(table[mask, 0].tolist(), table[mask, axis].tolist())[0]
                  for axis in (1, 2, 3)]
    metrics['sigma'] = sigma
    mobile_label = screen.classify_case(metrics, **{key: getattr(args, key) for key in (
        'sigma_min', 'diffusion_r2', 'diffusive_alpha_min', 'diffusive_alpha_max',
        'diffusive_alpha_std_max', 'flat_alpha_max', 'superdiffusive_alpha_min')})
    host = screen.host_metrics(run.parent, temp=run.name, mobile_group=0,
        fit_start_ps=fit_start_ps, fit_end_ps=fit_end_ps,
        alpha_window_fraction=args.alpha_window_fraction,
        alpha_min_points=args.alpha_min_points)
    host_label = screen.classify_host_case(host, **{key: getattr(args, key) for key in (
        'host_diffusion_r2', 'host_diffusive_alpha_min', 'host_diffusive_alpha_max',
        'host_diffusive_alpha_std_max', 'host_msd_slope_min', 'host_flat_alpha_max')})
    reasons = []
    if mobile_label != 'diffusive':
        reasons.append('mobile_' + mobile_label)
    if metrics['fit_slope'] <= 0:
        reasons.append('nonpositive_fit_slope')
    if host_label in ('diffusive', 'bad'):
        reasons.append('host_' + host_label)
    equilibration = None
    from temperature_exploration import load_state, SUPPLEMENT_MODE
    exploration_path = run.parent.parent / 'temperature_exploration.json'
    if (exploration_path.exists() and not (temperature <= 700
            and load_state(run.parent.parent).get('mode') == SUPPLEMENT_MODE)):
        from temperature_exploration import host_gate, validate_restart, digest
        equilibration = host_gate(run / 'equilibration')
        validate_restart(run.parent.parent / 'model.xyz', run / 'model.xyz')
        if digest(run / 'model.xyz') != digest(run / 'equilibration/restart.xyz'):
            raise ValueError('Production input does not match equilibration restart')
        if equilibration['verdict'] != 'not_melted':
            reasons.append('equilibration_' + equilibration['verdict'])
    hashes = {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
              for name in ('run.in', 'msd.out', 'thermo.out', 'model.xyz')}
    result = dict(schema=SCHEMA, completion=completion, temperature_K=temperature,
        ion=ion, mobile_count=mobile_count, volume_A3=volume, sigma_estimate_mS_cm=sigma,
        temperature_gate=temperature_gate,
        sigma_xyz_mS_cm=[s * factor * 3 for s in slopes_xyz],
        diffusivity_xyz_cm2_s=[s * 1e-4 / 2 for s in slopes_xyz],
        diffusivity_total_cm2_s=metrics['fit_slope'] * 1e-4 / 6,
        eligible_for_arrhenius=not reasons, reasons=reasons, mobile=metrics,
        mobile_classification=mobile_label, host=host, host_classification=host_label,
        fit_window_ps=[fit_start_ps, fit_end_ps],
        uncertainty_note='The fixed 10-30 ps window is a finite-window descriptor; host not detected diffusive does not establish crystal stability.',
        input_sha256=hashes, analysis_code_sha256={name: hashlib.sha256(
            (Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ('production_transport.py', 'classify_700k_screen.py', 'gpumd_completion.py')})
    if equilibration is not None:
        result['equilibration'] = equilibration
    return result


def write_conductivity(run, result):
    accepted = f"{result['sigma_estimate_mS_cm']:.12g}" if result['eligible_for_arrhenius'] else 'None'
    write_json(run / 'conductivity_quality.json', result)
    text = f"Number of ions: {result['mobile_count']}\nVolume: {result['volume_A3']:.12g} Å^3\n"
    for axis, diffusion, sigma in zip('xyz', result['diffusivity_xyz_cm2_s'], result['sigma_xyz_mS_cm']):
        text += f'D_{axis}: {diffusion:.12g} cm^2/s\nSigma_{axis}: {sigma:.12g} mS/cm\n'
    text += f"D_total: {result['diffusivity_total_cm2_s']:.12g} cm^2/s\n"
    atomic_text(run / 'cond.dat', text + f"Sigma_total: {result['sigma_estimate_mS_cm']:.12g} mS/cm\n"
        f"Sigma_accepted: {accepted}\nQuality: {'eligible' if result['eligible_for_arrhenius'] else 'unresolved'}\n"
        '# Sigma_total is a diagnostic estimate; see conductivity_quality.json.\n')


def arrhenius(points, min_r2=.5):
    accepted = [p for p in points if p['eligible_for_arrhenius']]
    temperatures = [p['temperature_K'] for p in accepted]
    if len(set(temperatures)) != len(temperatures):
        raise ValueError('Duplicate Arrhenius temperatures')
    result = dict(schema=SCHEMA, status='insufficient_data', eligible_temperatures_K=temperatures,
        point_count=len(accepted), excluded=[{'temperature_K': p['temperature_K'], 'reasons': p['reasons']}
        for p in points if not p['eligible_for_arrhenius']], estimate=None, min_r2=min_r2,
        uncertainty_note='Regression residual interval conditional on eligible temperature points; does not include correlated-MSD, seed, model or structural uncertainty.')
    if len(accepted) < 2:
        return result
    ts = np.array(temperatures)
    sigmas = np.array([p['sigma_estimate_mS_cm'] for p in accepted])
    if not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
        raise ValueError('Eligible conductivities must be finite and positive')
    fit = linregress(1000 / ts, np.log(sigmas * ts))
    scale = 8.617333262e-5 * 1000
    ea = float(-fit.slope * scale)
    r2 = float(fit.rvalue**2) if math.isfinite(fit.rvalue) else None
    error = float(fit.stderr * scale) if len(accepted) > 2 else None
    delta = float(student_t.ppf(.975, len(accepted)-2) * error) if error is not None else None
    result['estimate'] = dict(Ea_eV=ea, R2=r2, stderr_eV=error,
                              residual_ci95_eV=[ea-delta, ea+delta] if delta is not None else None)
    if len(accepted) == 2:
        result['status'] = 'provisional_two_points'
    elif ea < 0:
        result['status'] = 'negative_ea'
    elif r2 is None or r2 < min_r2:
        result['status'] = 'low_r2'
    else:
        result['status'] = 'passed_quality_gate'
    return result


def write_ea(case, result):
    write_json(case / 'activation_energy_quality.json', result)
    output = case / 'activation_energy.dat'
    if result['status'] == 'passed_quality_gate':
        estimate = result['estimate']
        atomic_text(output, f"Ea_eV\tR2\n{estimate['Ea_eV']:.12g}\t{estimate['R2']:.12g}\n")
    else:
        output.unlink(missing_ok=True)
    # A stale legacy plot must not imply a current accepted fit.
    (case / 'arrhenius_fit.png').unlink(missing_ok=True)


def plot_accepted_fit(case, points, result):
    if result['status'] != 'passed_quality_gate':
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    points = [p for p in points if p['eligible_for_arrhenius']]
    x = np.array([1000 / p['temperature_K'] for p in points])
    y = np.log([p['temperature_K'] * p['sigma_estimate_mS_cm'] for p in points])
    fig, ax = plt.subplots()
    ax.scatter(x, y)
    ax.plot(x, np.polyval(np.polyfit(x, y, 1), x))
    ax.set(xlabel='1000/T (K$^{-1}$)', ylabel='ln(σT)',
           title=f"Ea = {result['estimate']['Ea_eV']:.4g} eV; n = {len(points)}")
    fig.tight_layout()
    fig.savefig(case / 'arrhenius_fit.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['conductivity', 'ea'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ion', required=True, choices=['Li', 'Na'])
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--min-r2', type=float, default=.5)
    args = parser.parse_args()
    if args.mode == 'conductivity':
        write_conductivity(args.directory, conductivity(args.directory, args.ion, args.temperature))
    else:
        cap = float(os.environ.get('EA_MAX_TEMP') or 'inf')
        points = []
        exploration_path = args.directory.parent / 'temperature_exploration.json'
        exploration = json.loads(exploration_path.read_text()) if exploration_path.exists() else None
        for run in sorted(args.directory.iterdir()):
            if not run.is_dir() or not run.name.isdigit() or float(run.name) > cap:
                continue
            if not any((run / n).exists() for n in ('cond.dat', 'msd.out', 'gpumd.log')):
                continue
            if exploration is not None:
                receipt = exploration['results'].get(run.name, {})
                if receipt.get('verdict') != 'eligible' or args.directory.name not in receipt.get('cases', {}):
                    continue
            # Recompute small outputs: never trust a stale or absent quality receipt.
            point = conductivity(run, args.ion, float(run.name))
            write_conductivity(run, point)
            points.append(point)
        result = arrhenius(points, args.min_r2)
        # Preserve the raw positive-sigma estimate for diagnosis without promoting it.
        raw_points = [dict(p, eligible_for_arrhenius=True) for p in points
                      if p['sigma_estimate_mS_cm'] > 0]
        raw = arrhenius(raw_points, args.min_r2)
        result['diagnostic_all_positive_estimate'] = raw['estimate']
        result['diagnostic_temperatures_K'] = raw['eligible_temperatures_K']
        write_ea(args.directory, result)
        plot_accepted_fit(args.directory, points, result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
