#!/usr/bin/env python3
"""Host-COM Einstein-Helfand collective conductivity and Haven ratio post-processing.

Subcommands
-----------
run
    Compute single-trajectory host-COM Nernst-Einstein (sigma_NE) and
    Einstein-Helfand (sigma_EH) conductivities over the paired 10-30 ps OLS
    window from a validated compressed trajectory (dump.npz) and write
    <run_dir>/postprocess/haven_eh.json.
group
    Aggregate replicate runs at a given temperature into the official
    ratio-of-means Haven ratio H_R = mean(sigma_NE) / mean(sigma_EH) with
    paired-replica Fieller confidence intervals and dual-R^2 (> 0.8) quality
    gating, updating <material_dir>/haven_summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Element

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from postprocess_md.haven_estimators import curves
    from postprocess_md.haven_fitting import fit
    from postprocess_md.haven_preprocessing import preprocess
    from postprocess_md.haven_uncertainty import fieller
else:
    from .haven_estimators import curves
    from .haven_fitting import fit
    from .haven_preprocessing import preprocess
    from .haven_uncertainty import fieller

PRIMARY_WINDOW_PS = (10.0, 30.0)
MAX_LAG_PS = 40.0
MAX_LAG_FRACTION = 0.30
MAX_PRIMARY_END_FRACTION = 0.20
MIN_FIT_POINTS = 20
DUAL_R2_THRESHOLD = 0.8


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    encoded = json.dumps(_clean_json(payload), sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    tmp.write_bytes(encoded + b"\n")
    tmp.replace(path)


def _parse_dump_dt_ps(run_dir: Path, trajectory_name: str = "dump.xyz") -> float:
    run_in = run_dir / "run.in"
    if not run_in.is_file():
        raise FileNotFoundError(f"Missing run.in: {run_in}")
    commands = [shlex.split(line, comments=True) for line in run_in.read_text(encoding="utf-8").splitlines()]
    commands = [row for row in commands if row]
    steps = [float(row[1]) for row in commands if row[0] == "time_step"]
    dumps = [int(row[1]) for row in commands if row[0] == "dump_xyz" and len(row) >= 3 and Path(row[2]).name == trajectory_name]
    if len(set(steps)) != 1 or len(dumps) != 1 or steps[0] <= 0 or dumps[0] <= 0:
        raise ValueError(f"Invalid or ambiguous time_step / dump_xyz {trajectory_name} in {run_in}")
    return float(steps[0] * dumps[0] * 1e-3)


def _model_atomic_numbers(run_dir: Path) -> np.ndarray:
    model = run_dir / "model.xyz"
    if not model.is_file():
        raise FileNotFoundError(f"Missing model.xyz: {model}")
    lines = model.read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0].strip())
    species = [line.split()[0] for line in lines[2 : 2 + n_atoms]]
    if len(species) != n_atoms:
        raise ValueError(f"Truncated model.xyz: {model}")
    return np.asarray([Element(symbol).Z for symbol in species], dtype=int)


def _load_actual_temperature(run_dir: Path, target_temperature_K: float) -> tuple[float, str]:
    thermo = run_dir / "thermo.out"
    if thermo.is_file():
        data = np.loadtxt(thermo, comments="#", ndmin=2)
        if data.size > 0 and data.shape[1] >= 1:
            temps = np.asarray(data[:, 0], dtype=float)
            if np.all(np.isfinite(temps)) and np.all(temps > 0):
                return float(np.mean(temps)), "production_thermo_mean"
    return float(target_temperature_K), "target_temperature"


def _load_compressed_trajectory(run_dir: Path, npz_name: str = "dump.npz") -> dict[str, Any]:
    npz_path = run_dir / npz_name
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing compressed trajectory: {npz_path}")
    expected_dt_ps = _parse_dump_dt_ps(run_dir, "dump.xyz")
    expected_numbers = _model_atomic_numbers(run_dir)
    with np.load(npz_path) as data:
        for field in ("numbers", "cells", "positions", "info_Time"):
            if field not in data.files:
                raise ValueError(f"Compressed trajectory {npz_path} missing required array {field!r}")
        numbers = np.asarray(data["numbers"], dtype=int)
        if not np.array_equal(numbers, expected_numbers):
            raise ValueError(f"Atomic species/order mismatch between {npz_path} and model.xyz")
        cells = np.asarray(data["cells"], dtype=np.float64)
        positions = np.asarray(data["positions"], dtype=np.float64)
        times_ps = np.asarray(data["info_Time"], dtype=np.float64) * 1e-3
        cells_dtype = str(data["cells"].dtype)
        pos_dtype = str(data["positions"].dtype)
    return {
        "numbers": numbers,
        "cells": cells,
        "positions": positions,
        "times_ps": times_ps,
        "metadata": {
            "expected_dt_ps": expected_dt_ps,
            "atom_order_evidence": "verified_against_model_xyz",
            "cells_input_dtype": cells_dtype,
            "positions_input_dtype": pos_dtype,
            "source_path": str(npz_path),
        },
    }


def analyze_single_run(
    run_dir: Path,
    *,
    ion: str,
    target_temperature_K: float,
    npz_name: str = "dump.npz",
    window_ps: tuple[float, float] = PRIMARY_WINDOW_PS,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    data = _load_compressed_trajectory(run_dir, npz_name=npz_name)
    pp = preprocess(data, carrier_species=ion)
    meta = pp["metadata"]
    dt_ps = float(meta["dt_ps"])
    n_carriers = int(meta["carrier_count"])
    volume_A3 = float(meta["volume_A3"])
    temp_used, temp_source = _load_actual_temperature(run_dir, target_temperature_K)

    if pp["host_com"] is None:
        raise ValueError(f"Host-COM frame unavailable (no non-mobile host atoms): {run_dir}")

    x = pp["host_com"]
    span_ps = float((len(x) - 1) * dt_ps)
    lo, hi = map(float, window_ps)
    max_lag = min(MAX_LAG_PS, max(hi, span_ps * MAX_LAG_FRACTION))
    if hi > span_ps * MAX_PRIMARY_END_FRACTION:
        fit_result: dict[str, Any] = {
            "status": "primary_window_exceeds_trajectory_fraction",
            "requested_window_start_ps": lo,
            "requested_window_end_ps": hi,
        }
    else:
        displacement_curves = curves(x, dt_ps, max_lag)
        fit_result = fit(
            displacement_curves,
            [lo, hi],
            N=n_carriers,
            V=volume_A3,
            T=temp_used,
            min_points=MIN_FIT_POINTS,
        )

    r2_s = fit_result.get("r2_S")
    r2_c = fit_result.get("r2_C")
    dual_r2_passed = bool(
        r2_s is not None
        and r2_c is not None
        and math.isfinite(float(r2_s))
        and math.isfinite(float(r2_c))
        and float(r2_s) > DUAL_R2_THRESHOLD
        and float(r2_c) > DUAL_R2_THRESHOLD
    )

    payload: dict[str, Any] = {
        "schema_version": "linamd-haven-eh-run-v1",
        "run_dir": str(run_dir),
        "carrier_species": ion,
        "reference_frame": "host_com",
        "fit_window_ps": [lo, hi],
        "target_temperature_K": float(target_temperature_K),
        "temperature_used_K": temp_used,
        "temperature_source": temp_source,
        "dt_ps": dt_ps,
        "n_frames": int(len(x)),
        "span_ps": span_ps,
        "carrier_count": n_carriers,
        "volume_A3": volume_A3,
        "dual_r2_threshold": DUAL_R2_THRESHOLD,
        "dual_r2_passed": dual_r2_passed,
        "fit": fit_result,
    }
    output_dir = run_dir / "postprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "haven_eh.json", payload)
    return payload


def _is_finite_number(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def aggregate_temperature_group(
    material_dir: Path,
    *,
    temperature_K: int,
    cases: list[str],
    r2_threshold: float = DUAL_R2_THRESHOLD,
) -> dict[str, Any]:
    material_dir = Path(material_dir).resolve()
    temp_key = str(int(temperature_K))

    host_warning = False
    exploration_verdict: str | None = None
    exp_path = material_dir / "temperature_exploration.json"
    if exp_path.is_file():
        exp_state = json.loads(exp_path.read_text(encoding="utf-8"))
        rec = (exp_state.get("results") or {}).get(temp_key)
        if isinstance(rec, dict):
            exploration_verdict = rec.get("verdict")
            if exploration_verdict in {"melted", "unresolved"}:
                host_warning = True

    replicates: list[dict[str, Any]] = []
    pairs: list[list[float]] = []
    missing_cases: list[str] = []

    for case_id in cases:
        haven_path = material_dir / str(case_id) / temp_key / "postprocess" / "haven_eh.json"
        if not haven_path.is_file():
            missing_cases.append(str(case_id))
            continue
        rec = json.loads(haven_path.read_text(encoding="utf-8"))
        fit_data = rec.get("fit") or {}
        sigma_ne = fit_data.get("sigma_ne_mS_cm")
        sigma_eh = fit_data.get("sigma_eh_mS_cm")
        r2_s = fit_data.get("r2_S")
        r2_c = fit_data.get("r2_C")
        rep_dual_r2 = bool(
            _is_finite_number(r2_s)
            and _is_finite_number(r2_c)
            and float(r2_s) > r2_threshold
            and float(r2_c) > r2_threshold
        )
        replicates.append({
            "case": str(case_id),
            "status": fit_data.get("status"),
            "sigma_ne_mS_cm": sigma_ne,
            "sigma_eh_mS_cm": sigma_eh,
            "r2_S": r2_s,
            "r2_C": r2_c,
            "dual_r2_passed": rep_dual_r2,
            "temperature_used_K": rec.get("temperature_used_K"),
        })
        if _is_finite_number(sigma_ne) and _is_finite_number(sigma_eh):
            pairs.append([float(sigma_ne), float(sigma_eh)])

    fieller_result: dict[str, Any] | None = None
    mean_ne: float | None = None
    mean_eh: float | None = None
    descriptive_ratio: float | None = None
    if pairs:
        fieller_result = fieller(np.asarray(pairs, dtype=float))
        mean_ne = float(fieller_result["sigma_ne_mean_mS_cm"])
        mean_eh = float(fieller_result["sigma_eh_mean_mS_cm"])
        if mean_eh != 0.0 and math.isfinite(mean_ne / mean_eh):
            descriptive_ratio = float(mean_ne / mean_eh)

    all_cases_present = len(missing_cases) == 0 and len(replicates) == len(cases) and len(replicates) > 0
    all_pairs_finite = len(pairs) == len(replicates) and len(pairs) > 0
    all_dual_r2 = all_cases_present and all(r["dual_r2_passed"] for r in replicates)
    positive_means = mean_ne is not None and mean_eh is not None and mean_ne > 0.0 and mean_eh > 0.0
    eligible = bool(all_cases_present and all_pairs_finite and all_dual_r2 and positive_means and not host_warning)

    rejection_reasons: list[str] = []
    if host_warning:
        rejection_reasons.append(f"host_warning:{exploration_verdict}")
    if missing_cases:
        rejection_reasons.append(f"missing_cases:{','.join(missing_cases)}")
    if not all_pairs_finite:
        rejection_reasons.append("nonfinite_or_missing_conductivity_fit")
    if not all_dual_r2:
        rejection_reasons.append(f"dual_r2_below_{r2_threshold}")
    if not positive_means:
        rejection_reasons.append("nonpositive_group_mean_conductivity")

    group_entry: dict[str, Any] = {
        "temperature_K": int(temperature_K),
        "scheduled_cases": [str(c) for c in cases],
        "n_replicates": len(replicates),
        "exploration_verdict": exploration_verdict,
        "host_warning": host_warning,
        "dual_r2_threshold": r2_threshold,
        "all_dual_r2_passed": all_dual_r2,
        "sigma_ne_mean_mS_cm": mean_ne,
        "sigma_eh_mean_mS_cm": mean_eh,
        "haven_ratio": float(mean_ne / mean_eh) if eligible and mean_ne is not None and mean_eh is not None else None,
        "haven_ratio_descriptive": descriptive_ratio,
        "haven_eligible": eligible,
        "haven_status": "qualified" if eligible else "filtered",
        "rejection_reasons": rejection_reasons,
        "fieller": fieller_result,
        "replicates": replicates,
    }

    summary_path = material_dir / "haven_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "schema_version": "linamd-haven-summary-v1",
            "reference_frame": "host_com",
            "fit_window_ps": list(PRIMARY_WINDOW_PS),
            "dual_r2_threshold": r2_threshold,
            "temperatures": {},
        }
    summary.setdefault("temperatures", {})[temp_key] = group_entry
    _atomic_json(summary_path, summary)
    return group_entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Compute host-COM NE/EH fit for one production run")
    run_p.add_argument("run_dir", type=Path)
    run_p.add_argument("--ion", required=True, choices=("Li", "Na"))
    run_p.add_argument("--temperature", type=float, required=True)
    run_p.add_argument("--npz", default="dump.npz")

    grp_p = sub.add_parser("group", help="Aggregate replicates into ratio-of-means Haven ratio")
    grp_p.add_argument("material_dir", type=Path)
    grp_p.add_argument("--temperature", type=int, required=True)
    grp_p.add_argument("--cases", nargs="+", required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        result = analyze_single_run(
            args.run_dir,
            ion=args.ion,
            target_temperature_K=args.temperature,
            npz_name=args.npz,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    result = aggregate_temperature_group(
        args.material_dir,
        temperature_K=args.temperature,
        cases=args.cases,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
