#!/usr/bin/env python3
"""Evaluate the material-level GPUMD stability smoke test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median
from typing import Any


SCHEMA = "dpa4c-md-smoke-v5"
TRAJECTORY_FILE = "smoke.xyz"
TEMPERATURE_K = 700
TIMESTEP_FS = 2
STEPS = 5000
THERMO_INTERVAL = 100
FORCE_INTERVAL = 100
ASSESSMENT_WINDOW_PS = 5.0
MAX_FORCE_EV_ANGSTROM = 20.0
MAX_STRESS_GPA = 100.0
MAX_TEMPERATURE_K = 5000.0
SPEED_RE = re.compile(r"Speed of this run = ([0-9.eE+-]+) atom\*step/second")

SCREEN_HEADER = [
    "ICSD-ID", "status", "reason", "screen_temp", "melting_status",
    "highest_non_melted_temp", "melted_temps", "case0_sigma700",
    "case1_sigma700", "case2_sigma700", "case0_alpha", "case1_alpha",
    "case2_alpha", "case0_alpha_std", "case1_alpha_std", "case2_alpha_std",
    "case0_linear_r2", "case1_linear_r2", "case2_linear_r2",
    "case0_host_alpha", "case1_host_alpha", "case2_host_alpha",
    "case0_host_linear_r2", "case1_host_linear_r2", "case2_host_linear_r2",
    "case0_host_slope", "case1_host_slope", "case2_host_slope",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_thermo(path: Path) -> tuple[list[float], list[float], list[str]]:
    temperatures: list[float] = []
    stresses: list[float] = []
    errors: list[str] = []
    if not path.is_file():
        return temperatures, stresses, ["missing_thermo"]
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cadence = next((line.split()[2:] for line in lines if line.startswith("# dt_output ")), [])
    try:
        valid_cadence = len(cadence) == 2 and cadence[1] == "fs" and float(cadence[0]) == THERMO_INTERVAL * TIMESTEP_FS
    except ValueError:
        valid_cadence = False
    if not valid_cadence:
        errors.append("invalid_thermo_output_interval")
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 9:
            errors.append(f"malformed_thermo_row_{line_number}")
            continue
        try:
            values = [float(value) for value in fields[:9]]
        except ValueError:
            errors.append(f"malformed_thermo_row_{line_number}")
            continue
        if not all(math.isfinite(value) for value in values):
            errors.append(f"nonfinite_thermo_row_{line_number}")
            continue
        if values[0] <= 0:
            errors.append(f"nonpositive_temperature_row_{line_number}")
        temperatures.append(values[0])
        stresses.append(max(abs(value) for value in values[3:9]))
    return temperatures, stresses, errors


def _property_columns(comment: str) -> tuple[int, int] | None:
    match = re.search(r"(?:^|\s)Properties=([^\s]+)", comment)
    if match is None:
        return None
    tokens = match.group(1).split(":")
    if len(tokens) % 3:
        return None
    column = 0
    for index in range(0, len(tokens), 3):
        try:
            width = int(tokens[index + 2])
        except ValueError:
            return None
        if tokens[index] in {"force", "forces"} and width == 3:
            return column, column + width
        column += width
    return None


def parse_force_xyz(path: Path, expected_atoms: int) -> tuple[list[float], list[str]]:
    if not path.is_file():
        return [], ["missing_force_trajectory"]
    maxima: list[float] = []
    errors: list[str] = []
    # Stream the denser force trajectory; only per-frame maxima are needed.
    with path.open(encoding="utf-8", errors="replace") as handle:
        while raw := handle.readline():
            frame = len(maxima) + 1
            try:
                atom_count = int(raw.strip())
            except ValueError:
                errors.append(f"malformed_force_frame_{frame}")
                break
            if atom_count <= 0 or atom_count != expected_atoms:
                errors.append(f"force_atom_count_mismatch_frame_{frame}")
                break
            comment = handle.readline()
            columns = _property_columns(comment)
            if columns is None:
                errors.append(f"missing_force_columns_frame_{frame}")
                break
            time_match = re.search(r"(?:^|\s)Time=([^\s]+)", comment)
            try:
                time_fs = float(time_match[1]) if time_match else math.nan
            except ValueError:
                time_fs = math.nan
            if not math.isfinite(time_fs) or abs(time_fs - frame * FORCE_INTERVAL * TIMESTEP_FS) > 1e-5:
                errors.append(f"invalid_force_time_frame_{frame}")
                break
            maximum = 0.0
            for _ in range(atom_count):
                raw = handle.readline()
                if not raw:
                    errors.append(f"truncated_force_frame_{frame}")
                    break
                fields = raw.split()
                try:
                    force = [float(value) for value in fields[columns[0] : columns[1]]]
                except ValueError:
                    errors.append(f"malformed_force_frame_{frame}")
                    break
                if len(force) != 3 or not all(math.isfinite(value) for value in force):
                    errors.append(f"nonfinite_force_frame_{frame}")
                    break
                maximum = max(maximum, math.hypot(*force))
            if errors:
                break
            maxima.append(maximum)
    return maxima, errors


def parse_speed(path: Path) -> float | None:
    if not path.is_file():
        return None
    matches = SPEED_RE.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not matches:
        return None
    try:
        value = float(matches[-1])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def provenance(model: Path, potential: Path, gpumd_bin: Path) -> dict[str, dict[str, str]]:
    return {
        "model": {"filename": str(model.resolve()), "sha256": sha256(model)},
        "potential": {"filename": str(potential.resolve()), "sha256": sha256(potential)},
        "gpumd": {"filename": str(gpumd_bin.resolve()), "sha256": sha256(gpumd_bin)},
    }


def expected_contract(model: Path, potential: Path, gpumd_bin: Path,
                      timestep_fs: int | None = None) -> dict[str, Any]:
    timestep_fs = TIMESTEP_FS if timestep_fs is None else timestep_fs
    steps = 10000 // timestep_fs
    interval = 200 // timestep_fs
    return {
        "schema": SCHEMA,
        "protocol": {
            "temperature_K": TEMPERATURE_K,
            "timestep_fs": timestep_fs,
            "steps": steps,
            "thermo_interval_steps": interval,
            "force_interval_steps": interval,
            "trajectory_interval_steps": interval,
            "trajectory_file": TRAJECTORY_FILE,
            "trajectory_fields": ["species", "pos", "vel", "forces", "unwrapped_position", "group"],
            "restart_interval_steps": interval,
            "assessment_window_ps": ASSESSMENT_WINDOW_PS,
            "assessment_time_bounds_ps": [steps * timestep_fs / 1000 - ASSESSMENT_WINDOW_PS, steps * timestep_fs / 1000],
            "assessment_interval": "start exclusive, end inclusive",
        },
        "provenance": provenance(model, potential, gpumd_bin),
        "thresholds": {
            "tail_mean_temperature_K": MAX_TEMPERATURE_K,
            "tail_mean_frame_max_abs_stress_GPa": MAX_STRESS_GPA,
            "tail_mean_frame_max_force_eV_A": MAX_FORCE_EV_ANGSTROM,
        },
    }


def evaluate(
    smoke_dir: Path,
    model: Path,
    potential: Path,
    gpumd_bin: Path,
    icsd_id: str,
    gpumd_exit_code: int,
) -> dict[str, Any]:
    temperatures, stresses, thermo_errors = parse_thermo(smoke_dir / "thermo.out")
    with model.open(encoding="utf-8") as handle:
        expected_atoms = int(handle.readline())
    force_maxima, force_errors = parse_force_xyz(smoke_dir / TRAJECTORY_FILE, expected_atoms)
    force_frames = len(force_maxima)
    speed = parse_speed(smoke_dir / "gpumd.log")
    expected_samples = STEPS // THERMO_INTERVAL
    expected_force_frames = STEPS // FORCE_INTERVAL
    tail_samples = int(ASSESSMENT_WINDOW_PS * 1000 / (THERMO_INTERVAL * TIMESTEP_FS))
    tail_force_samples = int(ASSESSMENT_WINDOW_PS * 1000 / (FORCE_INTERVAL * TIMESTEP_FS))
    tail_temperature = fmean(temperatures[-tail_samples:]) if len(temperatures) == expected_samples else None
    tail_stress = fmean(stresses[-tail_samples:]) if len(stresses) == expected_samples else None
    tail_force = fmean(force_maxima[-tail_force_samples:]) if force_frames == expected_force_frames else None

    reasons: list[str] = []
    if gpumd_exit_code != 0:
        reasons.append(f"gpumd_exit_{gpumd_exit_code}")
    reasons.extend(thermo_errors)
    reasons.extend(force_errors)
    if len(temperatures) != expected_samples:
        reasons.append(f"thermo_rows_{len(temperatures)}_expected_{expected_samples}")
    if force_frames != expected_force_frames:
        reasons.append(f"force_frames_{force_frames}_expected_{expected_force_frames}")
    if tail_temperature is not None and tail_temperature > MAX_TEMPERATURE_K:
        reasons.append(f"tail_mean_temperature_above_{MAX_TEMPERATURE_K:g}K")
    if tail_stress is not None and tail_stress > MAX_STRESS_GPA:
        reasons.append(f"tail_mean_frame_max_stress_above_{MAX_STRESS_GPA:g}GPa")
    if tail_force is not None and tail_force > MAX_FORCE_EV_ANGSTROM:
        reasons.append(f"tail_mean_frame_max_force_above_{MAX_FORCE_EV_ANGSTROM:g}eV_A")
    return {
        **expected_contract(model, potential, gpumd_bin),
        "ICSD-ID": icsd_id,
        "status": "unstable_md" if reasons else "passed",
        "reason": ",".join(dict.fromkeys(reasons)) if reasons else "smoke_passed",
        "metrics": {
            "thermo_rows": len(temperatures),
            "temperature_max_K": max(temperatures) if temperatures else None,
            "temperature_median_K": median(temperatures) if temperatures else None,
            "stress_max_abs_GPa": max(stresses) if stresses else None,
            "force_frames": force_frames,
            "force_max_eV_A": max(force_maxima) if force_maxima else None,
            "tail_thermo_samples": tail_samples if tail_temperature is not None else 0,
            "tail_force_samples": tail_force_samples if tail_force is not None else 0,
            "tail_mean_temperature_K": tail_temperature,
            "tail_mean_frame_max_abs_stress_GPa": tail_stress,
            "tail_mean_frame_max_force_eV_A": tail_force,
            "speed_atom_step_per_s": speed,
            "gpumd_exit_code": gpumd_exit_code,
        },
        "time_series": {
            "thermo_time_ps": [(i + 1) * THERMO_INTERVAL * TIMESTEP_FS / 1000 for i in range(len(temperatures))],
            "temperature_K": temperatures,
            "frame_max_abs_stress_GPa": stresses,
            "force_time_ps": [(i + 1) * FORCE_INTERVAL * TIMESTEP_FS / 1000 for i in range(force_frames)],
            "frame_max_force_eV_A": force_maxima,
        },
    }


def write_unstable_screen_files(material_dir: Path, result: dict[str, Any]) -> None:
    if result["status"] != "unstable_md":
        return
    payload = {
        "ICSD-ID": result["ICSD-ID"],
        "status": "unstable_md",
        "reason": result["reason"],
        "screen_temp": TEMPERATURE_K,
        "melting_status": "not_evaluated",
        "highest_non_melted_temp": None,
        "melted_temps": [],
        "smoke_status": str((material_dir / "smoke_status.json").resolve()),
    }
    (material_dir / "screen_status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    row = {field: "None" for field in SCREEN_HEADER}
    row.update({
        "ICSD-ID": result["ICSD-ID"],
        "status": "unstable_md",
        "reason": result["reason"],
        "screen_temp": str(TEMPERATURE_K),
        "melting_status": "not_evaluated",
    })
    with (material_dir / "screen_status.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCREEN_HEADER, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)


def report_is_current(report: dict[str, Any], model: Path, potential: Path, gpumd_bin: Path) -> bool:
    expected = expected_contract(model, potential, gpumd_bin)
    return all(
        report.get(key) == expected[key]
        for key in ("schema", "protocol", "provenance", "thresholds")
    )


def main() -> int:
    global TIMESTEP_FS, STEPS, THERMO_INTERVAL, FORCE_INTERVAL
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("evaluate", "reuse"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--model", type=Path, required=True)
        subparser.add_argument("--potential", type=Path, required=True)
        subparser.add_argument("--gpumd-bin", type=Path, required=True)
        subparser.add_argument("--report", type=Path, required=True)
        subparser.add_argument("--timestep-fs", type=int, choices=(1, 2), default=2)
    evaluate_parser = subparsers.choices["evaluate"]
    evaluate_parser.add_argument("--smoke-dir", type=Path, required=True)
    evaluate_parser.add_argument("--material-dir", type=Path, required=True)
    evaluate_parser.add_argument("--icsd-id", required=True)
    evaluate_parser.add_argument("--gpumd-exit-code", type=int, required=True)
    args = parser.parse_args()
    TIMESTEP_FS = args.timestep_fs
    STEPS = 10000 // TIMESTEP_FS
    THERMO_INTERVAL = FORCE_INTERVAL = 200 // TIMESTEP_FS

    if args.command == "reuse":
        if not args.report.is_file():
            return 3
        try:
            report = json.loads(args.report.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 3
        if not report_is_current(report, args.model, args.potential, args.gpumd_bin):
            return 3
        print(report.get("reason", "unknown_smoke_result"))
        return 0 if report.get("status") == "passed" else 2

    result = evaluate(
        args.smoke_dir,
        args.model,
        args.potential,
        args.gpumd_bin,
        args.icsd_id,
        args.gpumd_exit_code,
    )
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_unstable_screen_files(args.material_dir, result)
    print(result["reason"])
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
