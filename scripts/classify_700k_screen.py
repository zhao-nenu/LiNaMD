#!/usr/bin/env python3
"""Classify GPUMD screen results at the selected temperature and repeats.

Case 0 can gate remaining repeats before the full screen. Each repeat is classified
from three signals:

1. conductivity parsed from ``cond.dat``
2. linearity of the late-time MSD segment
3. the diffusion exponent ``alpha`` from sliding-window fits of
   ``MSD(t) = A * t**alpha``

This keeps the screen focused on whether stable diffusion has started, while
avoiding the overly strict MSD-amplitude thresholds that can reject genuinely
mobile systems.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import io
import os
import tempfile
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows-only fallback for local syntax tests.
    fcntl = None


DEFAULT_CASES = ("0", "1", "2")
TRANSPORT_FIT_START_PS = 10.0
TRANSPORT_FIT_END_PS = 30.0
STATUS_HEADER = [
    "ICSD-ID",
    "status",
    "reason",
    "screen_temp",
    "melting_status",
    "highest_non_melted_temp",
    "melted_temps",
    "case0_sigma700",
    "case1_sigma700",
    "case2_sigma700",
    "case0_alpha",
    "case1_alpha",
    "case2_alpha",
    "case0_alpha_std",
    "case1_alpha_std",
    "case2_alpha_std",
    "case0_linear_r2",
    "case1_linear_r2",
    "case2_linear_r2",
    "case0_host_alpha",
    "case1_host_alpha",
    "case2_host_alpha",
    "case0_host_linear_r2",
    "case1_host_linear_r2",
    "case2_host_linear_r2",
    "case0_host_slope",
    "case1_host_slope",
    "case2_host_slope",
]


def read_sigma(path: Path) -> float | None:
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Sigma_total:" in line:
            parts = line.split()
            for index, token in enumerate(parts):
                if token.rstrip(":") == "Sigma_total" and index + 1 < len(parts):
                    return parse_float(parts[index + 1])
    return None


def parse_float(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_msd_series(path: Path, mobile_group: int) -> tuple[list[float], list[float]]:
    times: list[float] = []
    values: list[float] = []
    if not path.exists():
        return times, values

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        numbers = [parse_float(part) for part in parts]
        if len(numbers) < 2 or numbers[0] is None:
            continue
        numeric = [value for value in numbers if value is not None]
        if len(numeric) < 2:
            continue
        times.append(float(numeric[0]))
        values.append(float(select_msd_value(numeric, mobile_group)))
    return times, values


def select_msd_value(numeric: list[float], mobile_group: int) -> float:
    """Select the mobile-group total MSD.

    Observed GPUMD outputs in this workflow use one of two layouts:

    1. ``time, msd_x, msd_y, msd_z, sdc_x, sdc_y, sdc_z``
    2. ``time`` followed by per-group ``x, y, z, total`` MSD columns

    The old parser treated column 4 as the total MSD for group 0, which is
    incorrect for layout 1 because columns 4-6 are SDC rather than MSD.
    """

    data = numeric[1:]
    data_columns = len(data)

    if data_columns >= 6 * (mobile_group + 1):
        offset = mobile_group * 6
        return sum(data[offset : offset + 3])

    if data_columns >= 4 * (mobile_group + 1):
        offset = 1 + mobile_group * 4
        return numeric[offset + 3]
    if data_columns >= 3 * (mobile_group + 1):
        offset = mobile_group * 3
        return sum(data[offset : offset + 3])
    return data[min(mobile_group, len(data) - 1)]


def msd_group_count(path: Path) -> int:
    if not path.exists():
        return 0
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        numeric = [parse_float(part) for part in line.split()]
        numeric = [value for value in numeric if value is not None]
        if len(numeric) < 2:
            continue
        data_columns = len(numeric) - 1
        if data_columns >= 6:
            return data_columns // 6
        if data_columns >= 4:
            return data_columns // 4
        if data_columns >= 3:
            return data_columns // 3
        return 1
    return 0


def load_combined_msd_series(path: Path, groups: list[int]) -> tuple[list[float], list[float]]:
    times: list[float] = []
    values: list[float] = []
    if not path.exists() or not groups:
        return times, values

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        numbers = [parse_float(part) for part in line.split()]
        if len(numbers) < 2 or numbers[0] is None:
            continue
        numeric = [value for value in numbers if value is not None]
        if len(numeric) < 2:
            continue
        times.append(float(numeric[0]))
        values.append(sum(select_msd_value(numeric, group) for group in groups) / len(groups))
    return times, values


def linear_fit(x_values: list[float], y_values: list[float]) -> tuple[float | None, float | None]:
    if len(x_values) < 3 or len(x_values) != len(y_values):
        return None, None
    n = float(len(x_values))
    mean_x = sum(x_values) / n
    mean_y = sum(y_values) / n
    sxx = sum((x - mean_x) ** 2 for x in x_values)
    if sxx <= 0:
        return None, None
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    fitted = [slope * x + intercept for x in x_values]
    ss_res = sum((y - f) ** 2 for y, f in zip(y_values, fitted))
    ss_tot = sum((y - mean_y) ** 2 for y in y_values)
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return slope, r2


def mean_and_std(values: list[float]) -> tuple[float, float]:
    n = float(len(values))
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / n
    return mean, math.sqrt(max(variance, 0.0))


def power_law_fit(x_values: list[float], y_values: list[float]) -> tuple[float | None, float | None]:
    pairs = [(x, y) for x, y in zip(x_values, y_values) if x > 0 and y > 0]
    if len(pairs) < 3:
        return None, None
    log_x = [math.log(x) for x, _ in pairs]
    log_y = [math.log(y) for _, y in pairs]
    return linear_fit(log_x, log_y)


def sliding_window_alpha(
    times: list[float],
    msd: list[float],
    *,
    fit_start_ps: float,
    fit_end_ps: float,
    window_fraction: float,
    min_points: int,
) -> dict[str, float | list[float] | None]:
    if len(times) != len(msd):
        return {"alpha": None, "alpha_std": None, "alpha_min": None, "alpha_max": None, "alphas": []}

    tail_pairs = [
        (time, value) for time, value in zip(times, msd)
        if fit_start_ps <= time <= fit_end_ps and time > 0 and value > 0
    ]
    if len(tail_pairs) < min_points:
        return {"alpha": None, "alpha_std": None, "alpha_min": None, "alpha_max": None, "alphas": []}

    tail_times = [time for time, _ in tail_pairs]
    tail_msd = [value for _, value in tail_pairs]
    window_size = max(min_points, int(len(tail_pairs) * window_fraction))
    window_size = min(window_size, len(tail_pairs))

    alphas: list[float] = []
    for offset in range(0, len(tail_pairs) - window_size + 1):
        alpha, _ = power_law_fit(
            tail_times[offset : offset + window_size],
            tail_msd[offset : offset + window_size],
        )
        if alpha is not None and math.isfinite(alpha):
            alphas.append(alpha)

    if not alphas:
        return {"alpha": None, "alpha_std": None, "alpha_min": None, "alpha_max": None, "alphas": []}

    alpha_mean, alpha_std = mean_and_std(alphas)
    return {
        "alpha": alpha_mean,
        "alpha_std": alpha_std,
        "alpha_min": min(alphas),
        "alpha_max": max(alphas),
        "alphas": alphas,
    }


def case_metrics(
    case_dir: Path,
    *,
    temp: str,
    mobile_group: int,
    fit_start_ps: float,
    fit_end_ps: float,
    alpha_window_fraction: float,
    alpha_min_points: int,
) -> dict[str, Any]:
    run_dir = case_dir / temp
    times, msd = load_msd_series(run_dir / "msd.out", mobile_group)
    sigma = read_sigma(run_dir / "cond.dat")

    if len(msd) < 3:
        return {
            "sigma": sigma,
            "fit_slope": None,
            "linear_r2": None,
            "alpha": None,
            "alpha_std": None,
            "alpha_min": None,
            "alpha_max": None,
            "label": "missing_msd",
        }

    mask = [fit_start_ps <= time <= fit_end_ps for time in times]
    fit_times = [time for time, keep in zip(times, mask) if keep]
    fit_msd = [value for value, keep in zip(msd, mask) if keep]
    slope, r2 = linear_fit(fit_times, fit_msd)
    alpha_summary = sliding_window_alpha(
        times,
        msd,
        fit_start_ps=fit_start_ps,
        fit_end_ps=fit_end_ps,
        window_fraction=alpha_window_fraction,
        min_points=alpha_min_points,
    )
    return {
        "sigma": sigma,
        "fit_slope": slope,
        "linear_r2": r2,
        "alpha": alpha_summary["alpha"],
        "alpha_std": alpha_summary["alpha_std"],
        "alpha_min": alpha_summary["alpha_min"],
        "alpha_max": alpha_summary["alpha_max"],
        "label": "measured",
    }


def msd_metrics_from_series(
    times: list[float],
    msd: list[float],
    *,
    fit_start_ps: float,
    fit_end_ps: float,
    alpha_window_fraction: float,
    alpha_min_points: int,
) -> dict[str, Any]:
    if len(msd) < 3:
        return {
            "fit_slope": None,
            "linear_r2": None,
            "alpha": None,
            "alpha_std": None,
            "alpha_min": None,
            "alpha_max": None,
            "label": "missing_msd",
        }

    mask = [fit_start_ps <= time <= fit_end_ps for time in times]
    fit_times = [time for time, keep in zip(times, mask) if keep]
    fit_msd = [value for value, keep in zip(msd, mask) if keep]
    slope, r2 = linear_fit(fit_times, fit_msd)
    alpha_summary = sliding_window_alpha(
        times,
        msd,
        fit_start_ps=fit_start_ps,
        fit_end_ps=fit_end_ps,
        window_fraction=alpha_window_fraction,
        min_points=alpha_min_points,
    )
    return {
        "fit_slope": slope,
        "linear_r2": r2,
        "alpha": alpha_summary["alpha"],
        "alpha_std": alpha_summary["alpha_std"],
        "alpha_min": alpha_summary["alpha_min"],
        "alpha_max": alpha_summary["alpha_max"],
        "label": "measured",
    }


def host_metrics(
    case_dir: Path,
    *,
    temp: str,
    mobile_group: int,
    fit_start_ps: float,
    fit_end_ps: float,
    alpha_window_fraction: float,
    alpha_min_points: int,
) -> dict[str, Any]:
    run_dir = case_dir / temp
    msd_path = run_dir / "msd.out"
    group_count = msd_group_count(msd_path)
    host_groups = [group for group in range(group_count) if group != mobile_group]
    times, msd = load_combined_msd_series(msd_path, host_groups)
    metrics = msd_metrics_from_series(
        times,
        msd,
        fit_start_ps=fit_start_ps,
        fit_end_ps=fit_end_ps,
        alpha_window_fraction=alpha_window_fraction,
        alpha_min_points=alpha_min_points,
    )
    metrics["groups"] = host_groups
    return metrics


def classify_case(
    metrics: dict[str, Any],
    *,
    sigma_min: float,
    diffusion_r2: float,
    diffusive_alpha_min: float,
    diffusive_alpha_max: float,
    diffusive_alpha_std_max: float,
    flat_alpha_max: float,
    superdiffusive_alpha_min: float,
) -> str:
    if metrics["label"] != "measured":
        return "bad"
    sigma = metrics["sigma"]
    alpha = metrics["alpha"]
    alpha_std = metrics["alpha_std"]
    r2 = metrics["linear_r2"]
    if alpha is None or alpha_std is None or r2 is None:
        return "bad"
    if alpha <= flat_alpha_max:
        return "flat"
    if (
        sigma is not None
        and sigma > sigma_min
        and diffusive_alpha_min <= alpha <= diffusive_alpha_max
        and alpha_std <= diffusive_alpha_std_max
        and r2 >= diffusion_r2
    ):
        return "diffusive"
    if alpha >= superdiffusive_alpha_min:
        return "superdiffusive"
    return "ambiguous"


def classify_host_case(
    metrics: dict[str, Any],
    *,
    host_diffusion_r2: float,
    host_diffusive_alpha_min: float,
    host_diffusive_alpha_max: float,
    host_diffusive_alpha_std_max: float,
    host_msd_slope_min: float,
    host_flat_alpha_max: float,
) -> str:
    if metrics["label"] != "measured":
        return "bad"
    alpha = metrics["alpha"]
    alpha_std = metrics["alpha_std"]
    r2 = metrics["linear_r2"]
    slope = metrics["fit_slope"]
    if alpha is None or alpha_std is None or r2 is None or slope is None:
        return "bad"
    if alpha <= host_flat_alpha_max or slope <= host_msd_slope_min:
        return "flat"
    if (
        host_diffusive_alpha_min <= alpha <= host_diffusive_alpha_max
        and alpha_std <= host_diffusive_alpha_std_max
        and r2 >= host_diffusion_r2
        and slope > host_msd_slope_min
    ):
        return "diffusive"
    return "ambiguous"


def classify_material(args: argparse.Namespace) -> dict[str, Any]:
    material_dir = Path(args.material_dir).resolve()
    case_results: dict[str, dict[str, Any]] = {}
    labels: list[str] = []

    for case_id in args.cases:
        metrics = case_metrics(
            material_dir / case_id,
            temp=args.temp,
            mobile_group=args.mobile_group,
            fit_start_ps=args.fit_start_ps,
            fit_end_ps=args.fit_end_ps,
            alpha_window_fraction=args.alpha_window_fraction,
            alpha_min_points=args.alpha_min_points,
        )
        label = classify_case(
            metrics,
            sigma_min=args.sigma_min,
            diffusion_r2=args.diffusion_r2,
            diffusive_alpha_min=args.diffusive_alpha_min,
            diffusive_alpha_max=args.diffusive_alpha_max,
            diffusive_alpha_std_max=args.diffusive_alpha_std_max,
            flat_alpha_max=args.flat_alpha_max,
            superdiffusive_alpha_min=args.superdiffusive_alpha_min,
        )
        metrics["classification"] = label
        host = host_metrics(
            material_dir / case_id,
            temp=args.temp,
            mobile_group=args.mobile_group,
            fit_start_ps=args.fit_start_ps,
            fit_end_ps=args.fit_end_ps,
            alpha_window_fraction=args.alpha_window_fraction,
            alpha_min_points=args.alpha_min_points,
        )
        host_label = classify_host_case(
            host,
            host_diffusion_r2=args.host_diffusion_r2,
            host_diffusive_alpha_min=args.host_diffusive_alpha_min,
            host_diffusive_alpha_max=args.host_diffusive_alpha_max,
            host_diffusive_alpha_std_max=args.host_diffusive_alpha_std_max,
            host_msd_slope_min=args.host_msd_slope_min,
            host_flat_alpha_max=args.host_flat_alpha_max,
        )
        host["classification"] = host_label
        metrics["host"] = host
        case_results[case_id] = metrics
        labels.append(label)

    host_labels = [case_results[case_id]["host"]["classification"] for case_id in args.cases]
    sigmas = [
        case_results[case_id]["sigma"]
        for case_id in args.cases
        if case_results[case_id]["sigma"] is not None and case_results[case_id]["sigma"] > 0
    ]
    sigma_ratio = max(sigmas) / min(sigmas) if len(sigmas) >= 2 else None

    temp_int = int(float(args.temp))
    previous_melted_temps = [
        int(float(item))
        for item in args.melted_temps.split(",")
        if item.strip()
    ]
    current_melted = all(label == "diffusive" for label in labels) and all(label == "diffusive" for label in host_labels)
    if current_melted:
        melting_status = "melted"
        highest_non_melted_temp = None
        melted_temps = sorted(set(previous_melted_temps + [temp_int]), reverse=True)
    else:
        melting_status = "melted_then_not_melted" if previous_melted_temps else "not_melted"
        highest_non_melted_temp = temp_int
        melted_temps = sorted(set(previous_melted_temps), reverse=True)

    if current_melted:
        status = "melted"
        reason = f"mobile_and_host_diffusive_at_{temp_int}K"
    elif all(label == "diffusive" for label in labels):
        if sigma_ratio is not None and sigma_ratio > args.max_sigma_ratio:
            status = "unconverged_or_mixed"
            reason = "diffusive_but_sigma_spread_high"
        else:
            status = "normal_diffusion"
            reason = f"all_{temp_int}K_repeats_diffusive"
    elif all(label == "flat" for label in labels):
        status = "no_diffusion_candidate"
        reason = f"all_{temp_int}K_repeats_subdiffusive"
    elif any(label == "bad" for label in labels):
        status = "analysis_failed"
        reason = f"missing_or_unreadable_{temp_int}K_msd"
    elif any(label == "superdiffusive" for label in labels):
        status = "unconverged_or_mixed"
        reason = f"superdiffusive_{temp_int}K_not_converged"
    else:
        status = "unconverged_or_mixed"
        reason = f"mixed_{temp_int}K_diffusion"

    return {
        "ICSD-ID": args.icsd_id,
        "status": status,
        "reason": reason,
        "screen_temp": temp_int,
        "melting_status": melting_status,
        "highest_non_melted_temp": highest_non_melted_temp,
        "melted_temps": melted_temps,
        "sigma_ratio": sigma_ratio,
        "cases": case_results,
        "thresholds": {
            "sigma_min": args.sigma_min,
            "diffusion_r2": args.diffusion_r2,
            "diffusive_alpha_min": args.diffusive_alpha_min,
            "diffusive_alpha_max": args.diffusive_alpha_max,
            "diffusive_alpha_std_max": args.diffusive_alpha_std_max,
            "flat_alpha_max": args.flat_alpha_max,
            "superdiffusive_alpha_min": args.superdiffusive_alpha_min,
            "max_sigma_ratio": args.max_sigma_ratio,
            "fit_window_ps": [args.fit_start_ps, args.fit_end_ps],
            "alpha_window_fraction": args.alpha_window_fraction,
            "alpha_min_points": args.alpha_min_points,
            "host_diffusion_r2": args.host_diffusion_r2,
            "host_diffusive_alpha_min": args.host_diffusive_alpha_min,
            "host_diffusive_alpha_max": args.host_diffusive_alpha_max,
            "host_diffusive_alpha_std_max": args.host_diffusive_alpha_std_max,
            "host_msd_slope_min": args.host_msd_slope_min,
            "host_flat_alpha_max": args.host_flat_alpha_max,
        },
    }


def fmt(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "None"
        return f"{value:.6g}"
    return str(value)


def status_row(result: dict[str, Any], cases: tuple[str, ...]) -> dict[str, str]:
    row = {
        "ICSD-ID": result["ICSD-ID"],
        "status": result["status"],
        "reason": result["reason"],
        "screen_temp": fmt(result.get("screen_temp")),
        "melting_status": result.get("melting_status", "not_melted"),
        "highest_non_melted_temp": fmt(result.get("highest_non_melted_temp")),
        "melted_temps": ",".join(str(temp) for temp in result.get("melted_temps", [])) or "None",
    }
    for prefix, key in (
        ("sigma700", "sigma"),
        ("alpha", "alpha"),
        ("alpha_std", "alpha_std"),
        ("linear_r2", "linear_r2"),
    ):
        for case_id in cases:
            row[f"case{case_id}_{prefix}"] = fmt(result["cases"][case_id].get(key))
    for prefix, key in (
        ("host_alpha", "alpha"),
        ("host_linear_r2", "linear_r2"),
        ("host_slope", "fit_slope"),
    ):
        for case_id in cases:
            row[f"case{case_id}_{prefix}"] = fmt(result["cases"][case_id].get("host", {}).get(key))
    return row


def atomic_text(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name, delete=False) as handle:
        handle.write(text)
        temporary = handle.name
    os.replace(temporary, path)


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=STATUS_HEADER, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, handle.getvalue())


def write_status(path: Path, result: dict[str, Any], cases: tuple[str, ...]) -> None:
    write_rows(path, [status_row(result, cases)])


def update_status_table(path: Path, result: dict[str, Any], cases: tuple[str, ...]) -> None:
    row = status_row(result, cases)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("w", encoding="utf-8") as lock_handle:
        if fcntl is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        rows: list[dict[str, str]] = []
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                rows = [old for old in reader if old.get("ICSD-ID") != row["ICSD-ID"]]
        rows.append(row)
        write_rows(path, rows)


def publish_status(material_dir: Path, result: dict[str, Any], root_status: Path | None = None,
                   json_out: Path | None = None, stem: str = 'screen_status') -> None:
    """JSON is authoritative; TSVs are rebuildable projections, each atomically replaced."""
    with (material_dir / '.screen_status.lock').open('a') as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        canonical = material_dir / f'{stem}.json'
        payload = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
        atomic_text(canonical, payload)
        if json_out is not None and json_out != canonical:
            atomic_text(json_out, payload)
        cases = tuple(result.get('cases', {}))
        write_status(material_dir / f'{stem}.tsv', result, cases)
        if root_status is not None:
            update_status_table(root_status, result, cases)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material_dir")
    parser.add_argument("--icsd-id", required=True)
    parser.add_argument("--root-status")
    parser.add_argument("--temp", default="700")
    parser.add_argument("--mobile-group", type=int, default=0)
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--case0-precheck", action="store_true",
                        help="Record case-0 melting evidence and the decision to skip remaining repeats")
    parser.set_defaults(fit_start_ps=TRANSPORT_FIT_START_PS, fit_end_ps=TRANSPORT_FIT_END_PS)
    parser.add_argument("--alpha-window-fraction", type=float, default=0.35)
    parser.add_argument("--alpha-min-points", type=int, default=8)
    parser.add_argument("--sigma-min", type=float, default=0.0)
    parser.add_argument("--diffusion-r2", type=float, default=0.7)
    parser.add_argument("--diffusive-alpha-min", type=float, default=0.85)
    parser.add_argument("--diffusive-alpha-max", type=float, default=1.15)
    parser.add_argument("--diffusive-alpha-std-max", type=float, default=0.25)
    parser.add_argument("--flat-alpha-max", type=float, default=0.35)
    parser.add_argument("--superdiffusive-alpha-min", type=float, default=1.3)
    parser.add_argument("--max-sigma-ratio", type=float, default=100.0)
    parser.add_argument("--host-diffusion-r2", type=float, default=0.7)
    parser.add_argument("--host-diffusive-alpha-min", type=float, default=0.85)
    parser.add_argument("--host-diffusive-alpha-max", type=float, default=1.15)
    parser.add_argument("--host-diffusive-alpha-std-max", type=float, default=0.25)
    parser.add_argument("--host-msd-slope-min", type=float, default=0.02)
    parser.add_argument("--host-flat-alpha-max", type=float, default=0.35)
    parser.add_argument("--melted-temps", default="")
    parser.add_argument("--json-out")
    parser.add_argument("--print-status", action="store_true")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    args.cases = tuple(str(case) for case in args.cases)
    if args.case0_precheck and args.cases != ("0",):
        raise ValueError("case0 precheck must classify exactly case 0")
    result = classify_material(args)
    material_dir = Path(args.material_dir).resolve()
    if args.case0_precheck:
        result["screen_stage"] = "case0_melting_precheck"
        result["repeat_decision"] = {
            "action": "skip_remaining_cases" if result["status"] == "melted" else (
                "stop_analysis_failed" if result["status"] == "analysis_failed" else "continue_planned_cases"),
            "not_scheduled_cases": ["1", "2"] if result["status"] == "melted" else [],
            "scope": "this_temperature_only",
        }
        evidence_dir = material_dir / "case0_melting_screen"
        evidence_dir.mkdir(exist_ok=True)
        evidence = evidence_dir / f"{int(float(args.temp))}.json"
        temporary = evidence.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(evidence)
    publish_status(material_dir, result, Path(args.root_status) if args.root_status else None,
                   Path(args.json_out) if args.json_out else None)
    if args.print_status:
        print(result["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
