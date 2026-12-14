#!/usr/bin/env python3
"""State and evidence helpers for adaptive pristine repeat reduction."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

try:
    from classify_700k_screen import linear_fit, select_msd_value, load_msd_series, sliding_window_alpha
except ImportError:  # pragma: no cover - supports direct package loading in tests.
    from .classify_700k_screen import linear_fit, select_msd_value, load_msd_series, sliding_window_alpha


LEGACY_SCHEMA = "dpa4c-adaptive-repeat-reduction-v1"
SCHEMA = "dpa4c-adaptive-repeat-reduction-v2"
POLICY_FILENAME = "adaptive_repeat_reduction.json"
CASES = ("0", "1", "2")
TEMPERATURES = (700, 600, 500, 400)
SIGMA_THRESHOLD = 1.0
R2_THRESHOLD = 0.7
ALPHA_THRESHOLD = 0.85
ALPHA_WINDOW_FRACTION = 0.35
ALPHA_MIN_POINTS = 8
FIT_START_PS = 10.0
FIT_END_PS = 30.0
MOBILE_GROUP = 0
_NUMBER = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")


class PolicyError(ValueError):
    """The adaptive policy evidence exists but is not safe to interpret."""


def exploration_temperatures(material_dir):
    if material_dir is not None and (Path(material_dir) / 'temperature_exploration.json').exists():
        state = json.loads((Path(material_dir) / 'temperature_exploration.json').read_text())
        if state.get('mode') == 'high_temperature_supplement':
            from temperature_exploration import planned_temperatures
            return planned_temperatures(Path(material_dir))
        return tuple(range(1300, 399, -100))
    return TEMPERATURES


def policy_path(material_dir: Path) -> Path:
    from temperature_exploration import in_place_supplement
    filename = ('high_temperature_adaptive_repeat_reduction.json'
                if in_place_supplement(material_dir) else POLICY_FILENAME)
    return Path(material_dir) / filename


def _finite(value: Any) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _new_policy() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "enabled": True,
        "temperatures_K": list(TEMPERATURES),
        "cases": list(CASES),
        "retained_case": "0",
        "irreversible": True,
        "thresholds": {
            "sigma_total_mS_cm_lte": SIGMA_THRESHOLD,
            "msd_linear_r2_lt": R2_THRESHOLD,
            "msd_alpha_lt": ALPHA_THRESHOLD,
        },
        "msd_fit": {
            "mobile_group": MOBILE_GROUP,
            "fit_window_ps": [FIT_START_PS, FIT_END_PS],
            "alpha_window_fraction": ALPHA_WINDOW_FRACTION,
            "alpha_min_points": ALPHA_MIN_POINTS,
        },
        "trigger_temperature_K": None,
        "decisions": [],
        "tasks": [],
    }


def load_policy(material_dir: Path) -> dict[str, Any] | None:
    """Return adaptive state, or ``None`` for a legacy material."""

    path = policy_path(Path(material_dir))
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"cannot read adaptive policy {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise PolicyError(f"unsupported adaptive policy schema: {path}")
    if payload.get("enabled") is not True or payload.get("irreversible") is not True:
        raise PolicyError(f"adaptive policy is not enabled/irreversible: {path}")
    if tuple(payload.get("cases", ())) != CASES or tuple(payload.get("temperatures_K", ())) != TEMPERATURES:
        raise PolicyError(f"adaptive policy matrix is invalid: {path}")
    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, dict) or thresholds.get("sigma_total_mS_cm_lte") != SIGMA_THRESHOLD or thresholds.get("msd_linear_r2_lt") != R2_THRESHOLD:
        raise PolicyError(f"adaptive policy thresholds are invalid: {path}")
    if payload["schema"] == SCHEMA:
        if thresholds.get("msd_alpha_lt") != ALPHA_THRESHOLD or payload.get("msd_fit") != _new_policy()["msd_fit"]:
            raise PolicyError(f"adaptive alpha policy is invalid: {path}")
    if not isinstance(payload.get("decisions"), list) or not isinstance(payload.get("tasks"), list):
        raise PolicyError(f"adaptive policy state is invalid: {path}")
    return payload


def init_policy(material_dir: Path) -> dict[str, Any]:
    material_dir = Path(material_dir)
    existing = load_policy(material_dir)
    if existing is not None:
        return existing
    payload = _new_policy()
    _atomic_write(policy_path(material_dir), payload)
    return payload


def _parse_number(token: str) -> float | None:
    if not _NUMBER.fullmatch(token):
        return None
    return _finite(token)


def _read_sigma(path: Path) -> tuple[float | None, str | None]:
    if not path.is_file():
        return None, "missing_cond.dat"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return None, f"unreadable_cond.dat:{type(exc).__name__}"
    found = False
    value: float | None = None
    for line in lines:
        if "Sigma_total:" not in line:
            continue
        found = True
        parts = line.split()
        try:
            index = next(index for index, token in enumerate(parts) if token.rstrip(":") == "Sigma_total")
            candidate = _parse_number(parts[index + 1])
        except (StopIteration, IndexError):
            return None, "invalid_sigma_total"
        if candidate is None:
            return None, "invalid_sigma_total"
        if value is not None:
            return None, "duplicate_sigma_total"
        value = candidate
    if not found or value is None:
        return None, "missing_sigma_total"
    return value, None


def _read_msd_r2(path: Path, mobile_group: int = MOBILE_GROUP) -> tuple[float | None, str | None]:
    if not path.is_file():
        return None, "missing_msd.out"
    times: list[float] = []
    values: list[float] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return None, f"unreadable_msd.out:{type(exc).__name__}"

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        first = _parse_number(tokens[0]) if tokens else None
        if first is None:
            # Preserve the existing parser's treatment of a textual header.
            continue
        numeric = [_parse_number(token) for token in tokens]
        if len(numeric) < 2 or any(value is None for value in numeric):
            return None, "invalid_or_nonfinite_msd"
        numeric_values = [float(value) for value in numeric if value is not None]
        try:
            selected = float(select_msd_value(numeric_values, mobile_group))
        except (IndexError, ValueError):
            return None, "invalid_msd_columns"
        if not math.isfinite(selected):
            return None, "invalid_or_nonfinite_msd"
        times.append(numeric_values[0])
        values.append(selected)

    if len(values) < 3:
        return None, "insufficient_msd_points"
    mask = [FIT_START_PS <= time <= FIT_END_PS for time in times]
    _, r2 = linear_fit([time for time, keep in zip(times, mask) if keep],
                       [value for value, keep in zip(values, mask) if keep])
    if r2 is None or not math.isfinite(r2):
        return None, "invalid_msd_linear_fit"
    return float(r2), None


def read_case_evidence(material_dir: Path, temperature: int, case: str) -> dict[str, Any]:
    run_dir = Path(material_dir) / str(case) / str(int(temperature))
    sigma, sigma_problem = _read_sigma(run_dir / "cond.dat")
    r2, r2_problem = _read_msd_r2(run_dir / "msd.out")
    problems = [problem for problem in (sigma_problem, r2_problem) if problem]
    valid = not problems and sigma is not None and r2 is not None
    alpha = None
    if r2_problem is None:
        times, values = load_msd_series(run_dir / "msd.out", MOBILE_GROUP)
        if all(b > a for a, b in zip(times, times[1:])) and all(value >= 0 for value in values):
            alpha = sliding_window_alpha(
                times, values, fit_start_ps=FIT_START_PS, fit_end_ps=FIT_END_PS,
                window_fraction=ALPHA_WINDOW_FRACTION, min_points=ALPHA_MIN_POINTS,
            )["alpha"]
    return {
        "case": str(case),
        "temperature_K": int(temperature),
        "run_dir": str(run_dir),
        "status": "valid" if valid else "analysis_failed",
        "sigma_total_mS_cm": sigma,
        "msd_linear_r2": r2,
        "alpha": alpha,
        "low_signal": bool(valid and sigma <= SIGMA_THRESHOLD and r2 < R2_THRESHOLD),
        "problems": problems,
    }


def _coerce_evidence(case: str, raw: Mapping[str, Any] | None, temperature: int) -> dict[str, Any]:
    raw = raw or {}
    sigma = _finite(raw.get("sigma_total_mS_cm", raw.get("sigma")))
    r2 = _finite(raw.get("msd_linear_r2", raw.get("linear_r2", raw.get("r2"))))
    alpha = _finite(raw.get("alpha"))
    problems = list(raw.get("problems", [])) if isinstance(raw.get("problems", []), list) else []
    if sigma is None:
        problems.append("missing_or_invalid_sigma_total")
    if r2 is None:
        problems.append("missing_or_invalid_msd_linear_r2")
    valid = not problems and sigma is not None and r2 is not None
    return {
        "case": str(case),
        "temperature_K": int(temperature),
        "run_dir": raw.get("run_dir"),
        "status": "valid" if valid else "analysis_failed",
        "sigma_total_mS_cm": sigma,
        "msd_linear_r2": r2,
        "alpha": alpha,
        "low_signal": bool(valid and sigma <= SIGMA_THRESHOLD and r2 < R2_THRESHOLD),
        "problems": problems,
    }


def decide_cases(
    material_dir: Path | None,
    temperature: int,
    *,
    evidence: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    temperature = int(temperature)
    if temperature not in exploration_temperatures(material_dir):
        raise ValueError(f"unsupported temperature: {temperature}")
    material_dir = Path(material_dir) if material_dir is not None else None
    state = load_policy(material_dir) if material_dir is not None else None
    if evidence is None:
        if material_dir is None:
            raise ValueError("material_dir is required when evidence is not supplied")
        evidence = {
            case: read_case_evidence(material_dir, temperature, case)
            for case in CASES
        }
    cases = {
        case: _coerce_evidence(case, evidence.get(case), temperature)
        for case in CASES
    }
    problems = [
        f"case{case}:{problem}"
        for case in CASES
        for problem in cases[case]["problems"]
    ]
    all_valid = not problems
    alpha_enabled = state is None or state["schema"] == SCHEMA
    low_signal = all_valid and all(cases[case]["low_signal"] for case in CASES)
    alpha_problems = [
        f"case{case}:missing_or_invalid_alpha" for case in CASES
        if alpha_enabled and cases[case]["alpha"] is None
    ]
    low_alpha = alpha_enabled and all_valid and not alpha_problems and all(
        cases[case]["alpha"] < ALPHA_THRESHOLD for case in CASES
    )
    triggered = bool(low_signal or low_alpha)
    problems.extend(alpha_problems)
    decision = "triggered" if triggered else "analysis_failed" if problems else "not_triggered"
    result: dict[str, Any] = {
        "temperature_K": temperature,
        "decision": decision,
        "triggered": triggered,
        "retained_case": "0",
        "thresholds": {
            "sigma_total_mS_cm_lte": SIGMA_THRESHOLD,
            "msd_linear_r2_lt": R2_THRESHOLD,
        },
        "cases": cases,
        "analysis_problems": problems,
        "trigger_reasons": (["all_cases_low_signal"] if low_signal else []) +
                           (["all_cases_alpha_below_threshold"] if low_alpha else []),
    }
    if alpha_enabled:
        result["thresholds"]["msd_alpha_lt"] = ALPHA_THRESHOLD
        result["msd_fit"] = _new_policy()["msd_fit"]

    if state is None:
        return result
    existing_trigger = state.get("trigger_temperature_K")
    if existing_trigger is not None and temperature < int(existing_trigger):
        result["decision"] = "locked_after_trigger"
        result["triggered"] = False
        result["analysis_problems"] = []
        return result
    if existing_trigger is not None and any(
        int(item.get("temperature_K", -1)) == temperature for item in state["decisions"]
    ):
        return next(item for item in state["decisions"] if int(item.get("temperature_K", -1)) == temperature)

    if triggered and existing_trigger is None:
        state["trigger_temperature_K"] = temperature
        _record_lower_temperature_tasks(state, material_dir, temperature)
    state["decisions"] = [
        item for item in state["decisions"] if int(item.get("temperature_K", -1)) != temperature
    ]
    state["decisions"].append(result)
    state["decisions"].sort(key=lambda item: int(item["temperature_K"]), reverse=True)
    _atomic_write(policy_path(material_dir), state)
    return result


def record_case0_non_diffusive(material_dir: Path, temperature: int) -> None:
    """Reduce this and lower exploration temperatures using validated case-0 evidence."""
    from temperature_exploration import case_verdict
    material_dir = Path(material_dir)
    if not (material_dir / 'temperature_exploration.json').exists():
        raise PolicyError('case-0 reduction requires temperature exploration')
    state = load_policy(material_dir)
    if state is None:
        raise PolicyError('case-0 reduction requires enabled adaptive policy')
    result = case_verdict(material_dir / '0' / str(temperature))
    if result['verdict'] != 'non_diffusive':
        raise PolicyError('case 0 must have validated non-diffusive evidence')
    trigger = max(temperature, state.get('trigger_temperature_K') or temperature)
    state['trigger_temperature_K'] = trigger
    _record_lower_temperature_tasks(state, material_dir, trigger)
    for case in ('1', '2'):
        complete = _run_outputs_complete(material_dir / case / str(temperature))
        _record_task(state, case, temperature,
                     'completed_existing' if complete else 'skipped_adaptive',
                     'case 0 non-diffusive at this temperature')
    state['decisions'] = [d for d in state['decisions']
                          if int(d['temperature_K']) != temperature]
    state['decisions'].append(dict(temperature_K=temperature, decision='triggered',
        triggered=True, retained_case='0', trigger_reasons=['case0_non_diffusive'],
        cases={'0': result}))
    _atomic_write(policy_path(material_dir), state)


def _run_outputs_complete(run_dir: Path) -> bool:
    required = (
        "cond.dat",
        "msd.out",
        "thermo.out",
        "dump.npz",
        "postprocess/migration_summary.json",
        "postprocess/migration_site.csv",
        "postprocess/migration_edges.csv",
        "postprocess/migration_site_graph.json",
        "postprocess/unit_cell_graph_features.npz",
    )
    return all((run_dir / name).is_file() and (run_dir / name).stat().st_size > 0 for name in required)


def _record_task(state: dict[str, Any], case: str, temperature: int, status: str, detail: str) -> None:
    entry = {
        "case": str(case),
        "temperature_K": int(temperature),
        "status": status,
        "detail": detail,
    }
    state["tasks"] = [
        item
        for item in state["tasks"]
        if not (str(item.get("case")) == str(case) and int(item.get("temperature_K", -1)) == int(temperature))
    ]
    state["tasks"].append(entry)
    state["tasks"].sort(key=lambda item: (-int(item["temperature_K"]), str(item["case"])))


def _record_lower_temperature_tasks(state: dict[str, Any], material_dir: Path, trigger: int) -> None:
    for temperature in exploration_temperatures(material_dir):
        if temperature >= int(trigger):
            continue
        for case in ("1", "2"):
            run_dir = Path(material_dir) / case / str(temperature)
            if _run_outputs_complete(run_dir):
                _record_task(
                    state,
                    case,
                    temperature,
                    "completed_existing",
                    "complete output existed when adaptive reduction was recorded",
                )
            else:
                _record_task(
                    state,
                    case,
                    temperature,
                    "skipped_adaptive",
                    f"case retained only at 0 after trigger at {int(trigger)} K",
                )


def plan_temperature(material_dir: Path, temperature: int) -> tuple[str, ...]:
    temperature = int(temperature)
    if temperature not in exploration_temperatures(material_dir):
        raise ValueError(f"unsupported temperature: {temperature}")
    state = load_policy(Path(material_dir))
    if state is None:
        return CASES
    trigger = state.get("trigger_temperature_K")
    if any(int(d.get('temperature_K', -1)) == temperature and
           'case0_non_diffusive' in d.get('trigger_reasons', []) for d in state['decisions']):
        return ('0',)
    if trigger is None or temperature >= int(trigger):
        return CASES
    _record_lower_temperature_tasks(state, Path(material_dir), int(trigger))
    _atomic_write(policy_path(Path(material_dir)), state)
    return ("0",)


def adaptive_arrhenius_cases(material_dir: Path) -> tuple[str, ...]:
    state = load_policy(Path(material_dir))
    if state is None:
        return CASES
    skipped = {
        str(item.get("case"))
        for item in state["tasks"]
        if item.get("status") == "skipped_adaptive"
    }
    return tuple(case for case in CASES if case not in skipped)


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("material_dir", type=Path)

    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("material_dir", type=Path)
    plan_parser.add_argument("temperature", type=int)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("material_dir", type=Path)
    evaluate_parser.add_argument("temperature", type=int)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("material_dir", type=Path)

    arrhenius_parser = subparsers.add_parser("arrhenius-cases")
    arrhenius_parser.add_argument("material_dir", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "init":
            init_policy(args.material_dir)
            return 0
        if args.command == "plan":
            try:
                cases = plan_temperature(args.material_dir, args.temperature)
            except PolicyError as exc:
                print(f"adaptive policy ignored: {exc}", file=sys.stderr)
                cases = CASES
            print(" ".join(cases))
            return 0
        if args.command == "evaluate":
            try:
                if load_policy(args.material_dir) is None:
                    print("legacy")
                else:
                    print(decide_cases(args.material_dir, args.temperature)["decision"])
            except PolicyError as exc:
                print(f"adaptive policy analysis_failed: {exc}", file=sys.stderr)
                print("analysis_failed")
            return 0
        if args.command == "status":
            try:
                state = load_policy(args.material_dir)
            except PolicyError as exc:
                print(f"invalid: {exc}")
                return 0
            if state is None:
                print("legacy")
            elif state.get("trigger_temperature_K") is None:
                print("active")
            else:
                print("triggered")
            return 0
        if args.command == "arrhenius-cases":
            try:
                cases = adaptive_arrhenius_cases(args.material_dir)
            except PolicyError as exc:
                print(f"adaptive policy ignored: {exc}", file=sys.stderr)
                cases = CASES
            print(" ".join(cases))
            return 0
    except (OSError, PolicyError, ValueError) as exc:
        print(f"adaptive repeat error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
