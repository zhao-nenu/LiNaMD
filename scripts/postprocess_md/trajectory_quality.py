"""Reject catastrophic GPUMD temperatures without qualifying MD production quality."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .gpumd_io import parse_run_in, read_thermo_out


TEMPERATURE_GUARD_CONTRACT = "md-catastrophic-temperature-guard-v1"
TEMPERATURE_GUARD_CRITERION = "Any nonfinite or nonpositive temperature, or median temperature greater than 10 times the constant target"


def assess_trajectory_temperature(run_dir: Path) -> dict[str, Any]:
    """Read only small control/thermo files; callers must accept only ``passed``."""
    run_dir = Path(run_dir).resolve()
    run_in = run_dir / "run.in"
    thermo_path = run_dir / "thermo.out"
    evidence: dict[str, Any] = {
        "schema_version": TEMPERATURE_GUARD_CONTRACT,
        "status": "unchecked",
        "reasons": [],
        "interpretation": "rejection-only; not production thermal qualification",
        "criterion": TEMPERATURE_GUARD_CRITERION,
        "run_dir": str(run_dir),
        "run_in_path": str(run_in),
        "thermo_path": str(thermo_path),
        "target_temperature_K": None,
        "median_target_ratio_limit": 10.0,
        "temperature_column_index": 0,
        "sample_count": 0,
        "temperature_K": {"min": None, "median": None, "max": None},
        "median_target_ratio": None,
        "nonfinite_temperature_count": 0,
        "nonpositive_temperature_count": 0,
        "samples_above_10x_target": None,
    }
    for prefix, path in (("run_in", run_in), ("thermo", thermo_path)):
        evidence[prefix + "_sha256"] = None
        try:
            with path.open("rb") as handle:
                evidence[prefix + "_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError:
            evidence["reasons"].append(prefix + "_unavailable")
    if evidence["reasons"]:
        return evidence

    target = None
    try:
        commands = [line.split("#", 1)[0].split() for line in run_in.read_text(encoding="utf-8").splitlines()]
        ensembles = [tokens for tokens in commands if tokens and tokens[0].lower() == "ensemble"]
        if len(ensembles) != 1 or len(ensembles[0]) < 5 or not ensembles[0][1].startswith(("nvt_", "npt_")):
            evidence["reasons"].append("missing_or_ambiguous_thermostatted_ensemble")
            return evidence
        # Cross-check exact target arguments: the shared parser skips bad tokens
        # and otherwise permits velocity-temperature fallback or multiple stages.
        start, stop = float(ensembles[0][2]), float(ensembles[0][3])
        config = parse_run_in(run_in)
        target = float(config["temperature_K"])
        if not np.all(np.isfinite([target, start, stop])) or min(target, start, stop) <= 0:
            evidence["reasons"].append("invalid_target_temperature")
            target = None
        elif start != stop or target != start:
            evidence["reasons"].append("nonconstant_target_temperature")
            target = None
        else:
            evidence["target_temperature_K"] = target
    except (OSError, TypeError, ValueError):
        evidence["reasons"].append("missing_or_malformed_target_temperature")
        target = None
    if evidence["reasons"]:
        return evidence

    try:
        with thermo_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.lstrip().startswith("#"):
                    header = line.lstrip()[1:].split()
                    if header[:1] == ["columns"] and header[1:4] != ["T", "KE", "PE"]:
                        evidence["reasons"].append("incompatible_thermo_columns")
                        return evidence
        thermo = read_thermo_out(thermo_path)
    except (OSError, ValueError):
        evidence["reasons"].append("malformed_thermo")
        return evidence
    if thermo.ndim != 2 or thermo.shape[0] == 0 or thermo.shape[1] < 3:
        evidence["reasons"].append("empty_or_malformed_thermo")
        return evidence
    # Raw GPUMD thermo columns start with T, KE, PE; there is no time column.
    temperatures = thermo[:, 0]
    finite = np.isfinite(temperatures)
    evidence["sample_count"] = int(len(temperatures))
    evidence["nonfinite_temperature_count"] = int(np.count_nonzero(~finite))
    evidence["nonpositive_temperature_count"] = int(np.count_nonzero(temperatures <= 0))
    invalid = False
    if not np.all(finite):
        evidence["reasons"].append("nonfinite_temperature")
        invalid = True
    if evidence["nonpositive_temperature_count"]:
        evidence["reasons"].append("nonpositive_temperature")
        invalid = True
    if np.all(finite):
        median = float(np.median(temperatures))
        evidence["temperature_K"] = {"min": float(np.min(temperatures)), "median": median, "max": float(np.max(temperatures))}
        if target is not None:
            evidence["median_target_ratio"] = median / target
            if median > 10.0 * target:
                evidence["reasons"].append("catastrophic_median_temperature")
                invalid = True
    if target is not None:
        evidence["samples_above_10x_target"] = int(np.count_nonzero(temperatures > 10.0 * target))
    evidence["status"] = "invalid" if invalid else "unchecked" if evidence["reasons"] else "passed"
    return evidence
