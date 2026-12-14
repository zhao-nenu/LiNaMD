from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np


_PROPERTY_RE = re.compile(r"Properties=(\"[^\"]+\"|\S+)")
_LATTICE_RE = re.compile(r"Lattice=\"([^\"]+)\"")
_TIME_RE = re.compile(r"(?:^|\s)Time=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")

_PROPERTY_ALIASES = {
    "species": "species",
    "mass": "mass",
    "pos": "position",
    "position": "position",
    "unwrapped_position": "unwrapped_position",
    "velocity": "velocity",
    "vel": "velocity",
    "force": "force",
    "forces": "force",
    "group": "group",
}


@dataclass(frozen=True)
class ModelXYZ:
    atom_count: int
    species: list[str]
    cell: np.ndarray
    masses: list[float] | None
    positions: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TrajectoryData:
    atom_count: int
    frame_count: int
    species: list[str]
    cell: np.ndarray
    cells: np.ndarray
    positions: np.ndarray
    unwrapped_positions: np.ndarray
    velocities: np.ndarray | None
    times: np.ndarray
    vdos_unavailable: bool
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _Property:
    raw_name: str
    name: str
    dtype: str
    count: int


def parse_run_in(path: str | Path) -> dict[str, Any]:
    """Parse the GPUMD controls needed for postprocessing provenance."""
    result: dict[str, Any] = {
        "timestep_fs": None,
        "timestep_ps": None,
        "temperature_K": None,
        "ensemble": None,
        "dump_exyz_interval_steps": None,
        "dump_thermo_interval_steps": None,
        "compute_msd_interval_steps": None,
        "compute_msd_correlation_steps": None,
        "compute_rdf_cutoff_angstrom": None,
        "compute_rdf_bins": None,
        "compute_rdf_interval_steps": None,
        "total_run_steps": 0,
    }

    initial_temperature = None
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        keyword = tokens[0].lower()

        if keyword == "time_step" and len(tokens) >= 2:
            result["timestep_fs"] = float(tokens[1])
            result["timestep_ps"] = float(tokens[1]) * 1e-3
        elif keyword == "velocity" and len(tokens) >= 2:
            initial_temperature = _try_float(tokens[1])
        elif keyword == "ensemble" and len(tokens) >= 2:
            result["ensemble"] = tokens[1]
            temperatures = [_try_float(token) for token in tokens[2:]]
            temperatures = [value for value in temperatures if value is not None]
            if temperatures:
                result["temperature_K"] = temperatures[0]
                if len(temperatures) >= 2:
                    result["temperature_start_K"] = temperatures[0]
                    result["temperature_stop_K"] = temperatures[1]
        elif keyword in {"dump_exyz", "dump_xyz"} and len(tokens) >= 2:
            result["dump_exyz_interval_steps"] = int(float(tokens[1]))
        elif keyword == "dump_thermo" and len(tokens) >= 2:
            result["dump_thermo_interval_steps"] = int(float(tokens[1]))
        elif keyword == "compute_msd" and len(tokens) >= 2:
            result["compute_msd_interval_steps"] = int(float(tokens[1]))
            if len(tokens) >= 3:
                result["compute_msd_correlation_steps"] = int(float(tokens[2]))
        elif keyword == "compute_rdf" and len(tokens) >= 4:
            result["compute_rdf_cutoff_angstrom"] = float(tokens[1])
            result["compute_rdf_bins"] = int(float(tokens[2]))
            result["compute_rdf_interval_steps"] = int(float(tokens[3]))
        elif keyword == "run" and len(tokens) >= 2:
            result["total_run_steps"] += int(float(tokens[1]))

    if result["temperature_K"] is None and initial_temperature is not None:
        result["temperature_K"] = initial_temperature
    return result


def read_model_xyz(path: str | Path) -> ModelXYZ:
    frames = _read_extended_xyz(path)
    if len(frames) != 1:
        raise ValueError(f"model.xyz must contain exactly one frame, found {len(frames)}")
    frame = frames[0]
    _require_frame_fields(frame, ("species", "position"))
    return ModelXYZ(
        atom_count=len(frame["species"]),
        species=frame["species"],
        cell=frame["cell"],
        masses=frame.get("mass"),
        positions=frame["position"],
        metadata=frame["metadata"],
    )


def read_dump_xyz(path: str | Path) -> TrajectoryData:
    frames = _read_extended_xyz(path)
    if not frames:
        raise ValueError("dump.xyz contains no frames")
    for frame in frames:
        _require_frame_fields(frame, ("species", "position"))

    atom_count = len(frames[0]["species"])
    species = frames[0]["species"]
    has_velocity = "velocity" in frames[0]
    positions = []
    unwrapped = []
    velocities = []
    cells = []
    times = []

    for index, frame in enumerate(frames):
        if len(frame["species"]) != atom_count:
            raise ValueError("dump.xyz atom count changes across frames")
        if frame["species"] != species:
            raise ValueError("dump.xyz species ordering changes across frames")
        if ("velocity" in frame) != has_velocity:
            raise ValueError("dump.xyz velocity columns are inconsistent across frames")
        positions.append(frame["position"])
        unwrapped.append(frame.get("unwrapped_position", frame["position"]))
        cells.append(frame["cell"])
        times.append(frame["metadata"].get("time", float(index)))
        if has_velocity:
            velocities.append(frame["velocity"])

    return TrajectoryData(
        atom_count=atom_count,
        frame_count=len(frames),
        species=species,
        cell=frames[0]["cell"],
        cells=np.asarray(cells, dtype=float),
        positions=np.asarray(positions, dtype=float),
        unwrapped_positions=np.asarray(unwrapped, dtype=float),
        velocities=np.asarray(velocities, dtype=float) if has_velocity else None,
        times=np.asarray(times, dtype=float),
        vdos_unavailable=not has_velocity,
        metadata={"source_path": str(Path(path)), "missing_velocity": not has_velocity},
    )


def read_msd_out(path: str | Path) -> dict[str, np.ndarray]:
    data = np.loadtxt(path, comments="#", ndmin=2)
    return {"raw": data}


def read_thermo_out(path: str | Path) -> np.ndarray:
    return np.loadtxt(path, comments="#", ndmin=2)


def _read_extended_xyz(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    frames: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        try:
            atom_count = int(lines[index].strip())
        except ValueError as exc:
            raise ValueError(f"Expected atom count at line {index + 1}") from exc
        if index + 1 >= len(lines):
            raise ValueError("Extended XYZ frame is missing its comment line")

        comment = lines[index + 1].strip()
        properties = _parse_properties(comment)
        cell = _parse_lattice(comment)
        time = _parse_time(comment)
        rows = lines[index + 2 : index + 2 + atom_count]
        if len(rows) != atom_count:
            raise ValueError("Extended XYZ frame ended before all atom rows were read")

        frame = _parse_atom_rows(rows, properties)
        frame["cell"] = cell
        frame["metadata"] = {"comment": comment}
        if time is not None:
            frame["metadata"]["time"] = time
        frames.append(frame)
        index += atom_count + 2
    return frames


def _parse_properties(comment: str) -> list[_Property]:
    match = _PROPERTY_RE.search(comment)
    if not match:
        raise ValueError("Extended XYZ comment line is missing Properties")
    spec = match.group(1).strip('"')
    parts = spec.split(":")
    if len(parts) % 3 != 0:
        raise ValueError(f"Malformed Properties specification: {spec}")

    properties = []
    for offset in range(0, len(parts), 3):
        raw_name, dtype, count_text = parts[offset : offset + 3]
        if raw_name not in _PROPERTY_ALIASES:
            raise ValueError(f"Unsupported extended XYZ property: {raw_name}")
        properties.append(
            _Property(
                raw_name=raw_name,
                name=_PROPERTY_ALIASES[raw_name],
                dtype=dtype,
                count=int(count_text),
            )
        )
    return properties


def _parse_lattice(comment: str) -> np.ndarray:
    match = _LATTICE_RE.search(comment)
    if not match:
        raise ValueError("Extended XYZ comment line is missing Lattice")
    values = [float(value) for value in match.group(1).split()]
    if len(values) != 9:
        raise ValueError("Lattice must contain 9 numeric values")
    return np.asarray(values, dtype=float).reshape(3, 3)


def _parse_time(comment: str) -> float | None:
    match = _TIME_RE.search(comment)
    return float(match.group(1)) if match else None


def _parse_atom_rows(rows: list[str], properties: list[_Property]) -> dict[str, Any]:
    parsed: dict[str, list[Any]] = {property.name: [] for property in properties}
    expected_tokens = sum(property.count for property in properties)
    for row in rows:
        tokens = row.split()
        if len(tokens) != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} columns from Properties, found {len(tokens)}"
            )
        token_offset = 0
        for property in properties:
            values = tokens[token_offset : token_offset + property.count]
            token_offset += property.count
            parsed[property.name].append(_convert_property_values(property, values))

    frame: dict[str, Any] = {}
    for name, values in parsed.items():
        if name == "species":
            frame[name] = [str(value) for value in values]
        elif name == "mass":
            frame[name] = [float(value) for value in values]
        elif name == "group":
            frame[name] = [int(value) for value in values]
        else:
            frame[name] = np.asarray(values, dtype=float)
    return frame


def _convert_property_values(property: _Property, values: list[str]) -> Any:
    if property.name == "species":
        if property.count != 1:
            raise ValueError("species property must have count 1")
        return values[0]
    if property.count == 1:
        return float(values[0])
    return [float(value) for value in values]


def _require_frame_fields(frame: dict[str, Any], names: tuple[str, ...]) -> None:
    missing = [name for name in names if name not in frame]
    if missing:
        raise ValueError(f"Extended XYZ frame is missing required fields: {missing}")


def _try_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None
