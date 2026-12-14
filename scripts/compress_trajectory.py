#!/path/to/software/wtools/.venv/bin/python

import argparse
import os
from pathlib import Path
import shlex
import tempfile
import numpy as np

try:
    from ase.io import read, write
    from ase import Atoms
except ImportError:
    read = write = Atoms = None


_ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr "
    "Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_ATOMIC_NUMBERS = {symbol: number for number, symbol in enumerate(_ELEMENTS) if number}


def mdtraj2npz(input_file, output_file, float32=True, delete_input=False):
    input_path = Path(input_file)
    output_path = Path(output_file)
    dtype = np.float32 if float32 else np.float64

    if read is None:
        images = _read_gpumd_xyz(input_path)
    else:
        images = read(input_path, ":")
        if not images:
            raise ValueError(f"trajectory contains no frames: {input_path}")

    try:
        from gpumd_completion import expected_xyz_contract
    except ImportError:
        from .gpumd_completion import expected_xyz_contract
    expected = expected_xyz_contract(input_path.parent, input_path.name)
    if expected is not None:
        if len(images) != expected['frames']:
            raise ValueError(f"trajectory has {len(images)} frames; expected {expected['frames']} frames: {input_path}")
        atom_count = len(images[0]['numbers']) if read is None else len(images[0].numbers)
        if atom_count != expected['atoms']:
            raise ValueError(f"trajectory has {atom_count} atoms; expected {expected['atoms']} atoms: {input_path}")

    ans_dict = {
        "numbers": images[0]["numbers"] if read is None else images[0].numbers,
        "cells": [],
        "positions": [],
        "calc": {},
        "info": {},
    }

    for atoms in images:
        numbers = atoms["numbers"] if read is None else atoms.numbers
        if not np.array_equal(numbers, ans_dict["numbers"]):
            raise ValueError(f"atomic numbers change across frames: {input_path}")
        if read is None:
            ans_dict["cells"].append(atoms["cell"].astype(dtype))
            ans_dict["positions"].append(atoms["positions"].astype(dtype))
            for k, v in atoms["calc"].items():
                ans_dict["calc"].setdefault(k, []).append(v)
            for k, v in atoms["info"].items():
                ans_dict["info"].setdefault(k, []).append(v)
        else:
            ans_dict["cells"].append(atoms.cell.array.astype(dtype))
            ans_dict["positions"].append(atoms.get_positions().astype(dtype))
        if read is not None and atoms.calc is not None:
            for k, v in atoms.calc.results.items():
                if k not in ans_dict["calc"]:
                    ans_dict["calc"][k] = []
                ans_dict["calc"][k].append(v)
        if read is not None and "force" in atoms.arrays and (atoms.calc is None or "forces" not in atoms.calc.results):
            ans_dict["calc"].setdefault("forces", []).append(atoms.arrays["force"])

        if read is not None and atoms.info:
            for k, v in atoms.info.items():
                if k not in ans_dict["info"]:
                    ans_dict["info"][k] = []
                ans_dict["info"][k].append(v)

    ans_dict["cells"] = np.array(ans_dict["cells"], dtype=dtype)
    ans_dict["positions"] = np.array(ans_dict["positions"], dtype=dtype)

    for k in ans_dict["calc"]:
        ans_dict["calc"][k] = np.array(ans_dict["calc"][k])

    for k in ans_dict["info"]:
        try:
            ans_dict["info"][k] = np.array(ans_dict["info"][k])
        except:
            ans_dict["info"][k] = np.array(ans_dict["info"][k], dtype=object)

    save_dict = {
        "numbers": ans_dict["numbers"],
        "cells": ans_dict["cells"],
        "positions": ans_dict["positions"],
    }

    for k, v in ans_dict["calc"].items():
        save_dict[f"calc_{k}"] = v

    for k, v in ans_dict["info"].items():
        save_dict[f"info_{k}"] = v

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".npz", dir=output_path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temp_name, **save_dict)
        validate_npz(temp_name, expected_frames=len(images), expected_atoms=len(ans_dict["numbers"]))
        os.replace(temp_name, output_path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise

    if delete_input:
        input_path.unlink()


def validate_npz(path, *, expected_frames=None, expected_atoms=None):
    with np.load(path, allow_pickle=True) as data:
        required = {"numbers", "cells", "positions"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"compressed trajectory is missing fields: {sorted(missing)}")
        numbers = data["numbers"]
        cells = data["cells"]
        positions = data["positions"]
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError(f"invalid positions shape: {positions.shape}")
        if cells.shape != (positions.shape[0], 3, 3):
            raise ValueError(f"cells/positions frame mismatch: {cells.shape} vs {positions.shape}")
        if len(numbers) != positions.shape[1]:
            raise ValueError(f"numbers/positions atom mismatch: {len(numbers)} vs {positions.shape[1]}")
        if expected_frames is not None and positions.shape[0] != expected_frames:
            raise ValueError(f"frame count mismatch: {positions.shape[0]} vs {expected_frames}")
        if expected_atoms is not None and positions.shape[1] != expected_atoms:
            raise ValueError(f"atom count mismatch: {positions.shape[1]} vs {expected_atoms}")
        if not np.all(np.isfinite(cells)) or not np.all(np.isfinite(positions)):
            raise ValueError("compressed trajectory contains non-finite cell or position values")
        if "calc_forces" in data.files:
            forces = data["calc_forces"]
            if forces.shape != positions.shape or not np.all(np.isfinite(forces)):
                raise ValueError("compressed trajectory contains incomplete or non-finite forces")
        return {"frame_count": int(positions.shape[0]), "atom_count": int(positions.shape[1])}


def npz2image(input_file):
    if Atoms is None:
        raise RuntimeError("ASE is required to return Atoms objects")
    from ase.calculators.singlepoint import SinglePointCalculator

    data = np.load(input_file, allow_pickle=True)

    numbers = data["numbers"]
    cells = data["cells"]
    positions = data["positions"]

    calc_keys = [k for k in data.files if k.startswith("calc_")]
    info_keys = [k for k in data.files if k.startswith("info_")]

    nframe = len(positions)
    images = []

    for i in range(nframe):
        atoms = Atoms(
            numbers=numbers,
            positions=positions[i],
            cell=cells[i],
            pbc=True,
        )

        calc_results = {}
        for k in calc_keys:
            name = k.replace("calc_", "")
            calc_results[name] = data[k][i]

        if calc_results:
            calc = SinglePointCalculator(atoms, **calc_results)
            atoms.calc = calc

        for k in info_keys:
            name = k.replace("info_", "")
            atoms.info[name] = data[k][i]

        images.append(atoms)

    return images


def npz2dumpxyz(input_file, output_file):
    if write is not None:
        write(output_file, npz2image(input_file), append=False)
    else:
        _write_gpumd_xyz(input_file, output_file)


def _comment_fields(comment):
    fields = {}
    for token in shlex.split(comment):
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def _read_gpumd_xyz(path):
    frames = []
    with path.open("r", encoding="utf-8") as handle:
        frame_index = 0
        while True:
            count_line = handle.readline()
            if not count_line:
                break
            if not count_line.strip():
                continue
            atom_count = int(count_line)
            comment = handle.readline().strip()
            fields = _comment_fields(comment)
            lattice = np.fromstring(fields.get("Lattice", ""), sep=" ")
            if lattice.size != 9:
                raise ValueError(f"frame {frame_index} has no valid Lattice field: {path}")
            properties = fields.get("Properties", "").split(":")
            if len(properties) % 3:
                raise ValueError(f"frame {frame_index} has invalid Properties field: {path}")
            offsets = {}
            offset = 0
            for index in range(0, len(properties), 3):
                name, _, width = properties[index : index + 3]
                width = int(width)
                offsets[name] = (offset, width)
                offset += width
            species_key = "species" if "species" in offsets else None
            position_key = "pos" if "pos" in offsets else "position" if "position" in offsets else None
            if species_key is None or position_key is None or offsets[position_key][1] != 3:
                raise ValueError(f"frame {frame_index} lacks species/position properties: {path}")
            numbers = np.empty(atom_count, dtype=np.int64)
            positions = np.empty((atom_count, 3), dtype=float)
            force_key = next((key for key in ("force", "forces") if key in offsets), None)
            if force_key is not None and offsets[force_key][1] != 3:
                raise ValueError(f"frame {frame_index} has invalid force width: {path}")
            forces = np.empty((atom_count, 3), dtype=float) if force_key is not None else None
            for atom_index in range(atom_count):
                row = handle.readline().split()
                if len(row) < offset:
                    raise ValueError(f"frame {frame_index} ended early: {path}")
                symbol = row[offsets[species_key][0]]
                try:
                    numbers[atom_index] = _ATOMIC_NUMBERS[symbol]
                except KeyError as exc:
                    raise ValueError(f"unsupported element symbol {symbol}: {path}") from exc
                start = offsets[position_key][0]
                positions[atom_index] = [float(value) for value in row[start : start + 3]]
                if forces is not None:
                    start = offsets[force_key][0]
                    forces[atom_index] = [float(value) for value in row[start : start + 3]]
            calc = {}
            if forces is not None:
                calc["forces"] = forces
            info = {}
            if "energy" in fields:
                calc["energy"] = float(fields["energy"])
            if "stress" in fields:
                stress = np.fromstring(fields["stress"], sep=" ")
                if stress.size == 9:
                    stress = stress.reshape(3, 3)
                    stress = stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                calc["stress"] = stress
            if "Time" in fields:
                info["Time"] = float(fields["Time"])
            if "virial" in fields:
                virial = np.fromstring(fields["virial"], sep=" ")
                info["virial"] = virial.reshape(3, 3) if virial.size == 9 else virial
            frames.append(
                {
                    "numbers": numbers,
                    "cell": lattice.reshape(3, 3),
                    "positions": positions,
                    "calc": calc,
                    "info": info,
                }
            )
            frame_index += 1
    if not frames:
        raise ValueError(f"trajectory contains no frames: {path}")
    return frames


def _write_gpumd_xyz(input_file, output_file):
    with np.load(input_file, allow_pickle=True) as data, Path(output_file).open("w", encoding="utf-8") as handle:
        numbers = data["numbers"]
        cells = data["cells"]
        positions = data["positions"]
        symbols = [_ELEMENTS[int(number)] for number in numbers]
        for frame_index, frame_positions in enumerate(positions):
            fields = [f'Lattice="{" ".join(map(str, cells[frame_index].reshape(-1)))}"']
            if "info_Time" in data.files:
                fields.insert(0, f"Time={data['info_Time'][frame_index]}")
            if "calc_energy" in data.files:
                fields.append(f"energy={data['calc_energy'][frame_index]}")
            if "info_virial" in data.files:
                fields.append(f'virial="{" ".join(map(str, np.asarray(data["info_virial"][frame_index]).reshape(-1)))}"')
            if "calc_stress" in data.files:
                stress = np.asarray(data["calc_stress"][frame_index])
                if stress.size == 6:
                    xx, yy, zz, yz, xz, xy = stress
                    stress = np.asarray([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
                fields.append(f'stress="{" ".join(map(str, stress.reshape(-1)))}"')
            fields.append("Properties=species:S:1:pos:R:3" + (":forces:R:3" if "calc_forces" in data.files else ""))
            handle.write(f"{len(numbers)}\n{' '.join(fields)}\n")
            for atom_index, (symbol, position) in enumerate(zip(symbols, frame_positions)):
                force_text = ""
                if "calc_forces" in data.files:
                    force_text = " " + " ".join(f"{value:.17g}" for value in data["calc_forces"][frame_index, atom_index])
                handle.write(f"{symbol} {position[0]:.10g} {position[1]:.10g} {position[2]:.10g}{force_text}\n")


def main():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(dest="mode")

    p1 = subparsers.add_parser("to_npz")
    p1.add_argument("input")
    p1.add_argument("output")
    p1.add_argument("--delete-input", action="store_true")
    p1.add_argument("--float64", action="store_true")

    p2 = subparsers.add_parser("from_npz")
    p2.add_argument("input")
    p2.add_argument("output")

    args = parser.parse_args()

    if args.mode == "to_npz":
        mdtraj2npz(args.input, args.output, float32=not args.float64, delete_input=args.delete_input)

    elif args.mode == "from_npz":
        npz2dumpxyz(args.input, args.output)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
