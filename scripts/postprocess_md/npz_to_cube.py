from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import sys

import numpy as np

if __package__ in {None, ""}:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from postprocess_md.gpumd_io import read_model_xyz
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gpumd_io import read_model_xyz
else:
    from .gpumd_io import read_model_xyz


ANGSTROM_TO_BOHR = 1.889726124565062

ATOMIC_NUMBERS = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
}


@dataclass(frozen=True)
class Structure:
    species: list[str]
    positions: np.ndarray
    cell: np.ndarray
    path: Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert projected probability-density NPZ files to Gaussian cube files for VESTA."
    )
    parser.add_argument("npz", nargs="+", type=Path, help="One or more probability-density NPZ files")
    parser.add_argument("-o", "--output", type=Path, help="Output .cube path, or output directory for multiple NPZ inputs")
    parser.add_argument(
        "--element",
        help="Element to export from a unified unit_cell_graph_features.npz density array. Default: all elements.",
    )
    parser.add_argument(
        "--structure",
        "--cif",
        dest="structure",
        type=Path,
        help="Structure file for atoms in the cube (CIF, VASP/POSCAR/CONTCAR, or GPUMD model.xyz).",
    )
    parser.add_argument(
        "--field",
        default="probability",
        choices=(
            "auto",
            "probability",
            "counts",
            "density_probability",
            "density_counts",
            "number_density",
            "density_number_per_angstrom3",
        ),
        help="NPZ field to write as cube volumetric data (default: probability).",
    )
    parser.add_argument(
        "--no-project-structure",
        action="store_true",
        help="Require identical Cartesian cell orientation; otherwise only a rigid rotation into the NPZ cell is allowed.",
    )
    parser.add_argument(
        "--origin",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Cube sampling origin in Angstrom. Default: the first histogram bin center.",
    )
    args = parser.parse_args(argv)

    jobs: list[tuple[Path, str | None]] = []
    for npz_path in (path.resolve() for path in args.npz):
        with np.load(npz_path) as data:
            field = resolve_field(data.files, args.field)
            if field.startswith("density_element_") and args.element is None:
                elements = [str(element) for element in np.asarray(data["density_element_species"]).tolist()]
                if not elements:
                    raise ValueError(f"{npz_path} contains no elements to export")
                jobs.extend((npz_path, element) for element in elements)
            else:
                jobs.append((npz_path, args.element))

    multiple_outputs = len(jobs) > 1
    if multiple_outputs and args.output is not None and args.output.suffix.lower() == ".cube":
        raise ValueError("--output must be a directory when exporting multiple cube files")

    for npz_path, element in jobs:
        density, cell, field = read_density_npz(npz_path, args.field, element)
        structure = read_structure(args.structure.resolve() if args.structure else find_structure(npz_path, cell))
        if args.no_project_structure:
            if not np.allclose(structure.cell, cell, rtol=1e-6, atol=1e-6):
                raise ValueError("Structure and density cell orientations differ; omit --no-project-structure to allow a rigid rotation")
        else:
            structure = project_structure_to_cell(structure, cell)
        validate_density_structure(npz_path, structure)
        output_source = npz_path.with_name(f"element_{element}.npz") if field.startswith("density_element_") else npz_path
        output_path = resolve_output_path(output_source, args.output, multiple=multiple_outputs)
        origin = np.asarray(args.origin, dtype=float) if args.origin is not None else histogram_origin(npz_path, cell, density.shape)
        write_cube(output_path, density, cell, structure, origin=origin, field=field)
        print(f"Wrote {output_path}")
        print(f"Structure: {structure.path}")
        print(f"Grid: {density.shape}")
        print(f"Field: {field}")
    return 0


def read_density_npz(npz_path: Path, requested_field: str, element: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    with np.load(npz_path) as data:
        field = resolve_field(data.files, requested_field)
        density = np.asarray(data[field], dtype=float)
        if field.startswith("density_element_"):
            if element is None:
                raise ValueError("Unified element density requires --element, for example --element Li")
            elements = np.asarray(data["density_element_species"]).tolist()
            if element not in elements:
                raise ValueError(f"Element {element!r} is absent; available elements: {elements}")
            if density.ndim != 4 or len(density) != len(elements):
                raise ValueError(f"{field} must contain one 3D grid per element")
            density = density[elements.index(element)]
            cell_key = "density_grid_cell" if "density_grid_cell" in data.files else None
        else:
            if element is not None and ("element" not in data.files or str(data["element"].item()) != element):
                raise ValueError("--element does not match the single-element NPZ metadata")
            cell_key = "cell" if "cell" in data.files else "reference_cell" if "reference_cell" in data.files else None
        if cell_key is None:
            raise KeyError(f"{npz_path} lacks the density field's cell; available keys: {list(data.files)}")
        cell = np.asarray(data[cell_key], dtype=float)
    if density.ndim != 3:
        raise ValueError(f"{field} must be a 3D array, got shape {density.shape}")
    if cell.shape != (3, 3):
        raise ValueError(f"{cell_key} must have shape (3, 3), got {cell.shape}")
    if not np.all(np.isfinite(density)):
        raise ValueError(f"{field} contains non-finite values")
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) < 1e-12:
        raise ValueError(f"{cell_key} is singular or contains non-finite values")
    return density, cell, field


def resolve_field(files: list[str], requested_field: str) -> str:
    if requested_field != "auto":
        aliases = {
            "density_probability": ("density_probability", "probability", "density_element_probability"),
            "probability": ("probability", "density_probability", "density_element_probability"),
            "density_counts": ("density_counts", "counts", "density_element_counts"),
            "counts": ("counts", "density_counts", "density_element_counts"),
            "number_density": ("density_number_per_angstrom3", "number_density", "density_element_number_per_angstrom3"),
            "density_number_per_angstrom3": ("density_number_per_angstrom3", "number_density", "density_element_number_per_angstrom3"),
        }
        for name in aliases[requested_field]:
            if name in files:
                return name
        raise KeyError(f"NPZ does not contain {requested_field!r}; available keys: {files}")
    for name in (
        "probability",
        "density_probability",
        "density_element_probability",
        "density_number_per_angstrom3",
        "number_density",
        "density_element_number_per_angstrom3",
        "counts",
        "density_counts",
        "density_element_counts",
    ):
        if name in files:
            return name
    raise KeyError(f"No supported density field found; available keys: {files}")


def resolve_output_path(npz_path: Path, output: Path | None, *, multiple: bool) -> Path:
    if output is None:
        return npz_path.with_suffix(".cube")
    output = output.resolve()
    if multiple or output.suffix.lower() != ".cube":
        return output / npz_path.with_suffix(".cube").name
    return output


def find_structure(npz_path: Path, target_cell: np.ndarray) -> Path:
    with np.load(npz_path) as data:
        for key in ("density_reference_structure_path", "van_hove_unit_cell_source_structure_path"):
            if key in data.files:
                path = Path(str(data[key].item()))
                path = path if path.is_absolute() else npz_path.parent / path
                if not path.is_file():
                    raise FileNotFoundError(f"NPZ reference structure is missing: {path}; pass --structure explicitly")
                return path

    project_root = Path(__file__).resolve().parents[2]
    search_roots = [npz_path.parent]
    if npz_path.is_relative_to(project_root):
        search_roots.extend(parent for parent in npz_path.parent.parents if parent.is_relative_to(project_root))
    candidates: list[Path] = []
    for root in search_roots:
        candidates.extend(sorted(root.glob("*.cif")))
        candidates.extend(sorted(root.glob("*.vasp")))
        for name in ("POSCAR", "CONTCAR", "model.xyz"):
            path = root / name
            if path.exists():
                candidates.append(path)

    seen: set[Path] = set()
    unique = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)

    if not unique:
        raise FileNotFoundError(
            f"No structure file found near {npz_path}. Pass --structure/--cif with a CIF, VASP/POSCAR/CONTCAR, or model.xyz file."
        )

    scored: list[tuple[float, int, Path]] = []
    for path in unique:
        try:
            structure = read_structure(path)
        except Exception:
            continue
        if not same_lattice(structure.cell, target_cell):
            continue
        score = float(np.linalg.norm(structure.cell - target_cell))
        preferred = 0 if path.name != "model.xyz" else 1
        scored.append((score, preferred, path))

    if not scored:
        raise ValueError(f"No structure near {npz_path} has the density lattice; regenerate a mismatched density from the trajectory and original CIF")
    scored.sort(key=lambda item: (item[0], item[1], str(item[2])))
    return scored[0][2]


def read_structure(path: Path) -> Structure:
    if path.name == "model.xyz" or path.suffix.lower() == ".xyz":
        model = read_model_xyz(path)
        return Structure(model.species, np.asarray(model.positions, dtype=float), np.asarray(model.cell, dtype=float), path)
    if path.suffix.lower() == ".cif":
        return read_cif(path)
    return read_vasp(path)


def read_cif(path: Path) -> Structure:
    """Read the first CIF structure, including symmetry-expanded sites."""
    try:
        from pymatgen.io.cif import CifParser
    except ModuleNotFoundError as exc:
        raise RuntimeError("reading CIF requires pymatgen; pass a VASP or model.xyz structure instead") from exc

    parser = CifParser(str(path), occupancy_tolerance=2.0)
    structures = parser.parse_structures(primitive=False, symmetrized=False, on_error="raise")
    if not structures:
        raise ValueError(f"CIF contains no structure: {path}")
    structure = structures[0]
    species = []
    for site in structure:
        if len(site.species) != 1:
            raise ValueError(f"CIF has disordered site {site}: cube atom records need one element per site")
        species.append(site.specie.symbol)
    return Structure(
        species,
        np.asarray(structure.cart_coords, dtype=float),
        np.asarray(structure.lattice.matrix, dtype=float),
        path,
    )


def project_structure_to_cell(structure: Structure, target_cell: np.ndarray) -> Structure:
    if not same_lattice(structure.cell, target_cell):
        raise ValueError(
            "Structure lattice differs from the density lattice. Changing cube atoms cannot repair a density "
            "folded into another cell; regenerate the NPZ from the trajectory and original CIF."
        )
    fractional = structure.positions @ np.linalg.inv(structure.cell)
    fractional = fractional - np.floor(fractional)
    positions = fractional @ target_cell
    return Structure(structure.species, positions, target_cell, structure.path)


def same_lattice(first: np.ndarray, second: np.ndarray) -> bool:
    return bool(
        np.allclose(first @ first.T, second @ second.T, rtol=1e-6, atol=1e-6)
        and np.linalg.det(first) * np.linalg.det(second) > 0.0
    )


def validate_density_structure(npz_path: Path, structure: Structure) -> None:
    with np.load(npz_path) as data:
        keys = ("density_reference_species", "density_reference_fractional_xyz")
        if not any(key in data.files for key in keys):
            return
        if not all(key in data.files for key in keys):
            raise ValueError("NPZ density reference atom metadata is incomplete")
        species = np.asarray(data[keys[0]]).tolist()
        fractional = np.asarray(data[keys[1]], dtype=float)
    if species != structure.species or fractional.shape != structure.positions.shape:
        raise ValueError("Structure atoms differ from the NPZ density reference atoms")
    delta = structure.positions @ np.linalg.inv(structure.cell) - fractional
    delta -= np.rint(delta)
    if not np.all(np.isfinite(delta)) or np.any(np.linalg.norm(delta @ structure.cell, axis=1) > 1e-5):
        raise ValueError("Structure coordinates differ from the NPZ density reference coordinates")


def histogram_origin(npz_path: Path, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    with np.load(npz_path) as data:
        if "density_grid_sampling" in data.files and str(data["density_grid_sampling"].item()) != "bin_center":
            raise ValueError("Unsupported density_grid_sampling; expected bin_center")
        expected = 0.5 * np.sum(cell / np.asarray(shape)[:, None], axis=0)
        for key in ("density_grid_origin_cartesian", "density_grid_origin_fractional"):
            if key in data.files:
                origin = np.asarray(data[key], dtype=float)
                if origin.shape != (3,) or not np.all(np.isfinite(origin)):
                    raise ValueError(f"{key} must contain three finite coordinates")
                if key.endswith("fractional"):
                    origin = origin @ cell
                if not np.allclose(origin, expected, rtol=1e-6, atol=1e-6):
                    raise ValueError(f"{key} disagrees with the histogram bin-center convention")
    return expected


def read_vasp(path: Path) -> Structure:
    raw_lines = [line.rstrip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_lines) < 8:
        raise ValueError(f"{path} is too short to be a VASP structure")

    scale = float(raw_lines[1].split()[0])
    cell = np.asarray([[float(value) for value in raw_lines[index].split()[:3]] for index in range(2, 5)], dtype=float)
    cell *= scale

    names_line = raw_lines[5].split()
    counts_line_index = 6
    if all(_is_int(token) for token in names_line):
        raise ValueError(f"{path} does not include element symbols")
    counts = [int(token) for token in raw_lines[counts_line_index].split()]
    species_names = names_line

    coord_type_index = counts_line_index + 1
    if raw_lines[coord_type_index].lower().startswith("s"):
        coord_type_index += 1
    coord_type = raw_lines[coord_type_index].lower()
    first_position = coord_type_index + 1

    species = [name for name, count in zip(species_names, counts) for _ in range(count)]
    coords = np.asarray(
        [[float(value) for value in raw_lines[first_position + index].split()[:3]] for index in range(sum(counts))],
        dtype=float,
    )
    positions = coords @ cell if coord_type.startswith("d") else coords * scale
    return Structure(species, positions, cell, path)


def write_cube(path: Path, density: np.ndarray, cell: np.ndarray, structure: Structure, origin: np.ndarray, field: str) -> None:
    if len(structure.species) != len(structure.positions):
        raise ValueError("Structure species and position counts differ")
    if not np.allclose(structure.cell, cell, rtol=1e-6, atol=1e-6):
        raise ValueError("Cube structure and grid must use the same cell and Cartesian orientation")

    origin_bohr = origin * ANGSTROM_TO_BOHR
    axis_vectors = cell / np.asarray(density.shape, dtype=float)[:, None]
    axis_vectors_bohr = axis_vectors * ANGSTROM_TO_BOHR

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"Converted from postprocess NPZ field {field}\n")
        handle.write(f"Structure source: {structure.path}\n")
        handle.write(
            f"{len(structure.species):5d}"
            f"{origin_bohr[0]:12.6f}{origin_bohr[1]:12.6f}{origin_bohr[2]:12.6f}\n"
        )
        for count, vector in zip(density.shape, axis_vectors_bohr):
            handle.write(f"{count:5d}{vector[0]:12.6f}{vector[1]:12.6f}{vector[2]:12.6f}\n")
        for symbol, position in zip(structure.species, structure.positions):
            atomic_number = ATOMIC_NUMBERS.get(symbol)
            if atomic_number is None:
                raise KeyError(f"Unknown element symbol {symbol!r}; add it to ATOMIC_NUMBERS")
            position_bohr = position * ANGSTROM_TO_BOHR
            handle.write(
                f"{atomic_number:5d}{float(atomic_number):12.6f}"
                f"{position_bohr[0]:12.6f}{position_bohr[1]:12.6f}{position_bohr[2]:12.6f}\n"
            )
        flat = density.ravel(order="C")
        for start in range(0, flat.size, 6):
            values = flat[start : start + 6]
            handle.write("".join(f"{value:13.5e}" for value in values))
            handle.write("\n")


def _is_int(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
