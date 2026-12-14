"""Exact radius-limited periodic site search on CUDA, including triclinic cells."""
from itertools import product
import math

import numpy as np
from pymatgen.core import Lattice

try:
    from numba import cuda
except Exception:
    cuda = None


def build_site_index(cell, fractional, radius):
    """Replicate only images that can approach the reduced unit cell by radius.

    For a Cartesian displacement |d| <= R, each fractional component obeys
    |(d @ inv(H))_i| <= R * |inv(H)[:, i]|. This bounds all relevant images,
    unlike rounding fractional components or assuming just 27 lattice images.
    Cartesian bins of width R then restrict every query to 27 spatial bins.
    """
    cell = np.asarray(cell, dtype=float)
    if (cell.shape != (3, 3) or not np.isfinite(cell).all()
            or abs(np.linalg.det(cell)) < 1e-12
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Require a nonsingular finite cell and positive assignment radius')
    reduced = Lattice(cell).get_lll_reduced_lattice().matrix
    basis = cell @ np.linalg.inv(reduced)
    fractions = (np.asarray(fractional, dtype=float).reshape(-1, 3) @ basis) % 1.0
    reach = radius * np.linalg.norm(np.linalg.inv(reduced), axis=0)
    positions, ids = [], []
    for index, site in enumerate(fractions):
        lower = np.ceil(-reach - site - 1e-12).astype(int)
        upper = np.floor(1 + reach - site + 1e-12).astype(int)
        shifts = np.asarray(list(product(*(range(a, b + 1) for a, b in zip(lower, upper)))))
        positions.append((site + shifts) @ reduced)
        ids.extend([index] * len(shifts))
    corners = np.asarray(list(product((0., 1.), repeat=3))) @ reduced
    points = np.concatenate(positions) if positions else np.empty((0, 3))
    # Include the query cell as well as all indexed images in the bin domain.
    bounds = np.concatenate((points, corners))
    origin = bounds.min(axis=0) - radius
    shape = np.floor((bounds.max(axis=0) - origin) / radius).astype(np.int64) + 2
    bins = np.floor((points - origin) / radius).astype(np.int64)
    keys = (bins[:, 0] * shape[1] + bins[:, 1]) * shape[2] + bins[:, 2]
    order = np.argsort(keys, kind='stable')
    # Sparse occupied-bin keys avoid a dense allocation for elongated cells.
    unique, offsets = np.unique(keys[order], return_index=True)
    offsets = np.append(offsets, keys.shape[0]).astype(np.int64)
    return dict(cell=reduced, basis=basis, origin=origin, shape=shape,
                keys=unique, offsets=offsets, positions=points[order],
                site_ids=np.asarray(ids, dtype=np.int32)[order], radius=float(radius))


if cuda is not None:
    @cuda.jit
    def _query_bins(points, atom_species, point_offset, positions, site_ids,
                    site_species, keys, offsets, origin, shape, width, assignments):
        i = cuda.grid(1)
        if i >= points.shape[0]:
            return
        bx = int(math.floor((points[i, 0] - origin[0]) / width))
        by = int(math.floor((points[i, 1] - origin[1]) / width))
        bz = int(math.floor((points[i, 2] - origin[2]) / width))
        species = atom_species[(point_offset + i) % atom_species.shape[0]]
        best, best_d2 = -1, width * width
        for x in range(bx - 1, bx + 2):
            if x < 0 or x >= shape[0]:
                continue
            for y in range(by - 1, by + 2):
                if y < 0 or y >= shape[1]:
                    continue
                for z in range(bz - 1, bz + 2):
                    if z < 0 or z >= shape[2]:
                        continue
                    key = (x * shape[1] + y) * shape[2] + z
                    lo, hi = 0, keys.shape[0]
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if keys[mid] < key:
                            lo = mid + 1
                        else:
                            hi = mid
                    if lo == keys.shape[0] or keys[lo] != key:
                        continue
                    for j in range(offsets[lo], offsets[lo + 1]):
                        site = site_ids[j]
                        if site_species[site] != species:
                            continue
                        dx = points[i, 0] - positions[j, 0]
                        dy = points[i, 1] - positions[j, 1]
                        dz = points[i, 2] - positions[j, 2]
                        d2 = dx * dx + dy * dy + dz * dz
                        # Deterministic site-index tie break, matching CPU argmin.
                        if d2 < best_d2 or (d2 == best_d2 and (best < 0 or site < best)):
                            best, best_d2 = site, d2
        assignments[i] = best


def assign_sites_cuda(frames, species, sites, cell, radius):
    if cuda is None or not cuda.is_available():
        raise RuntimeError('CUDA site assignment requested but CUDA is unavailable')
    result = np.full(frames.shape[:2], -1, dtype=np.int32)
    if not sites or not result.size:
        return result
    index = build_site_index(cell, [s['fractional_xyz'] for s in sites], radius)
    elements = sorted(set(species) | {s['site_species'] for s in sites})
    labels = {s: i for i, s in enumerate(elements)}
    arrays = [np.asarray([labels[s] for s in species], dtype=np.int32),
              index['positions'], index['site_ids'],
              np.asarray([labels[s['site_species']] for s in sites], dtype=np.int32),
              index['keys'], index['offsets'], index['origin'], index['shape']]
    d_atoms, d_positions, d_ids, d_species, d_keys, d_offsets, d_origin, d_shape = [
        cuda.to_device(np.ascontiguousarray(a)) for a in arrays]
    flattened = np.asarray(frames).reshape(-1, 3)
    flat_result = result.reshape(-1)
    # Bound staging memory independently of trajectory length; float64 preserves
    # radius decisions near site boundaries and matches the CPU metric.
    for start in range(0, len(flattened), 262144):
        stop = min(start + 262144, len(flattened))
        points = ((flattened[start:stop] @ index['basis']) % 1.0) @ index['cell']
        d_points = cuda.to_device(np.ascontiguousarray(points))
        d_result = cuda.device_array(stop - start, dtype=np.int32)
        _query_bins[(stop - start + 255) // 256, 256](
            d_points, d_atoms, start, d_positions, d_ids, d_species,
            d_keys, d_offsets, d_origin, d_shape, radius, d_result)
        d_result.copy_to_host(flat_result[start:stop])
    return result
