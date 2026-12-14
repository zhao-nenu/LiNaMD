"""Fixed-cell, identity-preserving continuous displacements and host frame."""
import itertools
import numpy as np
from pymatgen.core import Element, Lattice
from pymatgen.util.coord import pbc_shortest_vectors


def minimum_image(deltas, cell):
    cell = np.asarray(cell, dtype=np.float64)
    delta = np.asarray(deltas, dtype=np.float64)
    inv = np.linalg.inv(cell)
    frac = delta @ inv
    if np.allclose(cell @ cell.T, np.diag(np.diag(cell @ cell.T)), rtol=0, atol=1e-10):
        translations = -np.rint(frac).astype(np.int64)
    else:
        lattice = Lattice(cell)
        # One origin versus a bounded coordinate block: O(B), never an N×N
        # distance matrix. The Cython implementation uses the LLL-reduced basis.
        translations = np.empty(frac.shape, dtype=np.int64)
        flat_frac = frac.reshape(-1,3)
        flat_delta = delta.reshape(-1,3)
        flat_images = translations.reshape(-1,3)
        for start in range(0,len(flat_frac),16384):
            end = min(start+16384,len(flat_frac))
            mic = pbc_shortest_vectors(lattice, np.zeros((1,3)), flat_frac[start:end])[0]
            images = (mic-flat_delta[start:end]) @ inv
            rounded = np.rint(images)
            if not np.allclose(images,rounded,rtol=0,atol=1e-7):
                raise ValueError('mic_noninteger_periodic_translation')
            flat_images[start:end] = rounded.astype(np.int64)
    return delta + translations @ cell, translations


def shortest_lattice_translation(cell):
    reduced = np.asarray(Lattice(cell).get_lll_reduced_lattice().matrix)
    upper = np.min(np.linalg.norm(reduced,axis=1))
    bound = int(np.ceil(upper / np.linalg.svd(reduced,compute_uv=False)[-1]))
    best = upper
    for integer in itertools.product(range(-bound,bound+1),repeat=3):
        if integer != (0,0,0):
            best = min(best,float(np.linalg.norm(np.asarray(integer) @ reduced)))
    return best


def preprocess(data, carrier_species):
    meta = dict(data.get('metadata',{}))
    p = np.asarray(data['positions'],dtype=np.float64)
    numbers = np.asarray(data['numbers'])
    cells = np.asarray(data['cells'],dtype=np.float64)
    times = np.asarray(data['times_ps'],dtype=np.float64)
    if p.ndim != 3 or p.shape[2] != 3 or p.shape[:2] != (len(times),len(numbers)) or len(times)<2:
        raise ValueError('invalid_trajectory_dimensions')
    if numbers.ndim != 1 or not np.all(np.isfinite(numbers)):
        raise ValueError('invalid_atomic_numbers')
    if cells.shape == (3,3):
        cells = np.broadcast_to(cells,(len(times),3,3))
    if cells.shape != (len(times),3,3):
        raise ValueError('cell_shape_mismatch')
    if not np.isfinite(p).all() or not np.isfinite(times).all() or not np.isfinite(cells).all():
        raise ValueError('nonfinite_input')
    cell = cells[0]
    if abs(np.linalg.det(cell)) < 1e-8:
        raise ValueError('singular_cell')
    cell_tolerance = 5e-6 if meta.get('cells_input_dtype') == 'float32' else 1e-8
    if not np.allclose(cells,cell,rtol=0,atol=cell_tolerance):
        raise ValueError('unsupported_variable_cell')
    expected = meta.get('expected_dt_ps')
    if expected is None or not np.isfinite(expected) or expected <= 0:
        raise ValueError('missing_verified_sampling_interval')
    dt = np.diff(times)
    valid = np.isclose(dt,expected,rtol=2e-5,atol=1e-7)
    boundaries = np.r_[0,np.flatnonzero(~valid)+1,len(times)]
    segments = list(zip(boundaries[:-1],boundaries[1:]))
    start,stop = max(segments,key=lambda item:item[1]-item[0])
    if stop-start < 2:
        raise ValueError('no_uniform_continuous_segment')
    if not meta.get('atom_order_evidence'):
        raise ValueError('missing_atom_identity_evidence')
    p = p[start:stop]
    times = times[start:stop]
    if meta.get('native_coordinates_verified',False) and 'native_unwrapped_positions' in data:
        native=np.asarray(data['native_unwrapped_positions'][start:stop],dtype=np.float64)
        if native.shape!=p.shape or not np.isfinite(native).all():raise ValueError('invalid_verified_native_coordinates')
        displacement = native-native[0]
        translations = np.zeros((len(p)-1,len(numbers),3),dtype=np.int64)
        steps = np.diff(native,axis=0)
        grade = 'native_or_image_verified'
    elif meta.get('coordinate_semantics') == 'native_unwrapped_verified':
        displacement = p - p[0]
        translations = np.zeros((len(p)-1,len(numbers),3),dtype=np.int64)
        steps = np.diff(p,axis=0)
        grade = 'native_or_image_verified'
    elif 'image_flags' in data and meta.get('image_flags_verified',False):
        unwrapped = p + np.asarray(data['image_flags'][start:stop]) @ cell
        displacement = unwrapped - unwrapped[0]
        steps = np.diff(unwrapped,axis=0)
        translations = np.diff(np.asarray(data['image_flags'][start:stop]),axis=0)
        grade = 'native_or_image_verified'
    else:
        steps, translations = minimum_image(np.diff(p,axis=0),cell)
        displacement = np.concatenate((np.zeros((1,len(numbers),3)),np.cumsum(steps,axis=0,dtype=np.float64)))
        grade = 'empirical_mic_supported'
    carrier_z = Element(carrier_species).Z
    mobile = numbers == carrier_z
    if not mobile.any():
        raise ValueError('carrier_species_absent')
    candidates = set(meta.get('candidate_mobile_species',['Li','Na'])) | {carrier_species}
    excluded = [Element(s).Z for s in candidates]
    host = ~np.isin(numbers,excluded)
    masses = np.asarray([float(Element.from_Z(int(z)).atomic_mass) for z in numbers])
    raw = displacement[:,mobile].copy()
    if host.any():
        host_displacement = np.einsum('tnc,n->tc',displacement[:,host],masses[host])/masses[host].sum()
        corrected = raw-host_displacement[:,None,:]
        host_state = 'fixed_non_candidate_mobile_species_mass_weighted_stability_requires_diagnostic'
    else:
        host_displacement = None
        corrected = None
        host_state = 'frame_unverified'
    shortest = shortest_lattice_translation(cell)
    norms = np.linalg.norm(steps,axis=-1)
    quantum = float(np.max(np.spacing(np.abs(p.astype(np.float32))))) if meta.get('positions_input_dtype') == 'float32' else float(np.max(np.spacing(np.abs(p))))
    host_path = np.mean(np.sum(displacement[:,host]**2,axis=2),axis=1) if host.any() else None
    host_msd = float(host_path[-1]) if host_path is not None else None
    host_lags = []
    for lag_ps in (10.,20.,30.):
        k = int(round(lag_ps / expected))
        if host.any() and 0 < k < len(displacement):
            diff = displacement[k:,host] - displacement[:-k,host]
            host_lags.append([float(k*expected),float(np.mean(np.sum(diff*diff,axis=2)))])
    positive_lags = np.asarray([row for row in host_lags if row[1]>0])
    host_alpha = float(np.polyfit(np.log(positive_lags[:,0]), np.log(positive_lags[:,1]), 1)[0]) if len(positive_lags)>=2 else None
    host_threshold = float(meta.get('host_long_range_msd_A2_review',4.0))
    host_review = host_msd is None or host_msd > host_threshold
    total_com = np.einsum('tnc,n->tc',displacement,masses)/masses.sum()
    meta.update({'cell_A':cell.tolist(),'volume_A3':float(abs(np.linalg.det(cell))),
                 'carrier_species':carrier_species,'carrier_count':int(mobile.sum()),
                 'atom_count':len(numbers),'host_indices':np.flatnonzero(host).tolist(),
                 'host_mass_amu':masses[host].tolist(),'host_definition':host_state,
                 'host_excluded_mobile_species':sorted(candidates),
                 'host_stability_verified':False, 'host_long_range_review':host_review,
                 'host_review_threshold_A2':host_threshold,'host_lag_msd_10_20_30_A2':host_lags,
                 'host_lag_alpha_10_30':host_alpha,
                 'host_path_mean_A2':float(np.mean(host_path)) if host_path is not None else None,
                 'host_first_half_path_mean_A2':float(np.mean(host_path[:len(host_path)//2])) if host_path is not None else None,
                 'host_second_half_path_mean_A2':float(np.mean(host_path[len(host_path)//2:])) if host_path is not None else None,
                 'host_endpoint_msd_A2':None if host_msd is None else float(host_msd),
                 'unwrap_evidence':grade,'unwrap_grade':grade,'alias_free_proven':grade=='native_or_image_verified',
                 'mic_limitation':'Wrapped retained frames cannot determine missed full-cell windings; small MIC steps are not sufficient proof.',
                 'shortest_lattice_translation_A':shortest,
                 'mic_step_max_A':float(norms.max()),'mic_step_quantiles_A':np.quantile(norms,[.5,.9,.99,.999]).tolist(),
                 'near_half_cell_events':int(np.count_nonzero(norms>=.45*shortest)),
                 'inferred_boundary_components':int(np.count_nonzero(translations)),
                 'inferred_translation_abs_components':np.abs(translations).sum(axis=(0,1)).tolist(),
                 'raw_boundary_components':int(np.count_nonzero(np.abs(np.diff(p,axis=0)@np.linalg.inv(cell))>.5)),
                 'input_frame_count':len(data['times_ps']),'selected_frame_count':len(times),
                 'selected_segment_indices':[int(start),int(stop)],
                 'uniform_segments':[[int(a),int(b)] for a,b in segments],
                 'time_discontinuity_count':int((~valid).sum()),
                 'time_start_ps':float(times[0]),'time_end_ps':float(times[-1]),'dt_ps':float(expected),
                 'quantization_spacing_estimate_A':quantum,'calculation_dtype':'float64',
                 'scope':'species_collective_only',
                 'total_com_endpoint_A':(np.einsum('nc,n->c',displacement[-1],masses)/masses.sum()).tolist()})
    return {'raw':raw,'host_com':corrected,'host_displacement':host_displacement,
            'total_com_displacement':total_com, 'total_com_path_A':total_com,
            'host_msd_path_A2':host_path,
            'inferred_periodic_translations':translations,
            'times_ps':times,'metadata':meta}
