"""Fixed-window signed OLS; errors across lag points are not independent."""
import numpy as np

E_CHARGE = 1.602176634e-19
KB = 1.380649e-23


def _ols(t, y):
    slope, intercept = np.linalg.lstsq(np.column_stack([t, np.ones(len(t))]), y, rcond=None)[0]
    residual = y - (slope*t + intercept)
    ss = np.sum((y-y.mean())**2)
    return float(slope), float(intercept), (float(1-np.sum(residual**2)/ss) if ss > 0 else None), residual


def fit(curves, window, N, V, T, min_points=20):
    """Fit same lag points to S/C/X; V in A^3, T in K, charge +e.

    The caller enforces whole-trajectory 20% W0 and block >=3*lag rules,
    since block diagnostics deliberately have a different admissible fraction.
    """
    if N < 1 or int(N) != N or not np.isfinite([V, T]).all() or min(V, T) <= 0:
        raise ValueError("positive carrier count, volume and temperature required")
    lo, hi = map(float, window)
    if not 0 <= lo < hi:
        raise ValueError("window must have increasing nonnegative endpoints")
    t = np.asarray(curves['lag_ps'], dtype=float)
    m = (t >= lo-1e-10) & (t <= hi+1e-10)
    result = dict(status='insufficient_fit_points', n_fit_points=int(m.sum()),
                  requested_window_start_ps=lo, requested_window_end_ps=hi,
                  carrier_count=int(N), volume_A3=float(V), temperature_used_K=float(T))
    if m.sum() < min_points:
        return result
    t = t[m]
    for label in ('S', 'C', 'X'):
        y = np.asarray(curves[label+'_trace'])[m]
        if not np.isfinite(y).all():
            return dict(result, status='nonfinite_curve')
        slope, intercept, r2, residual = _ols(t, y)
        result.update({'a_'+label:slope, 'intercept_'+label:intercept,
                       'r2_'+label:r2, 'residual_rms_'+label:float(np.sqrt(np.mean(residual**2)))})
    # Derive X using the same linear operator, preserving identities exactly.
    result['a_X'] = result['a_C']-result['a_S']
    prefactor = E_CHARGE**2 * 1e-8 / (6 * V * 1e-30 * KB * T) * 10
    a, b = result['a_S'], result['a_C']
    s = np.asarray(curves['S_trace'])[m]
    positive = (t > 0) & (s > 0)
    alpha = _ols(np.log(t[positive]), np.log(s[positive]))[0] if positive.sum() >= 2 else None
    positive_ratio = a > 0 and b > 0
    result.update(status=('ok' if positive_ratio else 'collective_unresolved' if a > 0 else 'self_diffusion_unresolved'),
                  a_unit='A^2/ps', fit_method='OLS_with_intercept',
                  fit_start_ps=float(t[0]), fit_end_ps=float(t[-1]), alpha=alpha,
                  sigma_ne_mS_cm=a*prefactor, sigma_eh_mS_cm=b*prefactor,
                  sigma_cross_mS_cm=(b-a)*prefactor,
                  D_self_cm2_s=a/(6*N)*1e-4, D_sigma_cm2_s=b/(6*N)*1e-4,
                  haven_ratio_exploratory=a/b if positive_ratio else None,
                  inverse_haven_exploratory=b/a if positive_ratio else None,
                  cross_fraction=(b-a)/a if a > 0 else None)
    if 'S_tensor6' in curves:
        for label in ('S','C','X'):
            slopes = np.linalg.lstsq(np.column_stack([t, np.ones(len(t))]),
                                    np.asarray(curves[label+'_tensor6'])[m], rcond=None)[0][0]
            result['a_'+label+'_tensor6'] = slopes.tolist()
            result['sigma_'+dict(S='ne', C='eh', X='cross')[label]+'_tensor6_mS_cm'] = (slopes*3*prefactor).tolist()
    return result
