"""Paired replica Fieller inference and paired hierarchical block diagnostics."""
import numpy as np
from scipy.stats import t as student_t


def quadratic_confidence_set(a, b, c):
    """Solve a*h^2+b*h+c<=0; None endpoints denote infinite limits.

    Coefficients are normalized to avoid choosing a unit-dependent tolerance.
    Degenerate linear and constant inequalities are represented explicitly.
    """
    coeff = np.asarray([a,b,c], np.longdouble)
    if not np.isfinite(coeff).all():
        return dict(type='numerical_degeneracy', intervals=[])
    scale = np.max(np.abs(coeff))
    if scale == 0:
        return dict(type='all_real', intervals=[[None,None]])
    a,b,c = coeff/scale
    eps = 64*np.finfo(float).eps
    # Small nonzero quadratic coefficients encode large finite endpoints.
    # Treating them as zero after coefficient normalization changes topology
    # (e.g. 1e-16*h^2-1<=0 is bounded). Only exact zeros are linear/constant.
    if a == 0:
        if b == 0:
            return dict(type='all_real' if c <= 0 else 'empty',
                        intervals=[[None,None]] if c <= 0 else [])
        r = float(-c/b)
        return dict(type='half_line', intervals=[[None,r]] if b > 0 else [[r,None]])
    discriminant = b*b-4*a*c
    disc_tol = eps * max(b*b, abs(4*a*c), np.finfo(np.longdouble).tiny)
    if discriminant < -disc_tol:
        return dict(type='all_real' if a < 0 else 'empty',
                    intervals=[[None,None]] if a < 0 else [])
    if abs(discriminant) <= disc_tol:
        if a < 0:
            return dict(type='all_real', intervals=[[None,None]])
        r = float(-b/(2*a))
        return dict(type='singleton', intervals=[[r,r]])
    root = np.sqrt(discriminant)
    # Stable quadratic roots avoid cancellation for a small finite endpoint.
    q = -.5*(b+np.copysign(root,b))
    roots = sorted([float(q/a),float(c/q)])
    if a > 0:
        return dict(type='finite', intervals=[roots])
    return dict(type='disconnected', intervals=[[None,roots[0]],[roots[1],None]])


def _pairs(pairs):
    p = np.asarray(pairs, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError('finite nonempty (replicas,2) self/collective pairs required')
    return p


def fieller(pairs, confidence=.95):
    """Equal-weight mean conductivity ratio; no repeat filtering by sign.

    Independence is the caller's evidence gate. This function never asserts it.
    """
    p = _pairs(pairs)
    if not 0 < confidence < 1:
        raise ValueError('confidence must lie between zero and one')
    n = len(p)
    A,B = p.mean(axis=0)
    out = dict(n_runs=n,confidence=confidence,mean_A=float(A),mean_B=float(B),
               sigma_ne_mean_mS_cm=float(A),sigma_eh_mean_mS_cm=float(B),
               sigma_cross_mean_mS_cm=float(B-A),
               haven_ratio_exploratory=float(A/B) if A > 0 and B > 0 else None,
               inverse_haven_exploratory=float(B/A) if A > 0 and B > 0 else None,
               cross_fraction=float((B-A)/A) if A > 0 else None,
               replica_range=p.min(axis=0).tolist()+p.max(axis=0).tolist(),
               status='insufficient_replicas',fieller_type='unavailable',
               fieller_intervals=[],haven_ratio_ci_lower=None,haven_ratio_ci_upper=None,
               haven_ratio_estimate=None)
    if n < 3:
        return out
    cov = np.cov(p, rowvar=False, ddof=1)
    mean_cov = cov/n
    critical = float(student_t.ppf((1+confidence)/2,n-1))
    margin = critical*np.sqrt(np.diag(mean_cov))
    a = B*B-critical**2*mean_cov[1,1]
    b = -2*(A*B-critical**2*mean_cov[0,1])
    c = A*A-critical**2*mean_cov[0,0]
    interval = quadratic_confidence_set(a,b,c)
    inverse = quadratic_confidence_set(c,b,a)
    lo, hi = (p.mean(axis=0)-margin), (p.mean(axis=0)+margin)
    out.update(sample_covariance=cov.tolist(),mean_covariance=mean_cov.tolist(),
               t_critical=critical,ci_A=[float(lo[0]),float(hi[0])],
               ci_B=[float(lo[1]),float(hi[1])],
               fieller_type=interval['type'],fieller_intervals=interval['intervals'],
               inverse_fieller_type=inverse['type'],inverse_fieller_intervals=inverse['intervals'],
               fieller_coefficients=[float(a),float(b),float(c)],
               status='ratio_unbounded')
    if interval['type'] in ('finite','singleton'):
        lower,upper = interval['intervals'][0]
        out.update(haven_ratio_ci_lower=lower,haven_ratio_ci_upper=upper,
                   status='finite_nonpositive_or_unresolved')
        if lower > 0 and lo[1] > 0 and A > 0:
            out.update(status='finite_positive',haven_ratio_estimate=float(A/B))
    elif interval['type'] in ('empty','numerical_degeneracy'):
        out['status'] = 'ratio_'+interval['type']
    return out


def hierarchical_bootstrap(block_pairs_by_run, n_boot=2000, seed=20261021):
    """Draw replicas, then paired blocks inside each selected replica.

    No coordinate concatenation, atom sampling, lag sampling, or denominator
    rejection. Equal replica weights apply regardless of block count.
    """
    blocks = [_pairs(x) for x in block_pairs_by_run]
    if not blocks or n_boot < 1:
        raise ValueError('nonempty runs and positive bootstrap count required')
    rng = np.random.default_rng(seed)
    n = len(blocks)
    samples = np.empty((n_boot,2))
    for i in range(n_boot):
        replicas = rng.integers(n,size=n)
        sampled = []
        for r in replicas:
            p = blocks[r]
            sampled.append(p[rng.integers(len(p),size=len(p))].mean(axis=0))
        samples[i] = np.mean(sampled,axis=0)
    denominator_nonpositive = samples[:,1] <= 0
    zero = samples[:,1] == 0
    ratios = np.full(n_boot,np.nan)
    np.divide(samples[:,0],samples[:,1],out=ratios,where=~zero)
    # An interval crossing a denominator pole is reported unbounded, rather
    # than hiding sign-changing samples behind finite percentile endpoints.
    sign_crossing = samples[:,1].min() <= 0 <= samples[:,1].max()
    ratio_interval = None if sign_crossing or zero.any() else np.quantile(ratios,[.025,.975]).tolist()
    return dict(status='hierarchical_diagnostic' if n >= 3 else 'within_run_diagnostic',
                n_runs=n,n_boot=int(n_boot),seed=int(seed),
                block_counts=[len(p) for p in blocks],
                paired_mean_samples=samples,ratio_samples=ratios,
                n_denominator_nonpositive=int(denominator_nonpositive.sum()),
                n_denominator_zero=int(zero.sum()),
                conductivity_percentile_ci=np.quantile(samples,[.025,.975],axis=0).T.tolist(),
                ratio_percentile_ci=ratio_interval,
                ratio_interval_status='denominator_crosses_zero' if sign_crossing else 'finite_percentile',
                point_pair=np.mean([p.mean(axis=0) for p in blocks],axis=0).tolist())
