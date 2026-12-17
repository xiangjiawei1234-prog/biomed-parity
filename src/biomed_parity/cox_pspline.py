"""Penalized B-spline term for an ordinary Cox regression."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.interpolate import BSpline

from ._cox import _RiskSets, _fit_likelihood
from ._survival_inputs import _encode_labels, _event_vector, _numeric_vector, _fix_near_ties
from .cox_zph import _effective_df


@dataclass(frozen=True)
class CoxPSpline:
    coefficients: np.ndarray
    covariance: np.ndarray
    design: np.ndarray
    penalty: np.ndarray
    effective_df: np.ndarray
    theta: float
    history: np.ndarray
    log_likelihood: float
    offset_mean: float
    boundary: tuple[float, float]
    nterm: int
    degree: int

    def basis(self, values):
        """Evaluate the spline columns with training boundaries and linear tails."""
        return pspline_basis(values, nterm=self.nterm, degree=self.degree, boundary=self.boundary)

    def predict(self, values, *, covariates=None, offset=None):
        """Return uncentered linear predictors and their conditional standard errors."""
        return _predict(self, self.basis(values), covariates, offset)


def _predict(fit, basis, covariates, offset):
    n = len(basis)
    fixed = np.empty((n, 0)) if covariates is None else np.asarray(covariates, dtype=float)
    if fixed.shape != (n, len(fit.coefficients)-basis.shape[1]) or not np.isfinite(fixed).all():
        raise ValueError("new covariates must match the fitted linear terms")
    design = np.column_stack((fixed, basis))
    lp = np.einsum("ni,i->n", design, fit.coefficients)
    variance = np.einsum("ni,ij,nj->n", design, fit.covariance, design)
    if offset is not None:
        off = _numeric_vector(offset, "offset")
        if len(off) != n:
            raise ValueError("new offsets must match prediction rows")
        lp += off
    return lp-fit.offset_mean, np.sqrt(np.maximum(0., variance))
def pspline_basis(values, *, nterm=10, degree=3, boundary=None):
    """Equally spaced B-splines, dropping the first column to avoid an intercept."""
    z = _numeric_vector(values, "values")
    if any(not isinstance(v, Integral) or isinstance(v, bool) for v in (degree, nterm)) or degree < 1 or nterm < 3:
        raise ValueError("degree must be positive and nterm at least 3")
    bounds = np.asarray([z.min(), z.max()] if boundary is None else boundary, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("expected increasing finite boundaries")
    lo, hi = bounds
    step = (hi-lo)/nterm
    knots = np.r_[lo+step*np.arange(-degree, nterm), hi+step*np.arange(degree+1)]
    basis = BSpline(knots, np.eye(nterm+degree), degree)
    clipped = np.clip(z, lo, hi)
    design = basis(clipped)
    outside = z != clipped
    if outside.any():
        design[outside] += (z-clipped)[outside, None]*basis(clipped[outside], nu=1)
    return design[:, 1:]


def _next(history, target, halves):
    """Bracket a decreasing df curve and interpolate a local power law."""
    pairs = sorted(history)
    left = max(i for i, (_, value) in enumerate(pairs) if value >= target)
    error = abs(history[-1][1]-target)
    previous = abs(history[-2][1]-target)
    if error > .6*previous and halves < 2:
        return .5*(pairs[left][0]+pairs[left+1][0]), halves+1
    if left == len(pairs)-2 or (left and pairs[left][1]-target < target-pairs[left+1][1]):
        left -= 1
    (a, high), (b, mid), (c, low) = pairs[left:left+3]
    if not high > mid > low:
        raise ValueError("smoothing search needs decreasing effective degrees of freedom")
    exponent = np.log((high-low)/(high-mid))/np.log((c-a)/(b-a))
    return a+(b-a)*((high-target)/(high-mid))**(1/exponent), 0


def _aic_trial(history, column, *, upper=1.):
    """Bracket the largest information score and interpolate its local maximum."""
    if len(history) <= 2:
        return .95 if len(history) == 1 else .725
    samples = sorted((row[0], row[column]) for row in history)
    i = max(range(len(samples)), key=lambda j: samples[j][1])
    center, height = samples[i]
    if i == 0 or i == len(samples)-1:
        edge, other = (0., samples[1][0]) if i == 0 else (upper, samples[-2][0])
        if center == edge:
            return edge+.1*(other-edge)
        proposed = center+3*(center-other)
        return proposed if 0 < proposed < upper else edge+.1*(center-edge)
    left, low = samples[i-1]
    right, high = samples[i+1]
    a, b = center-left, right-center
    up, down = (height-low)/a, (height-high)/b
    proposed = center+.5*(b*up-a*down)/(up+down)
    if (not left < proposed < right or
            (len(history) > 4 and proposed-history[-1][0] > .5*abs(history[-2][0]-history[-3][0]))):
        return center-.38*a if a > b else center+.32*b
    return proposed


def fit_cox_pspline(time, event, values, *, covariates=None, df=None, theta=None, nterm=None,
                    degree=3, boundary=None, ties="efron", tolerance=None, max_steps=10, eps=1e-9,
                    corrected=False, entry=None, strata=None, weights=None, offset=None):
    """Select by target df, by AIC (df=0), or fit with fixed theta."""
    term = PSplineTerm(values, df, theta, nterm, degree, boundary, tolerance, corrected)
    fit = fit_cox_psplines(time, event, {"spline": term}, covariates=covariates, ties=ties,
                           eps=eps, max_steps=max_steps, entry=entry, strata=strata,
                           weights=weights, offset=offset)
    selected = fit.terms["spline"]
    return CoxPSpline(fit.coefficients, fit.covariance, fit.design, fit.penalty, fit.effective_df,
                      selected.theta, selected.history, fit.log_likelihood, fit.offset_mean, selected.boundary,
                      selected.nterm, selected.degree)


@dataclass(frozen=True)
class PSplineTerm:
    values: object
    df: float | None = None
    theta: float | None = None
    nterm: int | None = None
    degree: int = 3
    boundary: tuple[float, float] | None = None
    tolerance: float | None = None
    corrected: bool = False


@dataclass(frozen=True)
class SelectedSpline:
    theta: float
    history: np.ndarray
    boundary: tuple[float, float]
    nterm: int
    degree: int
    columns: np.ndarray


@dataclass(frozen=True)
class CoxAdditiveSpline:
    coefficients: np.ndarray
    covariance: np.ndarray
    design: np.ndarray
    penalty: np.ndarray
    effective_df: np.ndarray
    log_likelihood: float
    offset_mean: float
    terms: dict[str, SelectedSpline]

    def predict(self, values, *, covariates=None, offset=None):
        if not isinstance(values, Mapping) or values.keys() != self.terms.keys():
            raise ValueError("supply all fitted spline names")
        basis = [pspline_basis(values[name], nterm=t.nterm, degree=t.degree, boundary=t.boundary)
                 for name, t in self.terms.items()]
        return _predict(self, np.column_stack(basis), covariates, offset)


@dataclass
class _Search:
    target: float
    tolerance: float
    fixed: bool
    corrected: bool
    current: float
    history: list
    boundary: tuple
    nterm: int
    degree: int
    basis: np.ndarray
    roughness: np.ndarray
    halves: int = 0

    def record(self, loglik, value, failures, step):
        if self.target == 0:
            adjusted = (value-failures+value*(value+1)/2-1 if failures < value+2
                        else (value+1)/(1-(value+2)/failures)-1)
            self.history.append((self.current, loglik, value, loglik-value, loglik-adjusted))
            column = 4 if self.corrected else 3
            return step >= 2 and abs(1-self.history[-1][column]/self.history[-2][column]) < self.tolerance
        self.history.append((self.current, value))
        return self.fixed or (step and abs(value-self.target) < self.tolerance)

    def advance(self):
        if self.target == 0:
            self.current = _aic_trial(self.history, 4 if self.corrected else 3)
        elif not self.fixed:
            self.current, self.halves = _next(self.history, self.target, self.halves)


def _prepare(spec, n):
    values, df, theta, nterm = spec.values, spec.df, spec.theta, spec.nterm
    degree, boundary, tolerance, corrected = spec.degree, spec.boundary, spec.tolerance, spec.corrected
    if theta is not None and df is not None:
        raise ValueError("supply df or theta, not both")
    target = 4 if df is None else df
    if not isinstance(target, Real) or not np.isfinite(target) or (target != 0 and target <= 1):
        raise ValueError("df must exceed one or be zero for AIC")
    if not isinstance(corrected, (bool, np.bool_)) or (corrected and target != 0):
        raise ValueError("corrected AIC requires df=0")
    if target == 0:
        nterm = 15
    if tolerance is None:
        tolerance = 1e-5 if target == 0 else .1
    if nterm is None:
        nterm = round(2.5*target)
    if theta is not None and (not isinstance(theta, Real) or not 0 < theta < 1):
        raise ValueError("theta must lie strictly between zero and one")
    if not isinstance(tolerance, Real) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive")
    z = _numeric_vector(values, "values")
    if len(z) != n:
        raise ValueError("require aligned observations with at least one failure")
    bounds = (z.min(), z.max()) if boundary is None else boundary
    basis = pspline_basis(z, nterm=nterm, degree=degree, boundary=bounds)
    if theta is None and target >= nterm:
        raise ValueError("nterm must exceed target df")
    q = basis.shape[1]
    differences = np.diff(np.eye(q+1), n=2, axis=0)[:, 1:]
    roughness = np.einsum("ni,nj->ij", differences, differences)
    history = [] if theta is not None or target == 0 else [(1., 1.), (0., nterm)]
    current = theta if theta is not None else (.5 if target == 0 else 1-target/nterm)
    return _Search(target, tolerance, theta is not None, corrected, current, history, tuple(bounds),
                   nterm, degree, basis, roughness)


def fit_cox_psplines(time, event, terms, *, covariates=None, entry=None, strata=None, weights=None,
                     offset=None, ties="efron", max_steps=10, eps=1e-9):
    """Jointly update named penalized spline terms on a common Cox risk set."""
    if (not isinstance(terms, Mapping) or not terms
            or any(not isinstance(k, str) or not k or not isinstance(v, PSplineTerm) for k, v in terms.items())):
        raise ValueError("terms must map names to PSplineTerm instances")
    if (not isinstance(max_steps, Integral) or max_steps < 1 or not 0 < eps < 1
            or ties not in ("efron", "breslow")):
        raise ValueError("invalid spline search settings or tie handling")
    t = _numeric_vector(time, "time")
    e = _event_vector(event)
    n = len(t)
    w = np.ones(n) if weights is None else _numeric_vector(weights, "weights")
    off = np.zeros(n) if offset is None else _numeric_vector(offset, "offset")
    if not e.any() or any(len(a) != n for a in (e, w, off)) or np.any(w <= 0):
        raise ValueError("require aligned events, positive weights, offsets and at least one failure")
    if entry is None:
        t = _fix_near_ties(t)
    else:
        entry = _numeric_vector(entry, "entry")
        if len(entry) != n:
            raise ValueError("entry must match time")
        entry, t = np.split(_fix_near_ties(np.r_[entry, t]), 2)
        if np.any(entry >= t):
            raise ValueError("entry must precede exit")
    levels, code = _encode_labels(np.zeros(n) if strata is None else strata, None, n, "strata")
    x = np.empty((n, 0)) if covariates is None else np.asarray(covariates, dtype=float)
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError("covariates must be a finite aligned matrix")
    searches = [_prepare(term, n) for term in terms.values()]
    design = np.column_stack([x]+[s.basis for s in searches])
    p = design.shape[1]
    start = x.shape[1]
    columns = []
    for s in searches:
        end = start+s.basis.shape[1]
        columns.append(np.arange(start, end))
        start = end
    groups = [np.array([j]) for j in range(x.shape[1])] + columns
    sets = [_RiskSets.build(t, e, design, w, np.flatnonzero(code == i), entry=entry, offset=off)
            for i in range(len(levels))]
    penalty = np.zeros((p, p))
    for step in range(max_steps):
        for s, cols in zip(searches, columns):
            penalty[np.ix_(cols, cols)] = s.roughness*(s.current/(1-s.current))
        beta, _, _, covariance = _fit_likelihood(sets, p, ties, relative_tolerance=eps, penalty=penalty)
        loglik = 0.
        info = np.zeros_like(penalty)
        for risk in sets:
            value, _, curvature = risk.evaluate(beta, ties)
            loglik += value
            info += curvature
        dfs = np.asarray(_effective_df(info, penalty, groups))
        done = [s.record(loglik, value, int(e.sum()), step)
                for s, value in zip(searches, dfs[x.shape[1]:])]
        if all(done):
            selected = {name: SelectedSpline(s.current, np.asarray(s.history), s.boundary, s.nterm,
                                             s.degree, cols) for name, s, cols in zip(terms, searches, columns)}
            return CoxAdditiveSpline(beta, covariance, design, penalty, dfs, loglik, float(off.mean()), selected)
        for s in searches:
            s.advance()
    raise ArithmeticError("spline search did not converge within max_steps")
