"""Penalized B-spline term for an ordinary Cox regression."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.interpolate import BSpline

from ._cox import _RiskSets, _fit_likelihood
from ._survival_inputs import _event_vector, _numeric_vector, _fix_near_ties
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
    boundary: tuple[float, float]
    nterm: int
    degree: int

    def basis(self, values):
        """Evaluate the spline columns with training boundaries and linear tails."""
        return pspline_basis(values, nterm=self.nterm, degree=self.degree, boundary=self.boundary)

    def predict(self, values, *, covariates=None):
        """Return uncentered linear predictors and their conditional standard errors."""
        basis = self.basis(values)
        n = len(basis)
        fixed = np.empty((n, 0)) if covariates is None else np.asarray(covariates, dtype=float)
        if fixed.shape != (n, len(self.coefficients)-basis.shape[1]) or not np.isfinite(fixed).all():
            raise ValueError("new covariates must match the fitted linear terms")
        design = np.column_stack((fixed, basis))
        lp = np.einsum("ni,i->n", design, self.coefficients)
        variance = np.einsum("ni,ij,nj->n", design, self.covariance, design)
        return lp, np.sqrt(np.maximum(0., variance))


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


def _aic_trial(history, column):
    """Bracket the largest information score and interpolate its local maximum."""
    if len(history) <= 2:
        return .95 if len(history) == 1 else .725
    samples = sorted((row[0], row[column]) for row in history)
    i = max(range(len(samples)), key=lambda j: samples[j][1])
    center, height = samples[i]
    if i == 0 or i == len(samples)-1:
        edge, other = (0., samples[1][0]) if i == 0 else (1., samples[-2][0])
        proposed = center+3*(center-other)
        return proposed if 0 < proposed < 1 else edge+.1*(center-edge)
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
                    corrected=False):
    """Select by target df, by AIC (df=0), or fit with fixed theta."""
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
    if (not isinstance(max_steps, Integral) or max_steps < 1 or not np.isfinite(tolerance)
            or tolerance <= 0 or not 0 < eps < 1 or ties not in ("efron", "breslow")):
        raise ValueError("invalid spline search settings or tie handling")
    t = _fix_near_ties(_numeric_vector(time, "time"))
    e = _event_vector(event)
    z = _numeric_vector(values, "values")
    if not e.any() or t.shape != e.shape or t.shape != z.shape:
        raise ValueError("require aligned observations with at least one failure")
    bounds = (z.min(), z.max()) if boundary is None else boundary
    basis = pspline_basis(z, nterm=nterm, degree=degree, boundary=bounds)
    if theta is None and target >= nterm:
        raise ValueError("nterm must exceed target df")
    n, q = basis.shape
    x = np.empty((n, 0)) if covariates is None else np.asarray(covariates, dtype=float)
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError("covariates must be a finite aligned matrix")
    design = np.column_stack((x, basis))
    p = design.shape[1]
    groups = [np.array([j]) for j in range(p-q)] + [np.arange(p-q, p)]
    risk = _RiskSets.build(t, e, design, np.ones(n), np.arange(n))
    differences = np.diff(np.eye(q+1), n=2, axis=0)[:, 1:]
    roughness = np.zeros((p, p))
    roughness[-q:, -q:] = np.einsum("ni,nj->ij", differences, differences)
    history = [] if theta is not None or target == 0 else [(1., 1.), (0., nterm)]
    current = 1-target/nterm if theta is None else theta
    if target == 0:
        current = .5
    halves = 0
    for step in range(max_steps):
        penalty = roughness*(current/(1-current))
        beta, _, _, covariance = _fit_likelihood([risk], p, ties, relative_tolerance=eps, penalty=penalty)
        loglik, _, information = risk.evaluate(beta, ties)
        dfs = np.asarray(_effective_df(information, penalty, groups))
        value = dfs[-1]
        if target == 0:
            failures = int(e.sum())
            adjusted = (value-failures+value*(value+1)/2-1 if failures < value+2
                        else (value+1)/(1-(value+2)/failures)-1)
            history.append((current, loglik, value, loglik-value, loglik-adjusted))
            column = 4 if corrected else 3
            done = step >= 2 and abs(1-history[-1][column]/history[-2][column]) < tolerance
        else:
            history.append((current, value))
            done = theta is not None or (step and abs(value-target) < tolerance)
        if done:
            return CoxPSpline(beta, covariance, design, penalty, dfs, current, np.asarray(history),
                              loglik, tuple(bounds), nterm, degree)
        if target == 0:
            current = _aic_trial(history, column)
        else:
            current, halves = _next(history, target, halves)
    raise ArithmeticError("spline search did not converge within max_steps")
