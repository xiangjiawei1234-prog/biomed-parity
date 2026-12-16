"""Adaptive piecewise log-linear hazard regression for a single calibration score."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.special import hyp1f1


@dataclass(frozen=True)
class HazardTerm:
    """Product of an optional left time hinge and a score basis function."""

    time_knot: float | None = None
    score: bool = False
    score_knot: float | None = None

    def values(self, t, x):
        value = np.ones_like(x) if not self.score else x
        if self.score_knot is not None:
            value = np.maximum(x - self.score_knot, 0.)
        if self.time_knot is not None:
            value = value * np.maximum(self.time_knot - t, 0.)
        return value

    def parents(self):
        if self.score and self.time_knot is not None:
            yield HazardTerm(self.time_knot)
            yield HazardTerm(None, True, self.score_knot)
            if self.score_knot is not None:
                yield HazardTerm(self.time_knot, True)
        elif self.score_knot is not None:
            yield HazardTerm(None, True)


def _design(terms, t, x):
    return np.column_stack([term.values(t, x) for term in terms])


def _segments(terms, time, x):
    knots = sorted({term.time_knot for term in terms if term.time_knot is not None})
    left = 0.
    for right in [*knots, np.inf]:
        mask = time > left
        if not mask.any():
            break
        end = np.minimum(time[mask], right)
        yield mask, end-left, _design(terms, left, x[mask]), _design(terms, end, x[mask])
        left = right


def _integrate(width, start, end, beta, derivatives):
    # Orient each segment from its larger log hazard. Integrate powers
    # of relative position against the exponential on the unit interval.
    a = np.einsum("ij,j->i", start, beta)
    b = np.einsum("ij,j->i", end, beta)
    change = -np.abs(a-b)
    mass = width * np.exp(np.maximum(a, b))
    zeroth = mass * hyp1f1(1, 2, change)
    if not derivatives:
        return zeroth
    first = mass * hyp1f1(2, 3, change) / 2
    second = mass * hyp1f1(3, 4, change) / 3
    origin = np.where((a >= b)[:, None], start, end)
    slope = start + end - 2 * origin
    moment = origin * zeroth[:, None] + slope * first[:, None]
    cross = np.einsum("n,ni,nj->ij", first, origin, slope)
    information = np.einsum("n,ni,nj->ij", zeroth, origin, origin) + cross + cross.T
    information += np.einsum("n,ni,nj->ij", second, slope, slope)
    return zeroth.sum(), moment.sum(axis=0), information


@dataclass(frozen=True)
class HazardSpline:
    terms: tuple[HazardTerm, ...]
    coefficients: np.ndarray
    covariance: np.ndarray
    log_likelihood: float

    def survival(self, times, scores):
        """Rows are score profiles, columns are requested follow-up times."""
        t, x = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (times, scores))
        if any(a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in (t, x)) or np.any(t < 0):
            raise ValueError("require finite scores and finite nonnegative times")
        rates = np.zeros((len(x), len(t)))
        with np.errstate(over="ignore", under="ignore"):
            for subset, width, start, end in _segments(self.terms, np.tile(t, len(x)), np.repeat(x, len(t))):
                rates.ravel()[subset] += _integrate(width, start, end, self.coefficients, False)
        return np.exp(-rates)


class _Likelihood:
    def __init__(self, t, event, x, terms):
        self.failures = _design(terms, t[event], x[event]).sum(axis=0)
        self.pieces = list(_segments(terms, t, x))

    def evaluate(self, beta):
        value = self.failures @ beta
        score = self.failures.copy()
        info = np.zeros((len(beta), len(beta)))
        for _, width, start, end in self.pieces:
            total, first, second = _integrate(width, start, end, beta, True)
            value -= total
            score -= first
            info += second
        return value, score, info

    def fit(self, terms, beta):
        value, score, info = self.evaluate(beta)
        for _ in range(60):
            direction = np.linalg.solve(info, score)
            improvement = score @ direction
            if improvement < 1e-14:
                return HazardSpline(terms, beta, np.linalg.inv(info), float(value))
            with np.errstate(over="ignore", invalid="ignore"):
                for j in range(25):
                    trial = beta + direction * 2.**-j
                    updated, gradient, curvature = self.evaluate(trial)
                    if np.isfinite(updated) and updated >= value - .01:
                        if updated - value < .01:
                            return HazardSpline(terms, trial, np.linalg.inv(curvature), float(updated))
                        value, score, info, beta = updated, gradient, curvature, trial
                        break
                else:
                    break
        raise ArithmeticError("hazard regression failed to converge")


def _knot_search(values, knots, test):
    """Search order-statistic intervals, refining the best local bracket."""
    x = np.sort(values)
    n = len(x)
    if n < 3 or x[0] == x[-1]:
        return
    if not knots:
        probes = [(n//2, 3*n//4, n-1), (n//4, n//2, 3*n//4), (0, n//4, n//2)]
    else:
        probes = []
        left = 0
        for knot in sorted(knots):
            right = np.searchsorted(x, knot) - 6
            if right >= left:
                middle = min((right+5)//2, right) if left == 0 else (left+right)//2
                probes.append((left, middle, right))
            left = np.searchsorted(x, knot, side="right") + 5
        if left < n:
            probes.append((left, max(left, (n+left-6)//2), n-1))
    if not probes:
        return
    lo, mid, hi = max(probes, key=lambda b: test(x[b[1]]))
    while x[lo] < x[hi]:
        a, b = (lo+mid-1)//2, (hi+mid+1)//2
        if x[lo] == x[mid]:
            a = mid
        elif x[a] == x[mid]:
            a = (a+lo)//2
            if x[a] == x[mid]:
                a = lo
        if x[hi] == x[mid]:
            b = mid
        elif x[b] == x[mid]:
            b = (b+hi)//2
            if x[b] == x[mid]:
                b = hi
        if test(x[mid]) >= max(test(x[a]), test(x[b])):
            break
        if test(x[a]) > test(x[b]):
            hi, mid = mid, a
        else:
            lo, mid = mid, b


def fit_hare(time, event, score, *, maxdim=5, penalty=None, proportional=False, linear=False):
    """Select time and score hinges by Rao addition and hierarchical Wald deletion."""
    t, x = (np.asarray(a, dtype=float) for a in (time, score))
    e = np.asarray(event)
    if (t.ndim != 1 or not len(t) or x.shape != t.shape or e.shape != t.shape or not np.isfinite(t).all()
            or not np.isfinite(x).all() or np.any(t <= 0) or not np.isin(e, [0, 1]).all() or not e.any()):
        raise ValueError("require positive times, finite scores and aligned binary events with at least one failure")
    if not isinstance(maxdim, Integral) or isinstance(maxdim, bool) or maxdim < 1:
        raise ValueError("maxdim must be a positive integer")
    penalty = np.log(len(t)) if penalty is None else penalty
    if not isinstance(penalty, Real) or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    e = e.astype(bool)
    terms = (HazardTerm(),)
    current = _Likelihood(t, e, x, terms).fit(terms, np.array([np.log(e.sum()/t.sum())]))
    path = [current]
    while len(current.terms) < maxdim:
        terms = current.terms
        candidates = {}
        initial = np.r_[current.coefficients, 0.]

        def assess(term):
            if term not in candidates:
                observed = _design(terms + (term,), t, x)
                if np.linalg.cond(np.einsum("ni,nj->ij", observed, observed)) > 1e13:
                    return 0.
                _, gradient, info = _Likelihood(t, e, x, terms+(term,)).evaluate(initial)
                try:
                    value = gradient @ np.linalg.solve(info, gradient)
                except np.linalg.LinAlgError:
                    value = 0.
                candidates[term] = value
            return candidates[term]

        knots = {term.time_knot for term in terms if term.time_knot is not None}
        hinges = {term.score_knot for term in terms if term.score_knot is not None}
        _knot_search(t[e], knots, lambda k: assess(HazardTerm(k)))
        if HazardTerm(None, True) not in terms:
            assess(HazardTerm(None, True))
        elif not linear and len(np.unique(x)) > 2:
            _knot_search(x, hinges, lambda k: assess(HazardTerm(None, True, k)))
        if not proportional:
            for knot in sorted(knots):
                for hinge in [None, *sorted(hinges)]:
                    term = HazardTerm(knot, True, hinge)
                    if term not in terms and all(p in terms for p in term.parents()):
                        assess(term)
        if not candidates or max(candidates.values()) <= 1e-12:
            break
        expanded = terms + (max(candidates, key=candidates.get),)
        try:
            current = _Likelihood(t, e, x, expanded).fit(expanded, initial)
        except (np.linalg.LinAlgError, ArithmeticError):
            break
        path.append(current)
    terms = current.terms
    current = _Likelihood(t, e, x, terms).fit(terms, current.coefficients)
    while len(current.terms) > 1:
        required = {parent for term in current.terms for parent in term.parents()}
        removable = [i for i, term in enumerate(current.terms) if i and term not in required]
        wald = current.coefficients**2 / current.covariance.diagonal()
        drop = min(removable, key=wald.__getitem__)
        terms = current.terms[:drop] + current.terms[drop+1:]
        fitted = np.einsum("ni,i->n", _design(current.terms, t, x), current.coefficients)
        start = np.linalg.lstsq(_design(terms, t, x), fitted, rcond=None)[0]
        current = _Likelihood(t, e, x, terms).fit(terms, start)
        path.append(current)
    best = min(path, key=lambda f: penalty * len(f.terms) - 2*f.log_likelihood)
    # polspline serializes score knots in single precision for prediction.
    exported = tuple(HazardTerm(term.time_knot, term.score, float(np.float32(term.score_knot)))
                     if term.score_knot is not None else term for term in best.terms)
    return HazardSpline(exported, best.coefficients, best.covariance, best.log_likelihood)
