"""Proportional hazards score tests and scaled Schoenfeld residuals."""

from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy.stats import chi2, rankdata

from ._cox import _RiskSets, _fit_likelihood
from ._survival_inputs import _encode_labels, _event_vector, _fix_near_ties, _numeric_vector


@dataclass(frozen=True)
class CoxZPH:
    coefficients: np.ndarray
    labels: tuple[str, ...]
    table: np.ndarray
    time: np.ndarray
    transformed: np.ndarray
    residuals: np.ndarray
    variance: np.ndarray
    rows: np.ndarray
    strata: np.ndarray | None


def _transform(time, event, entry, transform):
    if callable(transform):
        return np.asarray(transform(time.copy()), dtype=float)
    if transform == "identity":
        return time
    if transform == "rank":
        return rankdata(time)
    if transform == "log":
        if np.any(time <= 0):
            raise ValueError("log transformation needs positive times")
        return np.log(time)
    if transform != "km":
        raise ValueError("unknown time transformation")
    # Pooled, unweighted empirical failure probability just before each exit.
    deaths, count = np.unique(time[event], return_counts=True)
    risk = len(time)-np.searchsorted(np.sort(time), deaths)
    if entry is not None:
        risk -= len(time)-np.searchsorted(np.sort(entry), deaths)
    survival = np.r_[1., np.cumprod(1-count/risk)]
    return 1-survival[np.searchsorted(deaths, time)]


def _groups(terms, p):
    if terms is None:
        terms = {f"x{i+1}": [i] for i in range(p)}
    if not isinstance(terms, Mapping) or not terms:
        raise ValueError("terms must map names to column indices")
    groups = []
    for name, cols in terms.items():
        if not isinstance(name, str) or not name or name == "GLOBAL":
            raise ValueError("invalid term name")
        if not isinstance(cols, (list, tuple, np.ndarray)) or not len(cols) or not all(
                isinstance(i, Integral) and not isinstance(i, bool) for i in cols):
            raise ValueError("term columns must be integer sequences")
        groups.append(np.asarray(cols, dtype=int))
    if sorted(np.concatenate(groups)) != list(range(p)):
        raise ValueError("terms must partition all columns")
    return tuple(terms), groups


def cox_zph(time, event, design, *, entry=None, strata=None, weights=None, offset=None,
            ties="efron", transform="km", terms=None, singledf=False, global_test=True,
            timefix=True, coefficients=None, eps=1e-9):
    """Fit an ordinary Cox model or use supplied fitted slopes, then test time interactions.

    Table columns are chi-square, degrees of freedom and upper-tail probability.
    Rows in the residual matrix correspond to original zero-based event indices in rows.
    """
    t = _numeric_vector(time, "time")
    e = _event_vector(event)
    x = np.asarray(design, dtype=float)
    n = len(t)
    if x.ndim != 2 or len(x) != n or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("design must be a finite matrix with one row per time")
    p = x.shape[1]
    if e.shape != t.shape or not e.any() or ties not in ("efron", "breslow"):
        raise ValueError("require aligned events, at least one failure and efron or breslow ties")
    if any(not isinstance(flag, (bool, np.bool_)) for flag in (singledf, global_test, timefix)):
        raise ValueError("singledf, global_test and timefix must be logical")
    if not isinstance(eps, Real) or not 0 < eps < 1:
        raise ValueError("eps must be between zero and one")
    names, groups = _groups(terms, p)
    w = np.ones(n) if weights is None else _numeric_vector(weights, "weights")
    off = np.zeros(n) if offset is None else _numeric_vector(offset, "offset")
    if w.shape != t.shape or off.shape != t.shape or (w <= 0).any():
        raise ValueError("require aligned positive weights and offsets of matching length")
    if entry is not None:
        entry = _numeric_vector(entry, "entry")
        if entry.shape != t.shape:
            raise ValueError("entry must match time")
        if timefix:
            entry, t = np.split(_fix_near_ties(np.r_[entry,t]), 2)
        if (entry >= t).any():
            raise ValueError("entry must precede exit")
    elif timefix:
        t = _fix_near_ties(t)
    levels, code = _encode_labels(np.zeros(n) if strata is None else strata, None, n, "strata")
    transformed = _transform(t, e, entry, transform)
    if transformed.shape != t.shape or not np.isfinite(transformed).all():
        raise ValueError("transformed times must be a finite aligned vector")
    g = transformed-transformed[e].mean()
    if np.ptp(g[e]) == 0:
        raise ValueError("the transformation must vary across event times")
    sets = [_RiskSets.build(t, e, x, w, np.flatnonzero(code == i), entry=entry, offset=off)
            for i in range(len(levels))]
    beta = (_fit_likelihood(sets, p, ties, relative_tolerance=eps)[0] if coefficients is None
            else _numeric_vector(coefficients, "coefficients"))
    if beta.shape != (p,):
        raise ValueError("coefficient count must match design columns")
    info = np.zeros((2*p, 2*p))
    score = np.zeros(p)
    residual = np.zeros_like(x)
    used = np.zeros((len(sets), p), dtype=int)

    def accumulate(rows, differences, curvature):
        value = g[rows[0]]
        residual[rows] = differences
        score[:] += value*np.einsum("n,ni->i", w[rows], differences)
        info[:p, :p] += curvature
        info[p:, :p] += value*curvature
        info[p:, p:] += value**2*curvature

    for k, subset in enumerate(sets):
        subset.evaluate(beta, ties, event_moments=accumulate)
        used[k] = (np.ptp(subset.design, axis=0) > 0)*subset.status.sum()
    info[:p, p:] = info[p:, :p].T
    tests = []
    blocks = groups + ([np.arange(p)] if global_test else [])
    for i, group in enumerate(blocks):
        indices = np.r_[np.arange(p), p+group]
        inverse = np.linalg.inv(info[np.ix_(indices, indices)])[p:, p:]
        u = score[group]
        df = len(group)
        if i < len(groups) and singledf and df > 1:
            b = beta[group]
            statistic = (b @ u)**2*np.einsum("i,ij,j", b, inverse, b)
            df = 1
        else:
            statistic = np.einsum("i,ij,j", u, inverse, u)
        tests.append((statistic, df, chi2.sf(statistic, df)))
    projection = np.zeros((p, len(groups)))
    center = np.ones(len(groups))
    for j, cols in enumerate(groups):
        used[:, cols] = used[:, cols].max(axis=1, keepdims=True)
        if len(cols) == 1:
            projection[cols, j] = 1
            center[j] = beta[cols[0]]
        else:
            projection[cols, j] = beta[cols]
    common = np.minimum(used[:, :, None], used[:, None, :]).sum(axis=0)
    average = info[:p, :p]/np.maximum(common, 1)
    scale = np.einsum("ia,ij,jb->ab", projection, average, projection)
    active = used[:, [cols[0] for cols in groups]] > 0
    order = np.lexsort((np.arange(n) if entry is None else -np.arange(n), t, code))
    rows = order[e[order]]
    raw = np.einsum("ni,ij->nj", residual[rows], projection)
    scaled = np.full_like(raw, np.nan)
    for k, mask in enumerate(active):
        loc = np.ix_(code[rows] == k, mask)
        if mask.any():
            scaled[loc] = np.linalg.solve(scale[np.ix_(mask, mask)], raw[loc].T).T + center[mask]
    return CoxZPH(beta, names+(("GLOBAL",) if global_test else ()), np.array(tests), t[rows],
                  transformed[rows], scaled, np.linalg.inv(scale), rows,
                  None if strata is None else np.asarray(strata)[rows])
