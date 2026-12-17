"""Proportional hazards score tests and scaled Schoenfeld residuals."""

from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import null_space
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
    transform: str

    def curve(self, term, *, df=4, points=40):
        """Return x, fitted beta, upper and lower two-SE envelopes as columns."""
        column = self._column(term)
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 2 for v in (df, points)):
            raise ValueError("df and points must be integers of at least two")
        x = self.transformed
        y = self.residuals[:, column]
        keep = np.isfinite(y)
        if df > len(np.unique(x[keep])):
            raise ValueError("not enough distinct event times for spline fit")
        grid = np.linspace(x.min(), x.max(), points)
        # The prediction grid participates in knot selection, including when
        # some strata contribute no residuals for this term.
        both = np.r_[grid, x]
        lo, hi = grid[0], grid[-1]
        knots = np.quantile(both, np.linspace(0, 1, df)[1:-1])
        for boundary, sign in ((lo, 1), (hi, -1)):
            edge = knots == boundary
            if edge.any():
                if edge.all():
                    raise ValueError("all interior knots coincide with one boundary")
                knots[edge] += sign*np.min(np.abs(knots[~edge]-boundary))/8
        full = np.r_[np.repeat(lo, 4), knots, np.repeat(hi, 4)]
        basis = BSpline(full, np.eye(df+2), 3)
        natural = null_space(basis([lo, hi], nu=2))
        design = np.einsum("ni,ij->nj", basis(both), natural)
        observed = design[points:][keep]
        pred = design[:points]
        beta, _, rank, _ = np.linalg.lstsq(observed, y[keep], rcond=1e-7)
        if rank < df:
            raise ValueError("singular spline fit")
        fitted = np.einsum("ni,i->n", pred, beta)
        r = np.linalg.qr(observed, mode="r")
        projection = np.linalg.solve(r.T, pred.T)
        width = 2*np.sqrt(self.variance[column, column]*np.sum(projection**2, axis=0))
        axis = np.exp(grid) if self.transform == "log" else grid
        return np.column_stack((axis, fitted, fitted+width, fitted-width))

    def _column(self, term):
        labels = self.labels[:self.residuals.shape[1]]
        if term not in labels:
            raise ValueError("select a fitted term by name")
        return labels.index(term)

    def plot(self, term, *, df=4, points=40, residuals=True, se=True, hr=False, ax=None):
        """Plot one fitted term and its optional two-SE envelope on a Matplotlib axis."""
        curve = self.curve(term, df=df, points=points)
        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots()
        column = self._column(term)
        x = self.time if self.transform == "log" else self.transformed
        convert = np.exp if hr else np.asarray
        if residuals:
            ax.scatter(x, convert(self.residuals[:, column]), s=14, color="#435466", alpha=.45)
        ax.plot(curve[:, 0], convert(curve[:, 1]), color="#086a74", linewidth=2)
        if se:
            ax.plot(curve[:, 0], convert(curve[:, 2:]), color="#086a74", linestyle="--", linewidth=1)
        if self.transform == "log":
            ax.set_xscale("log")
        if hr:
            ax.set_yscale("log")
        ax.set_xlabel("Time" if self.transform in ("identity", "log") else f"Transformed time ({self.transform})")
        ax.set_ylabel(("HR(t)" if hr else "Beta(t)") + " for " + term)
        return ax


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


def _estimable(sets, p, ties, penalty):
    """Ordered Cholesky pivots on the null information preserve the first copy of a slope."""
    info = sum(s.evaluate(np.zeros(p), ties)[2] for s in sets)
    if penalty is not None:
        info += penalty
    cutoff = np.max(np.diag(info))*np.finfo(float).eps**.75
    keep = np.zeros(p, bool)
    for j in range(p):
        pivot = info[j, j]
        if pivot > cutoff:
            keep[j] = True
            cross = info[j+1:, j]
            info[j+1:, j+1:] -= np.outer(cross, cross)/pivot
    return keep


def _penalty_matrix(penalty, p):
    if penalty is None:
        return None, None
    value = np.asarray(penalty, dtype=float)
    if not np.isfinite(value).all():
        raise ValueError("penalty must be finite")
    if value.shape == (p,):
        if (value < 0).any():
            raise ValueError("ridge penalties must be nonnegative")
        # survival 3.8-6 recycles a vector by column in both diagnostic blocks.
        return np.diag(value), np.broadcast_to(value[:, None], (p, p))
    if value.shape != (p, p) or not np.allclose(value, value.T) or np.linalg.eigvalsh(value).min() < -1e-10:
        raise ValueError("expected a positive semidefinite penalty matrix")
    return value, value


def _effective_df(information, penalty, groups):
    if penalty is None:
        return [len(cols) for cols in groups]
    covariance = np.linalg.inv(information+penalty)
    product = np.einsum("ij,jk->ik", covariance, information)
    sampling = np.einsum("ij,jk->ik", product, covariance)
    dfs = []
    for cols in groups:
        block = np.ix_(cols, cols)
        dfs.append(np.trace(np.linalg.solve(covariance[block], sampling[block])))
    return dfs


def cox_zph(time, event, design, *, entry=None, strata=None, weights=None, offset=None,
            ties="efron", transform="km", terms=None, singledf=False, global_test=True,
            timefix=True, coefficients=None, eps=1e-9, penalty=None):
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
    indices = [np.flatnonzero(code == i) for i in range(len(levels))]

    def risk_sets(matrix):
        return [_RiskSets.build(t, e, matrix, w, rows, entry=entry, offset=off) for rows in indices]

    sets = risk_sets(x)
    penalty, diagnostic = _penalty_matrix(penalty, p)
    keep = _estimable(sets, p, ties, penalty)
    if not keep.any():
        raise ValueError("no estimable Cox slopes")
    full_beta = np.full(p, np.nan)
    if not keep.all():
        index = np.cumsum(keep)-1
        reduced = [(name, index[cols[keep[cols]]]) for name, cols in zip(names, groups)
                   if keep[cols].any()]
        names, groups = zip(*reduced)
        groups = list(groups)
        sets = risk_sets(x[:, keep])
        if penalty is not None:
            penalty = penalty[np.ix_(keep, keep)]
            diagnostic = diagnostic[np.ix_(keep, keep)]
        p = int(keep.sum())
    if coefficients is None:
        beta = _fit_likelihood(sets, p, ties, relative_tolerance=eps, penalty=penalty)[0]
    else:
        supplied = np.asarray(coefficients, dtype=float)
        if supplied.shape != keep.shape or not np.isfinite(supplied[keep]).all() or not np.isnan(supplied[~keep]).all():
            raise ValueError("supply one coefficient per column, using NaN only for redundant slopes")
        beta = supplied[keep]
    full_beta[keep] = beta
    info = np.zeros((2*p, 2*p))
    score = np.zeros(p)
    residual = np.zeros((n, p))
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
    dfs = _effective_df(info[:p, :p], penalty, groups)
    if diagnostic is not None:
        info[:p, :p] += diagnostic
        info[p:, p:] += diagnostic
    tests = []
    blocks = groups + ([np.arange(p)] if global_test else [])
    for i, group in enumerate(blocks):
        indices = np.r_[np.arange(p), p+group]
        inverse = np.linalg.inv(info[np.ix_(indices, indices)])[p:, p:]
        u = score[group]
        df = dfs[i] if i < len(groups) else sum(dfs)
        if i < len(groups) and singledf and len(group) > 1:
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
    scale = np.einsum("ia,ib->ab", projection, np.einsum("ij,jb->ib", average, projection))
    active = used[:, [cols[0] for cols in groups]] > 0
    order = np.lexsort((np.arange(n) if entry is None else -np.arange(n), t, code))
    rows = order[e[order]]
    raw = np.einsum("ni,ij->nj", residual[rows], projection)
    scaled = np.full_like(raw, np.nan)
    for k, mask in enumerate(active):
        loc = np.ix_(code[rows] == k, mask)
        if mask.any():
            scaled[loc] = np.linalg.solve(scale[np.ix_(mask, mask)], raw[loc].T).T + center[mask]
    return CoxZPH(full_beta, names+(("GLOBAL",) if global_test else ()), np.array(tests), t[rows],
                  transformed[rows], scaled, np.linalg.inv(scale), rows,
                  None if strata is None else np.asarray(strata)[rows],
                  "user" if callable(transform) else transform)


def cox_zph_mixed(fit, time, event, design, *, ties, entry=None, strata=None, weights=None,
                  transform="km", terms=None, singledf=False, global_test=True, timefix=True,
                  include_offset=False):
    """Test fixed effects conditional on fitted random effects.

    Use the original fixed design and rows. Specify ties explicitly because coxme
    and survival store their tie handling under different field names.
    """
    x = np.asarray(design, dtype=float)
    beta = np.asarray(fit.coefficients, dtype=float)
    if not isinstance(include_offset, (bool, np.bool_)):
        raise ValueError("include_offset must be logical")
    # coxme 2.2-22 omits the known offset from the stored linear predictor.
    predictor = np.asarray(fit.risk_linear_predictor if include_offset else fit.linear_predictor, dtype=float)
    if x.ndim != 2 or x.shape != (predictor.size, beta.size) or predictor.ndim != 1 or beta.ndim != 1:
        raise ValueError("mixed Cox design must align with fitted rows and fixed slopes")
    fixed = np.einsum("ni,i->n", x, beta)
    return cox_zph(time, event, x, ties=ties, coefficients=beta, offset=predictor-fixed,
                   entry=entry, strata=strata, weights=weights, transform=transform, terms=terms,
                   singledf=singledf, global_test=global_test, timefix=timefix)
