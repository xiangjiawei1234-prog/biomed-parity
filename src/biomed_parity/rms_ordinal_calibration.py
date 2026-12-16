"""Fixed-horizon ordinal model calibration with moving Kaplan-Meier estimates."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._lowess import _lowess
from ._supsmu import _supsmu
from .hare import fit_hare
from .calibration import _validation_plan, _validation_summary
from .ordinal_censoring import encode_censored_ordinal
from .rms_fastbw import BackwardElimination, _term_indices, fast_backward
from .rms_ordinal import _finite_array, _inverse_link, _link, fit_ordinal


@dataclass(frozen=True)
class OrdinalCalibration:
    predicted: np.ndarray
    grid: np.ndarray
    original: np.ndarray
    training: np.ndarray
    test: np.ndarray
    lower: np.ndarray | None
    upper: np.ndarray | None
    optimism: np.ndarray
    corrected: np.ndarray
    counts: np.ndarray
    calibrated: np.ndarray
    calibrated_corrected: np.ndarray
    failed_replicates: tuple[int, ...]
    term_names: tuple[str, ...]
    original_selection: BackwardElimination | None
    bootstrap_kept: np.ndarray | None


def _km(time, event, horizon):
    if event.all():
        return np.mean(time > horizon)
    values, code, counts = np.unique(time, return_inverse=True, return_counts=True)
    risk = len(time) - np.cumsum(counts) + counts
    events = np.bincount(code.reshape(-1), weights=event)
    return np.prod((1 - events / risk)[values <= horizon])


def _moving_curve(score, time, event, horizon, target, radius, smoother, *,
                  space="n", nignore=10, varyeps=False, xinc=None, xlim=None, bass=8, span=.25):
    n = len(time)
    if event.sum() < 5 or (xlim is None and n < 2 * nignore):
        return np.full_like(target, np.nan)
    order = np.argsort(score, kind="stable")
    x, t, e = score[order], time[order], event[order]
    if space == "n":
        step = max(n // 200, 1) if xinc is None else xinc
        centers = np.arange(nignore - 1, n - nignore + 1, step)
        if len(centers) < 2:
            return np.full_like(target, np.nan)
        if varyeps:
            radius = min(radius, (centers[-1] - centers[0] - 2 * step) // 2)
            if radius < 0:
                raise ValueError("insufficient centers for adaptive windows")
        windows = [slice(max(0, i - radius), i + radius + 1) for i in centers]
        means = np.array([x[w].mean() for w in windows])
    else:
        if xlim is None:
            lo, hi = x[nignore - 1], x[-nignore]
            if hi - lo >= 25:
                lo, hi = np.round([lo, hi])
        else:
            lo, hi = xlim
        if hi <= lo:
            raise ValueError("insufficient distinct window centers")
        step = (hi - lo) / 100 if xinc is None else xinc
        centers = lo + step * np.arange(int(np.floor((hi - lo) / step + 1e-10)) + 1)
        centers = np.minimum(centers, hi)
        left = np.searchsorted(x, centers - radius, side="left")
        right = np.searchsorted(x, centers + radius, side="right")
        keep = left < right
        means = centers[keep]
        windows = [slice(a, b) for a, b in zip(left[keep], right[keep], strict=True)]
    if len(means) < 2:
        raise ValueError("insufficient nonempty calibration windows")
    survival = np.array([_km(t[w], e[w], horizon) for w in windows])
    if smoother == "supsmu":
        survival = _supsmu(means, survival, bass=bass)
    elif smoother == "lowess":
        means, survival = _lowess(means, survival, span, 3, None)
    unique, inverse, counts = np.unique(means, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        raise ValueError("insufficient distinct window means")
    averaged = np.bincount(inverse.reshape(-1), weights=survival) / counts
    return np.interp(target, unique, averaged, left=np.nan, right=np.nan)


def calibrate_ordinal(x, time, horizon, grid=None, *, event=None, family="logistic", radius=30,
                      space="n", nignore=10, xinc=None, xlim=None, varyeps=False, bass=8, span=.25,
                      smoother="supsmu", maxdim=5, penalty=None, what="observed-predicted", method="boot", cluster=None,
                      terms=None, rule="aic", type="residual", sls=.05, aics=0., force=(),
                      group=None, bootstrap_indices=None, fold_order=None, permutation_indices=None,
                      n_resamples=None, seed=None, confidence=.95):
    """Estimate P(T > horizon) and its optimism-corrected calibration curve.

    Supply numeric times, optionally with event=0 for right censoring.
    With space="n", radius and xinc are rank counts and varyeps can
    shrink the radius on small resamples. With space="x", radius, xinc
    and xlim are on the model link scale.
    The grid contains survival probabilities. Intervals refer to the selected
    statistic, which by default is the observed minus predicted probability.
    """
    x, time = _finite_array(x, "x"), _finite_array(time, "time")
    n = len(time) if time.ndim == 1 else 0
    if x.ndim != 2 or len(x) != n or not x.shape[1] or n < 23 or np.any(time <= 0):
        raise ValueError("require a slope matrix and at least 23 aligned positive times")
    event = np.ones(n, dtype=bool) if event is None else np.asarray(event)
    if event.shape != (n,) or not np.isin(event, [0, 1]).all() or event.sum() < 5:
        raise ValueError("event must indicate at least five observed events")
    event = event.astype(bool)
    if not np.isscalar(horizon) or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be positive and finite")
    def positive(value, integer=False):
        return (isinstance(value, Integral if integer else Real) and not isinstance(value, bool)
                and np.isfinite(value) and value > 0)

    if space not in ("n", "x") or not positive(nignore, True) or not isinstance(varyeps, (bool, np.bool_)):
        raise ValueError("require space='n' or 'x', positive integer nignore and boolean varyeps")
    if not positive(radius, space == "n") or (xinc is not None and not positive(xinc, space == "n")):
        raise ValueError("radius and xinc must be positive, and integral for rank windows")
    if xlim is not None:
        xlim = _finite_array(xlim, "xlim")
        if space != "x" or xlim.shape != (2,) or xlim[0] >= xlim[1]:
            raise ValueError("xlim must be an increasing pair for score windows")
    if space == "x" and varyeps:
        raise ValueError("varyeps requires rank windows")
    if (smoother not in ("supsmu", "lowess", "raw", "hare") or not positive(span) or span > 1
            or not isinstance(bass, Real) or isinstance(bass, bool) or not 0 <= bass <= 10):
        raise ValueError("check smoother, bass in [0,10] and span in (0,1]")
    if what not in ("observed-predicted", "observed"):
        raise ValueError("unknown calibration statistic")
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("invalid confidence")
    plan = _validation_plan(n, cluster, bootstrap_indices, n_resamples, seed, method, fold_order,
                            permutation_indices, group)
    groups = {} if terms is None else _term_indices(terms, x.shape[1])

    def fit(rows, outcomes, *, select=True):
        t, e = time[outcomes], event[outcomes]
        outcome = t if e.all() else encode_censored_ordinal(t, np.where(e, t, np.inf))
        model = fit_ordinal(x[rows], outcome, family=family, full_covariance=False)
        selection, design = None, x
        if groups and select:
            selection = fast_backward(model.coefficients, model.slope_covariance, groups, rule=rule,
                                      type=type, sls=sls, aics=aics, force=force)
            if not len(selection.kept_indices):
                raise ValueError("calibration requires at least one retained slope")
            design = x[:, selection.kept_indices]
            model = fit_ordinal(design[rows], outcome, family=family, full_covariance=False)
        cut = np.searchsorted(model.levels, round(horizon, 7), side="right") - 1
        if cut < 0 or cut >= len(model.intercepts):
            raise ValueError("horizon outside fitted response support")
        eta = model.intercepts[cut] + np.einsum("ni,i->n", design, model.coefficients)
        return np.exp(_link(eta, family)[0]), selection

    all_rows = slice(None)
    predicted, _ = fit(all_rows, all_rows, select=False)
    if grid is None:
        tail = 10 / max(n, 200)
        lo, hi = np.quantile(predicted, [tail, 1 - tail])
        if np.unique(predicted).size < 4 or lo == hi:
            lo, hi = predicted.min(), predicted.max()
        grid = np.linspace(lo, hi, 100)
    else:
        grid = _finite_array(grid, "grid")
    if grid.ndim != 1 or not len(grid) or np.any((grid <= 0) | (grid >= 1)):
        raise ValueError("grid must contain probabilities strictly between 0 and 1")
    shift = grid if what == "observed-predicted" else 0.
    apparent, original_selection = fit(all_rows, all_rows) if groups else (predicted, None)
    target = _inverse_link(np.clip(grid, .0001, .9999), family)

    def evaluate(prob, rows, outcomes):
        score = _inverse_link(np.clip(prob[rows], .0001, .9999), family)
        if smoother == "hare":
            model = fit_hare(time[outcomes], event[outcomes], score, maxdim=maxdim, penalty=penalty)
            return model.survival(horizon, target)[:, 0] - shift
        return _moving_curve(score, time[outcomes], event[outcomes], horizon, target, radius, smoother,
                             space=space, nignore=nignore, xinc=xinc, xlim=xlim, varyeps=varyeps,
                             bass=bass, span=span) - shift

    original = evaluate(apparent, all_rows, all_rows)
    training, test, failures, weights, kept = [], [], [], [], []
    for i, (rows, outcomes, held, weight) in enumerate(plan):
        try:
            probability, selected = fit(rows, outcomes)
            train = evaluate(probability, rows, outcomes)
            checked = evaluate(probability, held, held)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            failures.append(i)
            continue
        training.append(train)
        test.append(checked)
        weights.append(weight)
        if groups:
            kept.append([term in selected.kept_terms for term in groups])
    scores = _validation_summary(original, training, test, confidence, failures,
                                 weights if method == ".632" else None)
    return OrdinalCalibration(predicted, grid, original, scores.training, scores.test, scores.lower,
                              scores.upper, scores.optimism, scores.corrected, scores.counts,
                              original + shift, scores.corrected + shift, tuple(failures),
                              tuple(groups), original_selection, np.asarray(kept) if groups else None)
