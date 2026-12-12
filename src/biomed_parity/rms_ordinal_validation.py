"""Bootstrap validation of cumulative probability models on exact or censored outcomes."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import kendalltau, rankdata

from .ordinal_censoring import encode_censored_ordinal
from .calibration import LogisticValidationResult, _gini_difference, _validation_plan, _validation_summary
from .rms_fastbw import BackwardElimination, _term_indices, fast_backward
from .rms_ordinal import _finite_array, _link, fit_ordinal
from ._survival_inputs import _encode_labels


@dataclass(frozen=True)
class OrdinalValidation:
    validation: LogisticValidationResult
    term_names: tuple[str, ...]
    original_selection: BackwardElimination | None
    bootstrap_kept: np.ndarray | None


def _ordinal_metrics(y, lp, fit, slope):
    levels, counts = np.unique(y, return_counts=True)
    n = len(y)
    null = np.dot(counts, np.log(counts / n))
    r2 = np.expm1(2 * (null - fit.log_likelihood) / n) / np.expm1(2 * null / n)
    middle = max(0, np.argmin(np.abs(levels - np.median(y))) - 1)
    probability = np.exp(_link(lp + fit.intercepts[middle], fit.family)[0])
    rho = dxy = 0.
    if np.ptp(lp):
        rho = np.corrcoef(rankdata(lp), rankdata(y))[0, 1]
        # Normalize the signed pair count by pairs with unequal outcomes.
        _, tied = np.unique(lp, return_counts=True)
        pairs_x = n**2 - np.dot(tied, tied)
        pairs_y = n**2 - np.dot(counts, counts)
        dxy = kendalltau(lp, y).statistic * np.sqrt(pairs_x / pairs_y)
    return np.array([rho, dxy, r2, slope, _gini_difference(lp), np.mean(np.abs(probability - .5))])


def _right_dxy(lower, upper, lp):
    exact = lower == upper
    if not np.all(exact | np.isposinf(upper)):
        return np.nan
    # Sweep backwards, inserting censored records before deaths at equal
    # times. A Fenwick tree counts predictions below each observed score.
    _, codes = np.unique(lp, return_inverse=True)
    tree = [0] * (int(codes.max()) + 2)

    def prefix(i):
        total = 0
        while i:
            total += tree[i]
            i -= i & -i
        return total

    order = np.lexsort((exact, -lower))
    edges = np.r_[0, np.flatnonzero(np.diff(lower[order]) != 0) + 1, len(order)]
    pairs = signed = 0
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        group = order[start:end]
        first = np.searchsorted(exact[group], True)
        for block, events in ((group[:first], False), (group[first:], True)):
            if events:
                later = int(start + first)
                pairs += len(block) * later
                for code in codes[block]:
                    rank = int(code)
                    signed += later - prefix(rank + 1) - prefix(rank)
            for code in codes[block]:
                rank = int(code) + 1
                while rank < len(tree):
                    tree[rank] += 1
                    rank += rank & -rank
    return signed / pairs if pairs else np.nan


def _censored_metrics(bounds, lp, fit, slope, null):
    lower, upper = bounds
    exact = lower == upper
    median = np.median(lower[exact]) if exact.any() else np.median(fit.levels)
    middle = np.argmin(np.abs(np.asarray(fit.levels[1:]) - median))
    probability = np.exp(_link(lp + fit.intercepts[middle], fit.family)[0])
    n = len(lp)
    r2 = np.expm1(2 * (null - fit.log_likelihood) / n) / np.expm1(2 * null / n)
    return np.array([_right_dxy(lower, upper, lp), r2, slope, _gini_difference(lp),
                     np.mean(np.abs(probability - .5))])


def validate_ordinal(x, y, *, upper=None, family="logistic", levels=None, terms=None,
                     censoring_convention="rms_8.2-1", rule="aic", type="residual",
                     sls=.05, aics=0., force=(), cluster=None, bootstrap_indices=None,
                     group=None, method="boot", fold_order=None, permutation_indices=None,
                     n_resamples=None, seed=None, confidence=.95):
    """Validate an ordinal response, optionally repeating grouped backward selection.

    With upper supplied, y and upper give the observation bounds. Use
    censoring_convention="open" for strict one-sided endpoints instead of
    the mixed-censoring coding in rms 8.2-1.
    Predictor columns omit the intercept. Terms reference zero-based slope
    columns. When cluster is supplied, draws index its sorted unique labels.
    """
    x = _finite_array(x, "x")
    if x.ndim != 2 or not x.shape[1] or len(x) < 2:
        raise ValueError("x must be a nonempty slope matrix with at least two rows")
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if censoring_convention not in ("rms_8.2-1", "open"):
        raise ValueError("unknown censoring_convention")
    if upper is None:
        _, y = _encode_labels(y, levels, len(x), "y")
    else:
        y, upper = np.asarray(y, dtype=float), np.asarray(upper, dtype=float)
        if y.shape != (len(x),) or upper.shape != y.shape or levels is not None:
            raise ValueError("censored outcomes need two aligned vectors and automatic levels")
    groups = {} if terms is None else _term_indices(terms, x.shape[1])
    draws = _validation_plan(
        len(y), cluster, bootstrap_indices, n_resamples, seed, method, fold_order, permutation_indices, group,
    )

    def response(rows):
        if upper is None:
            return y[rows], {}, None
        bounds = y[rows], upper[rows]
        encoded = encode_censored_ordinal(*bounds)
        mixed = np.any(~((bounds[0] == bounds[1]) | np.isposinf(bounds[1])))
        options = {"censoring_convention": censoring_convention if mixed else "open"}
        null = fit_ordinal(None, encoded, family=family, full_covariance=False, **options).log_likelihood
        return encoded, options, null

    def metrics(rows, lp, model, slope, null):
        if upper is None:
            return _ordinal_metrics(y[rows], lp, model, slope)
        return _censored_metrics((y[rows], upper[rows]), lp, model, slope, null)

    all_rows = slice(None)
    full_response = response(all_rows)

    def train(rows, outcomes):
        outcome, options, null = full_response if outcomes is all_rows else response(outcomes)
        model = fit_ordinal(x[rows], outcome, family=family, full_covariance=False, **options)
        selection = None
        design = x
        if groups:
            selection = fast_backward(model.coefficients, model.slope_covariance, groups, rule=rule,
                                      type=type, sls=sls, aics=aics, force=force)
            design = x[:, selection.kept_indices]
            model = fit_ordinal(design[rows], outcome, family=family, full_covariance=False, **options)
        lp = np.einsum("ni,i->n", design, model.coefficients)
        return selection, lp, metrics(outcomes, lp[rows], model, 1., null)

    original_selection, _, original = train(all_rows, all_rows)
    training, test, kept, failures = [], [], [], []
    test_weights = [] if method == ".632" else None
    for i, (sample, outcomes, held, weight) in enumerate(draws):
        try:
            selected, lp, apparent = train(sample, outcomes)
            outcome, options, null = full_response if isinstance(held, slice) else response(held)
            lp = lp[held]
            if np.ptp(lp):
                refit = fit_ordinal(lp[:, None], outcome, family=family, full_covariance=False, **options)
                slope = refit.coefficients[0]
                evaluated = metrics(held, slope * lp, refit, slope, null)
            else:
                refit = fit_ordinal(None, outcome, family=family, full_covariance=False, **options)
                evaluated = metrics(held, lp, refit, np.nan, null)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            failures.append(i)
            continue
        if test_weights is not None:
            test_weights.append(weight)
        training.append(apparent)
        test.append(evaluated)
        if groups:
            kept.append([term in selected.kept_terms for term in groups])
    scores = _validation_summary(original, training, test, confidence, failures, test_weights)
    names = ("rho", "Dxy", "R2", "Slope", "g", "pdm")
    scores = replace(scores, metric_names=names if upper is None else names[1:])
    return OrdinalValidation(scores, tuple(groups), original_selection, np.asarray(kept) if groups else None)
