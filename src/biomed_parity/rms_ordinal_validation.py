"""Bootstrap validation of cumulative probability models on exact outcomes."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import kendalltau, rankdata

from .calibration import LogisticValidationResult, _gini_difference, _validation_resamples, _validation_summary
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


def validate_ordinal(x, y, *, family="logistic", levels=None, terms=None, rule="aic", type="residual",
                     sls=.05, aics=0., force=(), cluster=None, bootstrap_indices=None,
                     n_resamples=None, seed=None, confidence=.95):
    """Validate an exact ordinal response, optionally repeating grouped backward selection.

    Predictor columns omit the intercept. Terms reference zero-based slope
    columns. When cluster is supplied, draws index its sorted unique labels.
    """
    x = _finite_array(x, "x")
    if x.ndim != 2 or not x.shape[1] or len(x) < 2:
        raise ValueError("x must be a nonempty slope matrix with at least two rows")
    if confidence is not None and not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    _, y = _encode_labels(y, levels, len(x), "y")
    groups = {} if terms is None else _term_indices(terms, x.shape[1])
    draws = _validation_resamples(len(y), cluster, bootstrap_indices, n_resamples, seed)

    def train(rows):
        outcome = y[rows]
        model = fit_ordinal(x[rows], outcome, family=family, full_covariance=False)
        selection = None
        design = x
        if groups:
            selection = fast_backward(model.coefficients, model.slope_covariance, groups, rule=rule,
                                      type=type, sls=sls, aics=aics, force=force)
            design = x[:, selection.kept_indices]
            model = fit_ordinal(design[rows], outcome, family=family, full_covariance=False)
        lp = np.einsum("ni,i->n", design, model.coefficients)
        return selection, lp, _ordinal_metrics(outcome, lp[rows], model, 1.)

    original_selection, _, original = train(slice(None))
    training, test, kept, failures = [], [], [], []
    for i, sample in enumerate(draws):
        try:
            selected, lp, apparent = train(sample)
            if np.ptp(lp):
                refit = fit_ordinal(lp[:, None], y, family=family, full_covariance=False)
                slope = refit.coefficients[0]
                evaluated = _ordinal_metrics(y, slope * lp, refit, slope)
            else:
                refit = fit_ordinal(None, y, family=family, full_covariance=False)
                evaluated = _ordinal_metrics(y, lp, refit, np.nan)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            failures.append(i)
            continue
        training.append(apparent)
        test.append(evaluated)
        if groups:
            kept.append([term in selected.kept_terms for term in groups])
    scores = _validation_summary(original, training, test, confidence, failures)
    scores = replace(scores, metric_names=("rho", "Dxy", "R2", "Slope", "g", "pdm"))
    return OrdinalValidation(scores, tuple(groups), original_selection, np.asarray(kept) if groups else None)
