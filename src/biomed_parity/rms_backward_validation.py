"""Bootstrap validation of grouped backward logistic model selection."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import (
    LogisticValidationResult,
    _logistic_fit,
    _performance,
    _resamples,
    _validation_inputs,
    _validation_summary,
)
from .rms_fastbw import BackwardElimination, _term_indices, fast_backward
from .rms_logistic import fit_penalized_logistic


@dataclass(frozen=True)
class LogisticBackwardValidation:
    """Validation scores and selected predictor groups from successful fits."""

    validation: LogisticValidationResult
    term_names: tuple[str, ...]
    original_selection: BackwardElimination
    bootstrap_kept: NDArray[np.bool_]


def validate_logistic_backward(
    x: ArrayLike,
    y: ArrayLike,
    terms: Mapping[str, Sequence[int]],
    *,
    rule: str = "aic",
    type: str = "residual",
    sls: float = 0.05,
    aics: float = 0.0,
    force: Sequence[str] = (),
    bootstrap_indices: ArrayLike | None = None,
    n_resamples: int | None = None,
    seed: int | np.random.Generator | None = None,
    emax_limits: tuple[float, float] = (0, 1),
    confidence: float | None = 0.95,
) -> LogisticBackwardValidation:
    """Select terms on each training sample and refit before evaluating it.

    ``terms`` maps names to zero-based slope columns in ``x``. The design
    excludes the intercept, and unassigned columns stay in every model.
    The apparent fit and every bootstrap fit perform selection separately.
    ``bootstrap_kept`` follows the order of the successful resamples.
    """
    x, y, _, grid = _validation_inputs(x, y, None, emax_limits, confidence)
    if not isinstance(terms, Mapping) or not terms:
        raise ValueError("terms must provide at least one named group of slope columns")
    groups = {name: columns + 1 for name, columns in _term_indices(terms, x.shape[1]).items()}
    indices = _resamples(len(y), bootstrap_indices, n_resamples, seed)
    selection_options = dict(rule=rule, type=type, sls=sls, aics=aics, force=force)

    def select_and_refit(rows):
        outcome = y[rows]
        if outcome.min() == outcome.max():
            raise np.linalg.LinAlgError("the sample must contain both response classes")
        full = fit_penalized_logistic(x[rows], outcome)
        selection = fast_backward(full.coefficients, full.covariance, groups, **selection_options)
        columns = selection.kept_indices[selection.kept_indices > 0] - 1
        design = x[:, columns]
        coefficients = _logistic_fit(design[rows], outcome)
        lp = coefficients[0] + np.einsum("ij,j->i", design, coefficients[1:])
        return selection, lp, not len(columns)

    original_selection, original_lp, null_model = select_and_refit(slice(None))
    original = _performance(y, original_lp, grid, apparent=True, null_model=null_model)
    training, test, kept, failures = [], [], [], []
    for i, rows in enumerate(indices):
        try:
            selection, lp, null_model = select_and_refit(rows)
            train = _performance(y[rows], lp[rows], grid, apparent=True, null_model=null_model)
            held_out = _performance(y, lp, grid, apparent=False, null_model=null_model)
        except ValueError:
            failures.append(i)
            continue
        training.append(train)
        test.append(held_out)
        kept.append([name in selection.kept_terms for name in groups])
    scores = _validation_summary(original, training, test, confidence, failures)
    return LogisticBackwardValidation(scores, tuple(groups), original_selection, np.asarray(kept, dtype=bool))
