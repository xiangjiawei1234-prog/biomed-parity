"""Bootstrap validation of grouped backward logistic model selection."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import (
    LogisticValidationResult,
    _frequency_mode,
    _validation_offset,
    _validation_predictor,
    _performance,
    _validation_plan,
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
    weights: ArrayLike | None = None,
    cluster: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    weight_type: str = "case",
    rule: str = "aic",
    type: str = "residual",
    sls: float = 0.05,
    aics: float = 0.0,
    force: Sequence[str] = (),
    group: ArrayLike | None = None,
    method: str = "boot",
    fold_order: ArrayLike | None = None,
    permutation_indices: ArrayLike | None = None,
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
    Case weights follow rows through selection, refitting, and scoring.
    Integer frequency weights count same-row copies in Gini denominators.
    Offsets stay in every refit, including after removal of all slopes.
    With cluster, bootstrap_indices addresses sorted cluster labels.
    ``bootstrap_kept`` follows the order of the successful resamples.
    """
    x, y, weights, grid = _validation_inputs(x, y, weights, emax_limits, confidence)
    if not isinstance(terms, Mapping) or not terms:
        raise ValueError("terms must provide at least one named group of slope columns")
    groups = {name: columns + 1 for name, columns in _term_indices(terms, x.shape[1]).items()}
    offset = _validation_offset(offset, y)
    frequency = _frequency_mode(weight_type, weights)
    indices = _validation_plan(
        len(y), cluster, bootstrap_indices, n_resamples, seed, method, fold_order, permutation_indices, group,
    )
    selection_options = dict(rule=rule, type=type, sls=sls, aics=aics, force=force)

    def select_and_refit(rows, outcomes):
        outcome = y[outcomes]
        if outcome.min() == outcome.max():
            raise np.linalg.LinAlgError("the sample must contain both response classes")
        sampled = None if weights is None else weights[rows]
        full = fit_penalized_logistic(x[rows], outcome, weights=sampled, offset=0 if offset is None else offset[rows])
        selection = fast_backward(full.coefficients, full.covariance, groups, **selection_options)
        columns = selection.kept_indices[selection.kept_indices > 0] - 1
        design = x[:, columns]
        lp = _validation_predictor(design, outcome, rows, sampled, offset)
        return selection, lp, not len(columns) and offset is None

    original_selection, original_lp, null_model = select_and_refit(slice(None), slice(None))
    original = _performance(y, original_lp, grid, apparent=offset is None, null_model=null_model, weights=weights,
                            frequency=frequency)
    training, test, kept, failures = [], [], [], []
    test_weights = [] if method == ".632" else None
    for i, (rows, outcomes, held, weight) in enumerate(indices):
        try:
            selection, lp, null_model = select_and_refit(rows, outcomes)
            train = _performance(y[outcomes], lp[rows], grid, apparent=offset is None, null_model=null_model,
                                 weights=None if weights is None else weights[rows], frequency=frequency)
            held_out = _performance(y[held], lp[held], grid, apparent=False, null_model=null_model,
                                    weights=None if weights is None else weights[held],
                                    frequency=frequency)
        except (ValueError, np.linalg.LinAlgError):
            failures.append(i)
            continue
        if test_weights is not None:
            test_weights.append(weight)
        training.append(train)
        test.append(held_out)
        kept.append([name in selection.kept_terms for name in groups])
    scores = _validation_summary(original, training, test, confidence, failures, test_weights)
    return LogisticBackwardValidation(scores, tuple(groups), original_selection, np.asarray(kept, dtype=bool))
