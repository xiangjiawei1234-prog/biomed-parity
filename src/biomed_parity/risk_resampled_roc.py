"""Horizontal and vertical averaging of held-out competing-risk ROC curves."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _numeric_vector
from .risk_roc import _curve, _threshold_values
from .risk_scores import _fit_censoring


ROCMethod = Literal["vertical", "horizontal"]
_DEFAULT_BREAKS = tuple(i * .01 for i in range(101))


@dataclass(frozen=True)
class ResampledRiskROC:
    """Mean and per-split ROC coordinates on a fixed sensitivity or FPR grid."""

    horizons: NDArray[np.float64]
    roc_grid: NDArray[np.float64]
    breaks: NDArray[np.float64] | None
    roc_method: ROCMethod
    true_positive_rate: NDArray[np.float64]
    false_positive_rate: NDArray[np.float64]
    resampled_rate: NDArray[np.float64]
    valid_resamples: NDArray[np.intp]


def _validation_draws(risks, validation_indices, n, n_horizons):
    """Return compact (model, validation row, horizon) draws."""
    if validation_indices is None:
        risks = np.asarray(risks)
        if risks.ndim == 3:
            risks = risks[:, None, :, :]
        if (risks.ndim != 4 or not all(risks.shape[:2]) or risks.shape[2:] != (n, n_horizons)
                or risks.dtype.kind not in "buif" or np.any((risks < 0) | (risks > 1))):
            raise ValueError("risks must contain probabilities or NaN by resample, model, subject and horizon")
        present = np.isfinite(risks).all(axis=(1, 3))
        if not np.all(present | np.isnan(risks).all(axis=(1, 3))):
            raise ValueError("risks must use shared validation rows for all models and horizons")
        draws = [(np.flatnonzero(mask), block[:, mask, :]) for mask, block in zip(present, risks, strict=True)]
        n_models = risks.shape[1]
    else:
        try:
            supplied = tuple(risks)
            validation_indices = tuple(validation_indices)
        except TypeError as error:
            raise ValueError("supply one risk matrix and one index vector per resample") from error
        if not supplied or len(supplied) != len(validation_indices):
            raise ValueError("supply one risk matrix and one index vector per resample")
        draws = []
        n_models = None
        for indices, block in zip(validation_indices, supplied, strict=True):
            rows = np.asarray(indices)
            if rows.ndim != 1 or (len(rows) and (
                rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= n))
                or len(np.unique(rows)) != len(rows)
            )):
                raise ValueError("validation_indices must contain distinct zero-based indices in each resample")
            rows = rows.astype(np.intp, copy=False)
            risks = np.asarray(block)
            if risks.ndim == 2:
                risks = risks[None, :, :]
            if (risks.ndim != 3 or not len(risks) or risks.shape[1:] != (len(rows), n_horizons)
                    or risks.dtype.kind not in "buif" or not np.all((risks >= 0) & (risks <= 1))):
                raise ValueError("each risk matrix must contain probabilities aligned to its validation indices and horizons")
            if n_models is None:
                n_models = len(risks)
            if n_models != len(risks):
                raise ValueError("all resamples must have the same number of model matrices")
            draws.append((rows, risks))
    if not any(len(rows) for rows, _ in draws):
        raise ValueError("at least one validation observation is required")
    return draws, n_models


def _interpolate(x, y, grid):
    present = np.isfinite(x) & np.isfinite(y)
    x, y = x[present], y[present]
    if len(x) < 2 or x[0] == x[-1]:
        return None
    # Both rates increase with decreasing thresholds, so tied ordinates
    # already occur in sorted order within each consecutive group.
    starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    stops = np.r_[starts[1:], len(x)]
    middle_left = (starts + stops - 1) // 2
    middle_right = (starts + stops) // 2
    ordinates = (y[middle_left] + y[middle_right]) * 0.5
    return np.interp(grid, x[starts], ordinates, left=0., right=1.)


def roc_resampled_competing_risks(
    time: ArrayLike,
    status: ArrayLike,
    horizons: ArrayLike,
    risks: ArrayLike | Sequence[ArrayLike],
    *,
    validation_indices: Sequence[ArrayLike] | None = None,
    cause: int = 1,
    breaks: ArrayLike | None = _DEFAULT_BREAKS,
    roc_method: ROCMethod = "vertical",
    roc_grid: ArrayLike | None = None,
    censoring_covariates: ArrayLike | None = None,
    censoring_strata: ArrayLike | None = None,
    skip_undefined: bool = True,
) -> ResampledRiskROC:
    """Average equal-weight ROC curves across held-out probability matrices.

    With dense input, risks has axes resample, model, subject and horizon
    (or no model axis for one model). Give NaN for every prediction of
    a subject outside a given resample. With validation_indices, supply
    compact matrices aligned to each corresponding index vector. One
    resample may be the complete set of out-of-fold rows from one repeat.

    Fit censoring on the original sample and reuse the same IPCW within
    each resample. Vertical interpolation fixes FPR and averages TPR,
    while horizontal interpolation fixes TPR and averages FPR. Duplicate
    coordinates along the interpolation axis use the median of the other
    coordinate. Outside a curve's observed range the interpolant is 0
    below and 1 above. Undefined split curves are skipped by default.
    """
    times = _numeric_vector(time, "time")
    events = _numeric_vector(status, "status")
    evaluation = _numeric_vector(horizons, "horizons")
    if times.shape != events.shape or np.any(times < 0):
        raise ValueError("time and status must be aligned with nonnegative follow-up")
    if np.any((events < 0) | (events != np.floor(events))):
        raise ValueError("status must contain nonnegative integer codes")
    if evaluation[0] < 0 or evaluation[-1] > times.max() or np.any(np.diff(evaluation) <= 0):
        raise ValueError("horizons must increase strictly within [0, maximum follow-up]")
    if not isinstance(cause, (int, np.integer)) or isinstance(cause, bool) or cause < 1:
        raise ValueError("cause must be a positive integer")
    if not isinstance(roc_method, str) or roc_method not in ("vertical", "horizontal"):
        raise ValueError("roc_method must be 'vertical' or 'horizontal'")
    if not isinstance(skip_undefined, (bool, np.bool_)):
        raise ValueError("skip_undefined must be Boolean")
    vertical = roc_method == "vertical"
    if roc_grid is None:
        grid = np.array(_DEFAULT_BREAKS)
        if not vertical:
            grid = 1 - grid
    else:
        grid = _numeric_vector(roc_grid, "roc_grid")
        if np.any((grid < 0) | (grid > 1)):
            raise ValueError("roc_grid values must be in [0, 1]")
    thresholds = _threshold_values(breaks, "breaks")
    if thresholds is not None:
        thresholds = np.sort(thresholds)[::-1]
    draws, n_models = _validation_draws(risks, validation_indices, len(times), len(evaluation))
    censoring = _fit_censoring(times, events, censoring_covariates, censoring_strata)
    coordinate = np.full((len(draws), n_models, len(evaluation), len(grid)), np.nan)
    for j, horizon in enumerate(evaluation):
        before = times <= horizon
        weights, _ = censoring.weights_at(before & (events > 0), ~before, horizon)
        case = before & (events == cause)
        cases, controls = weights * case, weights * ~case
        for b, (rows, risk) in enumerate(draws):
            left, right = cases[rows], controls[rows]
            estimable = len(rows) and np.any(left > 0) and np.any(right > 0)
            for model, prediction in enumerate(risk[:, :, j]):
                values = None
                if estimable:
                    curve, _, _, _ = _curve(prediction.astype(float, copy=False), left, right, thresholds)
                    fpr, tpr = curve.false_positive_rate, curve.true_positive_rate
                    values = _interpolate(fpr, tpr, grid) if vertical else _interpolate(tpr, fpr, grid)
                if values is not None:
                    coordinate[b, model, j] = values
                elif not skip_undefined:
                    raise ValueError(f"undefined ROC interpolation for resample {b}, model {model}, horizon {horizon:g}")

    valid = np.count_nonzero(np.isfinite(coordinate[..., 0]), axis=0)
    averaged = np.divide(
        np.nansum(coordinate, axis=0), valid[..., None],
        where=valid[..., None] > 0, out=np.full(coordinate.shape[1:], np.nan),
    )
    fixed = np.broadcast_to(grid, averaged.shape)
    true_rate, false_rate = (averaged, fixed) if vertical else (fixed, averaged)
    return ResampledRiskROC(evaluation, grid, thresholds, roc_method, true_rate, false_rate, coordinate, valid)
