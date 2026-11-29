"""Bootstrap comparison of two ROC curves at a fixed operating rate."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .roc import Alternative, _binary_inputs, _p_value, _validate_alternative
from .roc_bootstrap import Focus, RocDirection, _paired_auc_statistic, roc_auc
from .roc_parametric import ParametricDistribution
from .roc_smooth_bootstrap import BootstrapSmoothingMethod, _comparison_draws, _fitter, _refit_draws
from .roc_smoothing import DensityEstimator, DensityKernel
from .roc_thresholds import _axis_interpolation, _empirical_points


@dataclass(frozen=True)
class ROCPointSmoothing:
    """Optional per-curve settings for smoothing each bootstrap sample."""

    method: BootstrapSmoothingMethod = "binormal"
    n: int = 512
    bw: str | float = "nrd0"
    kernel: DensityKernel = "gaussian"
    adjust: float = 1.0
    cut: float = 3.0
    control_distribution: ParametricDistribution = "normal"
    case_distribution: ParametricDistribution = "normal"
    density_controls: DensityEstimator | None = None
    density_cases: DensityEstimator | None = None
    old_coordinates: bool = False

    def _refitter(self, percent):
        fitter = _fitter(
            self.method, self.bw, self.kernel, self.adjust, self.cut,
            self.control_distribution, self.case_distribution,
            self.density_controls, self.density_cases,
            old_coordinates=self.old_coordinates,
        )

        def fit(labels, scores, direction):
            return fitter(labels, scores, direction=direction, n=self.n, percent=percent)

        return fit


@dataclass(frozen=True)
class BootstrapROCPointResult:
    """Observed rates at a fixed coordinate and their bootstrap comparison."""

    fixed_rate: Focus
    value: float
    estimate_1: float
    estimate_2: float
    difference: float
    standard_error: float
    statistic: float
    p_value: float
    auc_1: float
    auc_2: float
    n_resamples: int
    omitted_resamples: int


def _fixed_coordinate(sensitivity, specificity, percent):
    if (sensitivity is None) == (specificity is None):
        raise ValueError("give exactly one of sensitivity or specificity")
    name, value = ("sensitivity", sensitivity) if specificity is None else ("specificity", specificity)
    scale = 100 if percent else 1
    if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= value <= scale:
        raise ValueError(f"{name} must be a number in [0, {scale}]")
    return name, float(value)


def _counterpart(curve, fixed, target):
    if fixed == "specificity":
        axis, rates = curve.specificity, curve.sensitivity
    else:
        axis, rates = curve.sensitivity[::-1], curve.specificity[::-1]
    if np.all(axis[1:] >= axis[:-1]):
        low, high, fraction, _ = _axis_interpolation(axis, np.array([target]), fixed)
        return float((rates[low] + fraction * (rates[high] - rates[low]))[0])

    # A fitted binormal curve may be nonmonotone. pROC chooses the first
    # crossing in the original curve order and handles exact values separately.
    exact = np.flatnonzero(axis == target)
    if len(exact):
        return float(rates[exact[0]])
    if fixed == "specificity":
        left = np.flatnonzero(axis > target)[0] - 1
    else:
        left = np.flatnonzero(axis < target)[-1]
    fraction = (target - axis[left]) / (axis[left + 1] - axis[left])
    return float(rates[left] + fraction * (rates[left + 1] - rates[left]))


def _curve_fitter(smoothing, percent):
    if smoothing is not None:
        if not isinstance(smoothing, ROCPointSmoothing):
            raise ValueError("smoothing settings must be a ROCPointSmoothing")
        return smoothing._refitter(percent)

    def fit(labels, scores, direction):
        return _empirical_points(labels, scores, direction, percent)

    return fit


def bootstrap_roc_point_test(
    labels: ArrayLike,
    scores_1: ArrayLike,
    scores_2: ArrayLike,
    *,
    specificity: float | None = None,
    sensitivity: float | None = None,
    labels_2: ArrayLike | None = None,
    paired: bool | None = None,
    direction_1: RocDirection = "<",
    direction_2: RocDirection = "<",
    smoothing_1: ROCPointSmoothing | None = None,
    smoothing_2: ROCPointSmoothing | None = None,
    percent: bool = False,
    alternative: Alternative = "two.sided",
    stratified: bool = True,
    n_resamples: int = 2000,
    random_state: int | np.random.Generator | None = None,
    bootstrap_indices_1: ArrayLike | None = None,
    bootstrap_indices_2: ArrayLike | None = None,
) -> BootstrapROCPointResult:
    """Compare sensitivity at fixed specificity or specificity at fixed sensitivity.

    With one label array the curves are paired by default. Supply labels_2
    for an independent second sample, or set paired explicitly. Paired
    draws share bootstrap_indices_1. Each original curve determines its
    direction, which stays fixed for all of its refits.
    """
    _validate_alternative(alternative)
    fixed, target = _fixed_coordinate(sensitivity, specificity, percent)
    paired = labels_2 is None if paired is None else paired
    if not isinstance(paired, (bool, np.bool_)):
        raise ValueError("paired must be boolean")
    labels_1, scores_1 = _binary_inputs(labels, scores_1)
    labels_2, scores_2 = _binary_inputs(labels_1 if labels_2 is None else labels_2, scores_2)
    if paired and not np.array_equal(labels_1, labels_2):
        raise ValueError("paired curves must have identical labels in subject order")
    if paired and bootstrap_indices_2 is not None:
        raise ValueError("paired curves share bootstrap_indices_1")

    fit_1, fit_2 = _curve_fitter(smoothing_1, percent), _curve_fitter(smoothing_2, percent)
    curve_1, curve_2 = fit_1(labels_1, scores_1, direction_1), fit_2(labels_2, scores_2, direction_2)
    estimate_1, estimate_2 = _counterpart(curve_1, fixed, target), _counterpart(curve_2, fixed, target)
    auc_1 = (curve_1.auc if smoothing_1 is not None else
        roc_auc(labels_1, scores_1, direction=curve_1.direction, percent=percent))
    auc_2 = (curve_2.auc if smoothing_2 is not None else
        roc_auc(labels_2, scores_2, direction=curve_2.direction, percent=percent))

    def refit(selection):
        rows_1, rows_2 = selection
        first = fit_1(labels_1[rows_1], scores_1[rows_1], curve_1.direction)
        second = fit_2(labels_2[rows_2], scores_2[rows_2], curve_2.direction)
        return _counterpart(first, fixed, target) - _counterpart(second, fixed, target)

    draws, count = _comparison_draws(
        labels_1 == 1, labels_2 == 1, stratified, n_resamples, random_state,
        bootstrap_indices_1, bootstrap_indices_2, paired=paired,
    )
    values, count, omitted = _refit_draws(draws, count, refit, estimate_name="ROC coordinates")
    difference = estimate_1 - estimate_2
    standard_error, statistic = _paired_auc_statistic(difference, np.asarray(values))
    if standard_error == 0 and statistic == 0 and auc_1 != auc_2:
        statistic = np.nan
    return BootstrapROCPointResult(
        fixed, target, estimate_1, estimate_2, difference, standard_error, statistic,
        _p_value(statistic, norm, alternative), auc_1, auc_2, count, omitted,
    )
