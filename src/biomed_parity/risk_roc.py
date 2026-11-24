"""Censoring-adjusted ROC curves and operating points for competing risks."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from .risk_scores import _CensoringKM, _fit_censoring, _scoring_inputs, _summary


@dataclass(frozen=True)
class RiskROCCurve:
    """One threshold curve and its complete empirical AUC."""

    thresholds: NDArray[np.float64]
    true_positive_rate: NDArray[np.float64]
    false_positive_rate: NDArray[np.float64]
    auc: float


@dataclass(frozen=True)
class RiskOperatingPoint:
    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64] | None
    confidence_interval: NDArray[np.float64] | None
    influence: NDArray[np.float64] | None


@dataclass(frozen=True)
class RiskCutpoints:
    """Each field is indexed by model, horizon and cutpoint."""

    cutpoints: NDArray[np.float64]
    sensitivity: RiskOperatingPoint
    specificity: RiskOperatingPoint
    positive_predictive_value: RiskOperatingPoint
    negative_predictive_value: RiskOperatingPoint


@dataclass(frozen=True)
class CompetingRiskROC:
    horizons: NDArray[np.float64]
    curves: tuple[tuple[RiskROCCurve, ...], ...]
    operating_points: RiskCutpoints | None


def _threshold_values(values, name):
    if values is None:
        return None
    array = np.asarray(values)
    if array.dtype.kind not in "buif" or array.ndim != 1 or not len(array) or np.isnan(array).any():
        raise ValueError(f"{name} must be a nonempty vector of real thresholds")
    return array.astype(float, copy=False)


def _curve(prediction, cases, controls, thresholds):
    order = np.argsort(-prediction, kind="stable")
    ordered = prediction[order]
    last_at_score = np.r_[ordered[1:] != ordered[:-1], True]
    observed = ordered[last_at_score]
    case_mass = np.r_[0., np.cumsum(cases[order])]
    control_mass = np.r_[0., np.cumsum(controls[order])]
    with np.errstate(divide="ignore", invalid="ignore"):
        true_rate = case_mass / case_mass[-1]
        false_rate = control_mass / control_mass[-1]
    full_true = np.r_[0., true_rate[1:][last_at_score]]
    full_false = np.r_[0., false_rate[1:][last_at_score]]
    auc = np.sum(np.diff(full_false) * (full_true[1:] + full_true[:-1]) * 0.5)
    if thresholds is None:
        thresholds = observed
        indices = np.flatnonzero(last_at_score) + 1
    else:
        indices = np.searchsorted(-ordered, -thresholds, side="right")
    return RiskROCCurve(thresholds, true_rate[indices], false_rate[indices], float(auc)), ordered, case_mass, control_mass


def _ratio_values(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator > 0,
                     out=np.full(np.shape(numerator), np.nan))


def _cutpoint_values(ordered, case_mass, control_mass, cutpoints, legacy):
    count = np.searchsorted(-ordered, -cutpoints, side="left")
    tp, fp = case_mass[count], control_mass[count]
    tn = np.maximum(control_mass[-1] - fp, 0)
    fn = np.maximum(case_mass[-1] - tp, 0)
    negative_total = len(ordered) - (tp + fp) if legacy else tn + fn
    if legacy:
        tolerance = 8 * np.finfo(float).eps * len(ordered)
        negative_total[np.abs(negative_total) <= tolerance] = 0
    return np.stack((
        _ratio_values(tp, case_mass[-1]), _ratio_values(tn, control_mass[-1]),
        _ratio_values(tp, tp + fp), _ratio_values(tn, negative_total),
    ))


def _operating_influence(prediction, cutpoints, estimates, cases, controls, censoring, included, conservative, legacy):
    result = np.full((4, len(cutpoints), len(prediction)), np.nan)
    all_weight = cases + controls
    censoring_influence = (
        censoring.sampling_influence_exact if isinstance(censoring, _CensoringKM) else censoring.sampling_influence
    )
    for index, threshold in enumerate(cutpoints):
        positive = prediction > threshold
        tp, tn = cases * positive, controls * ~positive
        denominators = (
            cases, controls, all_weight * positive, -all_weight * positive if legacy else all_weight * ~positive,
        )
        for measure, (numerator, denominator) in enumerate(zip((tp, tn, tp, tn), denominators, strict=True)):
            value = estimates[measure, index]
            if not np.isfinite(value):
                continue
            mean_denominator = denominator.mean() + (1 if legacy and measure == 3 else 0)
            if mean_denominator <= 0:
                continue
            sensitivity = (numerator - value * denominator) / mean_denominator
            influence = sensitivity - value / mean_denominator if legacy and measure == 3 else sensitivity
            if not conservative:
                influence = influence + censoring_influence(sensitivity, included)
            result[measure, index] = influence
    return result


def competing_risk_roc(
    time: ArrayLike,
    status: ArrayLike,
    horizons: ArrayLike,
    risks: ArrayLike,
    *,
    cause: int = 1,
    thresholds: ArrayLike | None = None,
    cutpoints: ArrayLike | None = None,
    censoring_covariates: ArrayLike | None = None,
    censoring_strata: ArrayLike | None = None,
    confidence_level: float | None = None,
    conservative: bool = False,
    predictive_values: Literal["weighted", "riskregression"] = "weighted",
) -> CompetingRiskROC:
    """Evaluate IPCW ROC curves and optional cutpoint-specific metrics.

    Curve thresholds count scores greater than or equal to the threshold.
    Operating cutpoints use strictly greater scores, matching riskRegression.
    Cases have the target event and controls either remain event-free or have
    experienced a competing event by the horizon. Early censoring contributes
    zero weight; the censoring model is shared with score_competing_risks.

    The default negative predictive value divides by weighted negatives.
    Use 'riskregression' to reproduce NPV with one minus the IPCW positive
    mass as denominator. Confidence intervals are pointwise influence intervals.
    """
    times, events, evaluation, predictions = _scoring_inputs(time, status, horizons, risks, cause)
    if not isinstance(predictive_values, str) or predictive_values not in ("weighted", "riskregression"):
        raise ValueError("predictive_values must be 'weighted' or 'riskregression'")
    if not isinstance(conservative, (bool, np.bool_)):
        raise ValueError("conservative must be a boolean")
    if confidence_level is not None and (not isinstance(confidence_level, Real) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be between 0 and 1")
    thresholds = _threshold_values(thresholds, "thresholds")
    cutpoints = _threshold_values(cutpoints, "cutpoints")
    if cutpoints is None and confidence_level is not None:
        raise ValueError("confidence_level requires cutpoints")
    legacy = predictive_values == "riskregression"
    censoring = _fit_censoring(times, events, censoring_covariates, censoring_strata,
                               exact_cox=confidence_level is not None and not conservative)
    curves = [[] for _ in predictions]
    estimates, influence = None, None
    critical = None
    if cutpoints is not None:
        estimates = np.empty((4, len(predictions), len(evaluation), len(cutpoints)))
        if confidence_level is not None:
            influence = np.empty((*estimates.shape, len(times)))
            critical = norm.isf((1 - confidence_level) / 2)

    for j, horizon in enumerate(evaluation):
        before = times <= horizon
        cases = before & (events == cause)
        weight, included = censoring.weights_at(before & (events > 0), ~before, horizon)
        case_weight, control_weight = weight * cases, weight * ~cases
        for model, prediction in enumerate(predictions[:, :, j]):
            prediction = prediction.astype(float, copy=False)
            curve, ordered, case_mass, control_mass = _curve(prediction, case_weight, control_weight, thresholds)
            curves[model].append(curve)
            if estimates is not None:
                point = _cutpoint_values(ordered, case_mass, control_mass, cutpoints, legacy)
                estimates[:, model, j] = point
                if influence is not None:
                    influence[:, model, j] = _operating_influence(
                        prediction, cutpoints, point, case_weight, control_weight, censoring, included,
                        conservative, legacy,
                    )
    operating = None
    if estimates is not None:
        points = []
        for k, estimate in enumerate(estimates):
            error, bounds, iid = None, None, None
            if influence is not None:
                iid = influence[k]
                summary = _summary(estimate, iid, critical, clipped=not (legacy and k == 3))
                error = summary.standard_error
                bounds = np.stack((summary.lower, summary.upper), axis=-1)
            points.append(RiskOperatingPoint(estimate, error, bounds, iid))
        operating = RiskCutpoints(cutpoints, *points)
    return CompetingRiskROC(evaluation, tuple(tuple(curve) for curve in curves), operating)
