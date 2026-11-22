"""Decision curves from single-event landmark risk predictions."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc, betaincc

from ._survival_inputs import _numeric_vector
from .joint_prediction_accuracy import _Landmark, _require_ipcw_positivity


@dataclass(frozen=True)
class DecisionRuleCurve:
    """Decision utility and weighted errors across thresholds."""

    net_benefit: NDArray[np.float64]
    expected_cost: NDArray[np.float64]
    true_positives: NDArray[np.float64]
    false_positives: NDArray[np.float64]
    false_negatives: NDArray[np.float64]
    weighted_expected_cost: float | None


@dataclass(frozen=True)
class DynamicDecisionCurve:
    """Landmark decision curves for acting by risk, on everyone, or on no one."""

    landmark: float
    horizon: float
    included: NDArray[np.bool_]
    n_events: int
    n_censored: int
    thresholds: NDArray[np.float64]
    model: DecisionRuleCurve
    treat_all: DecisionRuleCurve
    treat_none: DecisionRuleCurve
    case_weights: NDArray[np.float64]
    control_weights: NDArray[np.float64]


def _external_prediction_cohort(data):
    if not data.compatibility:
        return data
    eligible = data.entry < data.landmark
    if eligible.all():
        return data
    if not eligible.any():
        raise ValueError("no subjects entered strictly before the shifted landmark")
    included = data.included.copy()
    included[included] = eligible
    return replace(data, included=included, time=data.time[eligible],
                   event=data.event[eligible], entry=data.entry[eligible])


def _beta_cost(risk, cases, controls, shape, total):
    if shape is None:
        return None
    a, b = shape
    unit = shape / max(shape)
    case_share, control_share = (unit / unit.sum())[::-1]
    errors = (cases * case_share * betaincc(a, b + 1, risk)
              + controls * control_share * betainc(a + 1, b, risk))
    return float(errors.sum() / total)


def _rule(threshold, true_positive, false_positive, false_negative, n, weighted_cost):
    net_benefit = (true_positive - false_positive * threshold / (1 - threshold)) / n
    expected_cost = (false_positive * threshold + false_negative * (1 - threshold)) / n
    return DecisionRuleCurve(net_benefit, expected_cost, true_positive, false_positive,
                             false_negative, weighted_cost)


def dynamic_decision_curve(
    time: ArrayLike,
    event: ArrayLike,
    risks: ArrayLike,
    landmark: float,
    horizon: float,
    thresholds: ArrayLike,
    *,
    entry: ArrayLike | None = None,
    censoring: str = "model-based",
    censored_risks: ArrayLike | None = None,
    convention: str = "standard",
    beta_shape: ArrayLike | None = None,
) -> DynamicDecisionCurve:
    """Compare net benefit and expected cost at one or more decision thresholds.

    An individual is assigned to treatment when their event risk strictly
    exceeds the threshold. The output includes the treat-all and treat-none
    comparators. Model-based handling requires residual event risks from the
    censoring times. IPCW estimates case and control weights from a marginal
    censoring Kaplan–Meier curve.

    Optional beta_shape=(a, b), with positive shape parameters, averages
    expected costs over a beta-distributed threshold. The JMbayes2 convention
    follows that package's external-prediction tvNB, tvEC and tvIWEC methods.
    """
    thresholds = _numeric_vector(np.atleast_1d(thresholds), "thresholds")
    if np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("thresholds must lie strictly between zero and one")
    if beta_shape is not None:
        beta_shape = _numeric_vector(beta_shape, "beta_shape")
        if beta_shape.shape != (2,) or np.any(beta_shape <= 0):
            raise ValueError("beta_shape must contain two positive shape parameters")

    data = _Landmark.prepare(time, event, landmark, horizon, entry, censoring, convention)
    data = _external_prediction_cohort(data)
    case, control, censored = data.outcomes(data.horizon)
    risk = data.probabilities(risks, "risks", np.ones_like(case))
    case_weight, control_weight = case.astype(float), control.astype(float)
    if data.model_based:
        residual = data.probabilities(censored_risks, "censored_risks", censored)[censored]
        case_weight[censored] = residual
        control_weight[censored] = 1 - residual
    else:
        case_survival, horizon_survival = data.censoring_probabilities(case, data.horizon)
        _require_ipcw_positivity(case_survival, horizon_survival, control.any() or censored.any())
        case_weight[case] = 1 / case_survival
        if control.any():
            control_weight /= horizon_survival

    order = np.argsort(risk, kind="stable")
    cutoffs = np.searchsorted(risk[order], thresholds, side="right")
    ordered_cases = case_weight[order]
    ordered_controls = control_weight[order]
    treated_cases = np.r_[np.cumsum(ordered_cases[::-1])[::-1], 0.][cutoffs]
    treated_controls = np.r_[np.cumsum(ordered_controls[::-1])[::-1], 0.][cutoffs]
    untreated_cases = np.r_[0., np.cumsum(ordered_cases)][cutoffs]
    total = len(risk)
    all_cases = np.full_like(thresholds, case_weight.sum())
    all_controls = np.full_like(thresholds, control_weight.sum())
    zeros = np.zeros_like(thresholds)

    model = _rule(thresholds, treated_cases, treated_controls, untreated_cases, total,
                  _beta_cost(risk, case_weight, control_weight, beta_shape, total))
    treat_all = _rule(thresholds, all_cases, all_controls, zeros, total,
                      _beta_cost(np.ones_like(risk), case_weight, control_weight, beta_shape, total))
    treat_none = _rule(thresholds, zeros, zeros, all_cases, total,
                       _beta_cost(np.zeros_like(risk), case_weight, control_weight, beta_shape, total))
    return DynamicDecisionCurve(
        data.landmark, data.horizon, data.included, int(case.sum()), int(censored.sum()), thresholds,
        model, treat_all, treat_none, data.expand(case_weight), data.expand(control_weight),
    )
