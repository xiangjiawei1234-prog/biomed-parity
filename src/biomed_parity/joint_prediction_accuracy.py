"""Landmark ROC, AUC, and Brier scores for single-event risk predictions."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _event_vector, _fix_near_ties, _numeric_vector
from .risk_scores import _weighted_auc


@dataclass(frozen=True)
class DynamicROC:
    """Landmark discrimination and weighted classification counts."""

    landmark: float
    horizon: float
    included: NDArray[np.bool_]
    survival_thresholds: NDArray[np.float64]
    true_positive_rate: NDArray[np.float64]
    false_positive_rate: NDArray[np.float64]
    true_positives: NDArray[np.float64]
    false_positives: NDArray[np.float64]
    false_negatives: NDArray[np.float64]
    true_negatives: NDArray[np.float64]
    f1_threshold: float
    youden_threshold: float
    auc: float
    grid_auc: float
    case_weights: NDArray[np.float64]
    control_weights: NDArray[np.float64]
    draw_true_positive_rate: NDArray[np.float64] | None
    draw_false_positive_rate: NDArray[np.float64] | None


@dataclass(frozen=True)
class DynamicBrier:
    """Landmark prediction error and its optional Simpson average."""

    landmark: float
    horizon: float
    included: NDArray[np.bool_]
    n_events: int
    n_censored: int
    score: float
    loss_contributions: NDArray[np.float64]
    midpoint_score: float | None
    integrated_score: float | None


@dataclass(frozen=True)
class _Landmark:
    time: NDArray[np.float64]
    event: NDArray[np.bool_]
    entry: NDArray[np.float64]
    included: NDArray[np.bool_]
    landmark: float
    horizon: float
    compatibility: bool
    model_based: bool

    @classmethod
    def prepare(cls, time, event, landmark, horizon, entry, censoring, convention):
        time = _numeric_vector(time, "time")
        event = _event_vector(event)
        entry = np.zeros_like(time) if entry is None else _numeric_vector(entry, "entry")
        if event.shape != time.shape or entry.shape != time.shape:
            raise ValueError("time, event, and entry must have one value per subject")
        if np.any(entry < 0) or np.any(time < entry):
            raise ValueError("entry and observed time must be nonnegative with entry at or before time")
        if not isinstance(landmark, Real) or not isinstance(horizon, Real) or not (
            np.isfinite(landmark) and np.isfinite(horizon) and 0 <= landmark < horizon
        ):
            raise ValueError("landmark and horizon must be finite with 0 <= landmark < horizon")
        if convention not in ("standard", "jmbayes2"):
            raise ValueError("convention must be 'standard' or 'jmbayes2'")
        if not isinstance(censoring, str) or censoring.lower() not in ("model-based", "ipcw"):
            raise ValueError("censoring must be 'model-based' or 'IPCW'")
        compatibility = convention == "jmbayes2"
        offset = 1e-6 if compatibility else 0
        landmark, horizon = float(landmark + offset), float(horizon + offset)
        included = (entry <= landmark) & (time > landmark)
        if not included.any():
            raise ValueError("no subjects are at risk at the landmark")
        return cls(time[included], event[included], entry[included], included, landmark, horizon, compatibility,
                   censoring.lower() == "model-based")

    def outcomes(self, horizon):
        timely = self.time < horizon if self.compatibility else self.time <= horizon
        case = timely & self.event
        if self.compatibility and not np.any(case):
            raise ValueError("JMbayes2 convention requires an observed event between landmark and horizon")
        return case, self.time > horizon, timely & ~self.event

    def censoring_probabilities(self, cases, horizon):
        time = self.time
        entry = self.entry
        if self.compatibility:
            time, entry = np.split(_fix_near_ties(np.r_[time, entry]), 2)
            if np.any(entry >= time):
                raise ValueError("JMbayes2 near-tie adjustment collapsed a follow-up interval")
        knots, index = np.unique(time, return_inverse=True)
        at_risk = np.searchsorted(np.sort(entry), knots) - np.searchsorted(np.sort(time), knots)
        deaths = np.bincount(index, weights=~self.event, minlength=len(knots))
        survival = np.r_[1.0, np.cumprod(1 - deaths / at_risk)]
        # survival 3.8-6 preserves the input order of summary(survfit, times=).
        side = "right" if self.compatibility else "left"
        case_survival = survival[np.searchsorted(knots, self.time[cases], side=side)]
        horizon_survival = survival[np.searchsorted(knots, horizon, side="right")]
        return case_survival, horizon_survival

    def probabilities(self, value, name, required, *, draws=False):
        shape = len(self.included)
        if value is None:
            if required.any():
                raise ValueError(f"{name} is required for subjects censored by the horizon")
            return np.zeros_like(self.time)
        values = np.asarray(value)
        if (values.ndim != (2 if draws else 1) or not len(values) or values.shape[-1] != shape
                or values.dtype.kind not in "biuf"):
            raise ValueError(f"{name} must contain one probability per subject{' in each draw' if draws else ''}")
        values = values[..., self.included].astype(float)
        selected = values[..., required]
        if not (np.isfinite(selected).all() and np.all((0 <= selected) & (selected <= 1))):
            raise ValueError(f"{name} must contain finite probabilities in [0, 1] for the required subjects")
        return values

    def expand(self, values):
        expanded = np.zeros(len(self.included))
        expanded[self.included] = values
        return expanded


def _roc_counts(risks, thresholds, case_weights, control_weights):
    survival = 1 - risks
    order = np.argsort(survival, kind="stable")
    count = np.searchsorted(survival[order], thresholds, side="left")
    result = np.column_stack((case_weights, control_weights))[order]
    prefix = np.vstack((np.zeros(2), np.cumsum(result, axis=0)))
    return prefix[count].T


def _roc_rates(positive, total):
    return positive / total if total else np.full_like(positive, np.nan)


def _optimal_threshold(thresholds, statistic):
    maximum = np.max(statistic)
    return float(np.median(thresholds[statistic == maximum])) if np.isfinite(maximum) else np.nan


def _require_ipcw_positivity(case_survival, horizon_survival, horizon_weight_needed):
    if np.any(case_survival <= 0) or (horizon_weight_needed and horizon_survival <= 0):
        raise ValueError("Kaplan–Meier censoring survival must be positive for the IPCW comparison")


def dynamic_roc(
    time: ArrayLike,
    event: ArrayLike,
    risks: ArrayLike,
    landmark: float,
    horizon: float,
    *,
    entry: ArrayLike | None = None,
    censoring: str = "model-based",
    censored_risks: ArrayLike | None = None,
    risk_draws: ArrayLike | None = None,
    convention: str = "standard",
) -> DynamicROC:
    """Score cumulative/dynamic discrimination from subject-level event risks.

    Model-based weighting requires residual risks for subjects censored by the
    horizon. IPCW uses a marginal Kaplan–Meier estimate of censoring survival.
    The standard AUC uses all distinct risks, awarding half credit to ties.
    The JMbayes2 convention reproduces the historical grid and weights.
    """
    data = _Landmark.prepare(time, event, landmark, horizon, entry, censoring, convention)
    case, control, censored = data.outcomes(data.horizon)
    risk = data.probabilities(risks, "risks", np.ones_like(case))
    case_weight = case.astype(float)
    if data.model_based:
        probabilities = data.probabilities(censored_risks, "censored_risks", censored)
        case_weight[censored] = probabilities[censored]
        control_weight = 1 - case_weight
    else:
        case_survival, horizon_survival = data.censoring_probabilities(case, data.horizon)
        _require_ipcw_positivity(case_survival, horizon_survival, control.any())
        case_weight[case] = case_survival if data.compatibility else 1 / case_survival
        control_weight = control.astype(float)
        if not data.compatibility and control.any():
            control_weight /= horizon_survival

    thresholds = np.linspace(0, 1, 1001)
    case_total, control_total = case_weight.sum(), control_weight.sum()
    n_true, n_false = _roc_counts(risk, thresholds, case_weight, control_weight)
    missed, true_negative = case_total - n_true, control_total - n_false
    tp = _roc_rates(n_true, case_total)
    fp = _roc_rates(n_false, control_total)
    grid_auc = float(np.nansum(np.diff(fp) * (tp[:-1] + tp[1:]) / 2))
    if not data.compatibility and (not case_total or not control_total):
        grid_auc = np.nan
    auc = grid_auc if data.compatibility else _weighted_auc(risk, case_weight, control_weight)[0]
    denominator = 2 * n_true + missed + n_false
    f1 = np.divide(2 * n_true, denominator, where=denominator > 0, out=np.zeros_like(n_true))
    true_draws, false_draws = None, None
    if risk_draws is not None:
        draws = data.probabilities(risk_draws, "risk_draws", np.ones_like(case), draws=True)
        counts = np.asarray([_roc_counts(draw, thresholds, case_weight, control_weight) for draw in draws])
        true_draws = _roc_rates(counts[:, 0], case_total)
        false_draws = _roc_rates(counts[:, 1], control_total)
    return DynamicROC(
        data.landmark, data.horizon, data.included, thresholds, tp, fp, n_true, n_false, missed, true_negative,
        _optimal_threshold(thresholds, f1) if case_total else np.nan, _optimal_threshold(thresholds, tp - fp),
        auc, grid_auc, data.expand(case_weight), data.expand(control_weight), true_draws, false_draws,
    )


def _brier_at(data, horizon, risks, censored_risks):
    case, control, censored = data.outcomes(horizon)
    risk = data.probabilities(risks, "risks", np.ones_like(case))
    loss = np.zeros_like(risk)
    if data.model_based:
        probabilities = data.probabilities(censored_risks, "censored_risks", censored)[censored]
        loss[case] = (1 - risk[case])**2
        loss[control] = risk[control]**2
        loss[censored] = probabilities * (1 - risk[censored])**2 + (1 - probabilities) * risk[censored]**2
    else:
        case_survival, horizon_survival = data.censoring_probabilities(case, horizon)
        _require_ipcw_positivity(case_survival, horizon_survival, control.any() or censored.any())
        loss[case] = (1 - risk[case])**2 / case_survival
        if control.any():
            loss[control] = risk[control]**2 / horizon_survival
    return float(loss.mean()), loss, int(case.sum()), int(censored.sum())


def dynamic_brier(
    time: ArrayLike,
    event: ArrayLike,
    risks: ArrayLike,
    landmark: float,
    horizon: float,
    *,
    entry: ArrayLike | None = None,
    censoring: str = "model-based",
    censored_risks: ArrayLike | None = None,
    midpoint_risks: ArrayLike | None = None,
    midpoint_censored_risks: ArrayLike | None = None,
    convention: str = "standard",
) -> DynamicBrier:
    """Score landmark probability accuracy with model-based or IPCW weights.

    With midpoint risks, also return the Simpson average from landmark to
    horizon. Its contribution at the landmark is zero.
    """
    data = _Landmark.prepare(time, event, landmark, horizon, entry, censoring, convention)
    score, losses, cases, censored = _brier_at(data, data.horizon, risks, censored_risks)
    midpoint_score, integrated = None, None
    if midpoint_risks is not None:
        midpoint = data.landmark + (data.horizon - data.landmark) / 2
        midpoint_score = _brier_at(data, midpoint, midpoint_risks, midpoint_censored_risks)[0]
        integrated = 2 * midpoint_score / 3 + score / 6
    elif midpoint_censored_risks is not None:
        raise ValueError("midpoint_censored_risks require midpoint_risks")
    return DynamicBrier(data.landmark, data.horizon, data.included, cases, censored, score, data.expand(losses),
                        midpoint_score, integrated)
