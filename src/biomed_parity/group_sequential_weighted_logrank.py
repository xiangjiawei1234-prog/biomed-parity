"""Weighted log-rank information under piecewise proportional or changing hazards."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from .group_sequential import (
    CrossingProbabilities,
    _bound_vector,
    _crossings,
    _design_spending,
    _increment_sd,
    _next_stage,
    efficacy_boundaries,
)
from .group_sequential_spending import (
    FutilitySpending, HarmProbabilities, HarmSpending, SpendingFunction, _harm_boundaries, _spending_boundaries,
)
from .group_sequential_survival import (
    SurvivalTrial,
    SurvivalTrialCounts,
    _expected_counts,
    _nonnegative_array,
    _rate_matrix,
    _scalar,
)


@dataclass(frozen=True)
class FlemingHarringtonWeight:
    """Weights proportional to pooled survival and failure to the given powers."""

    survival_power: float = 0.0
    failure_power: float = 0.0

    def __post_init__(self):
        for name in ("survival_power", "failure_power"):
            object.__setattr__(self, name, _scalar(getattr(self, name), name, positive=False))


@dataclass(frozen=True)
class ModestLogrankWeight:
    """Capped reciprocal pooled survival weights."""

    maximum: float = np.inf
    truncation_age: float | None = None

    def __post_init__(self):
        if not (isinstance(self.maximum, Real) and self.maximum == np.inf):
            object.__setattr__(self, "maximum", _scalar(self.maximum, "maximum", positive=True))
        if self.truncation_age is not None:
            object.__setattr__(
                self, "truncation_age", _scalar(self.truncation_age, "truncation_age", positive=True),
            )


@dataclass(frozen=True)
class WeightedLogrankInformation:
    """Expected enrollment, events and asymptotic moments at each analysis."""

    analysis_times: NDArray[np.float64]
    counts: SurvivalTrialCounts
    planned_enrollment: float
    mean_score: NDArray[np.float64]
    sigma2: NDArray[np.float64]
    theta: NDArray[np.float64]
    information: NDArray[np.float64]
    null_information: NDArray[np.float64]
    average_hazard_ratio: NDArray[np.float64]

    @property
    def delta(self) -> NDArray[np.float64]:
        return self.mean_score / self.planned_enrollment


@dataclass(frozen=True)
class WeightedLogrankPower:
    """First crossings evaluated on the selected information scales."""

    upper_boundaries: NDArray[np.float64]
    lower_boundaries: NDArray[np.float64]
    null: CrossingProbabilities
    alternative: CrossingProbabilities

    @property
    def power(self) -> float:
        return self.alternative.upper_total

    @property
    def type1_error(self) -> float:
        return self.null.upper_total


@dataclass(frozen=True)
class WeightedLogrankHarmPower(WeightedLogrankPower):
    """Add harm probabilities for the main trial and a harm-only monitoring path."""

    null: HarmProbabilities
    alternative: HarmProbabilities
    harm_boundaries: NDArray[np.float64]
    harm_monitoring_null: CrossingProbabilities
    harm_monitoring_alternative: CrossingProbabilities


def _timeline(values, name):
    array = _nonnegative_array(values, name, (0, 1)).reshape(-1)
    if array[0] == 0 or np.any(np.diff(array) <= 0):
        raise ValueError(f"{name} must be positive and strictly increasing")
    return array


def _calendar(trial, hazards, analysis_times, event_targets, max_time):
    if analysis_times is None and event_targets is None:
        raise ValueError("provide analysis_times or event_targets")
    if event_targets is None:
        return _timeline(analysis_times, "analysis_times")
    targets = _timeline(event_targets, "event_targets")
    minima = np.zeros_like(targets) if analysis_times is None else _timeline(analysis_times, "analysis_times")
    if minima.shape != targets.shape:
        raise ValueError("analysis_times and event_targets must have the same length")
    horizon = max(_scalar(max_time, "max_time", positive=True), minima[-1])

    def events(time):
        return _expected_counts(trial, time, trial.control_hazards, hazards).total_events

    if events(horizon) < targets[-1]:
        raise ValueError("event_targets exceed the projected events at max_time")
    return np.array([
        time if events(time) >= target else brentq(lambda x: events(x) - target, time, horizon)
        for time, target in zip(minima, targets, strict=True)
    ])


def _accrual_curve(trial):
    ends = np.cumsum(trial.accrual_durations)
    starts = np.r_[0, ends]
    changes = trial.accrual_durations[:, None] * trial.accrual_rates
    total = np.vstack((np.zeros(changes.shape[1]), changes.cumsum(axis=0)))
    rates = np.vstack((trial.accrual_rates, np.zeros(changes.shape[1])))

    def enrollment(time):
        period = np.searchsorted(ends, time, side="right")
        return total[period] + (time - starts[period]) * rates[period]

    return ends, enrollment


def _hazard_curves(trial, experimental_hazards, fractions):
    durations = trial.hazard_durations
    ends = np.cumsum(durations)
    starts = np.r_[0, ends]
    hazard = np.stack((trial.control_hazards, experimental_hazards))
    null_hazard = np.einsum("i,ijk->jk", fractions, hazard)
    hazards = np.vstack((hazard, np.broadcast_to(null_hazard, hazard.shape)))
    dropout = np.stack((trial.control_dropout, trial.experimental_dropout) * 2)
    prior_hazard = np.pad(
        np.cumsum(hazards[:, :-1] * durations[None, :, None], axis=1), ((0, 0), (1, 0), (0, 0)),
    )
    prior_dropout = np.pad(
        np.cumsum(dropout[:, :-1] * durations[None, :, None], axis=1), ((0, 0), (1, 0), (0, 0)),
    )

    def curves(age):
        period = np.searchsorted(ends, age, side="right")
        duration = age - starts[period]
        survival = prior_hazard[:, period] + duration * hazards[:, period]
        losses = prior_dropout[:, period] + duration * dropout[:, period]
        return hazards[:, period], survival, losses

    return ends, curves


def _risk_shares(risk):
    total = risk.sum(axis=0)
    return np.divide(risk, total, out=np.zeros_like(risk), where=total > 0)


def _weight_at(weight, fractions, cumulative_hazard):
    if weight == "logrank":
        return 1.0
    survival = fractions @ np.exp(-cumulative_hazard)
    if isinstance(weight, FlemingHarringtonWeight):
        failure = fractions @ -np.expm1(-cumulative_hazard)
        return survival**weight.survival_power * failure**weight.failure_power
    return np.divide(
        1, survival, out=np.full_like(survival, weight.maximum), where=survival > 1 / weight.maximum,
    )


def _weighted_moments(time, accrual, curves, fractions, points, weight, approx):
    equal = np.array([0.5, 0.5])

    def integrand(age):
        failure, cumulative, loss = curves(age)
        survival = np.exp(-cumulative - loss) * accrual(time - age)
        weighted_age = age
        if isinstance(weight, ModestLogrankWeight) and weight.truncation_age is not None:
            weighted_age = min(age, weight.truncation_age)
        weight_hazard = cumulative if weighted_age == age else curves(weighted_age)[1]
        alternative_weight = _weight_at(weight, fractions, weight_hazard[:2])
        null_weight = _weight_at(weight, fractions, weight_hazard[2:])
        equal_weight = _weight_at(weight, equal, weight_hazard[:2])

        risk = survival[:2] * fractions[:, None]
        other_risk = survival[2:] * fractions[:, None]
        equal_risk = survival[:2] / 2
        share = _risk_shares(risk)
        null_share = _risk_shares(other_risk)
        equal_share = _risk_shares(equal_risk)
        gap = failure[1] - failure[0]
        mean = alternative_weight * share[0] * risk[1] * gap
        variance = alternative_weight**2 * share.prod(axis=0) * (risk * failure[:2]).sum(axis=0)
        null_variance = null_weight**2 * null_share.prod(axis=0) * (other_risk * failure[2:]).sum(axis=0)
        equal_mean = equal_weight * equal_share[0] * equal_risk[1] * gap
        normalizer = equal_weight * equal_share.prod(axis=0) * (equal_risk * failure[:2]).sum(axis=0)
        if approx == "generalized_schoenfeld":
            log_ratio = np.log(failure[1]) - np.log(failure[0])
            mean = alternative_weight * log_ratio * share.prod(axis=0) * (risk * failure[:2]).sum(axis=0)
            equal_mean = log_ratio * normalizer
        elif approx == "event_driven":
            log_ratio = np.log(failure[1]) - np.log(failure[0])
            variance = fractions.prod() * (risk * failure[:2]).sum(axis=0)
            null_variance = fractions.prod() * (other_risk * failure[2:]).sum(axis=0)
            mean = log_ratio * variance
            equal_mean = log_ratio * .25 * (equal_risk * failure[:2]).sum(axis=0)
        return np.array([mean.sum(), variance.sum(), null_variance.sum(), equal_mean.sum(), normalizer.sum()])

    internal = np.unique(points[(points > 0) & (points < time)])
    moments, _ = quad_vec(integrand, 0, time, points=internal, epsabs=1e-9, epsrel=1e-9)
    return moments


def weighted_logrank_information(
    trial: SurvivalTrial,
    *,
    hazard_ratios: ArrayLike | None = None,
    analysis_times: ArrayLike | None = None,
    event_targets: ArrayLike | None = None,
    weight: str | FlemingHarringtonWeight | ModestLogrankWeight = "logrank",
    max_time: float = 1000.0,
    approx: Literal["asymptotic", "generalized_schoenfeld", "event_driven"] = "asymptotic",
) -> WeightedLogrankInformation:
    """Integrate weighted log-rank moments at planned calendar looks.

    Hazard ratios follow the failure and dropout periods of the trial.
    For each look the calendar time is the later of its minimum analysis
    time and its projected event target. Each stratum has its own risk
    balance and weights. The null uses a common allocation-weighted hazard.
    Both log-ratio approximations require positive hazards. Event-driven
    moments additionally require unit weights and proportional hazards
    within each stratum. Their information includes the enrollment fraction.
    """
    if not isinstance(trial, SurvivalTrial):
        raise ValueError("trial must be a SurvivalTrial")
    if not isinstance(weight, (FlemingHarringtonWeight, ModestLogrankWeight)) and (
        not isinstance(weight, str) or weight != "logrank"
    ):
        raise ValueError("weight must be 'logrank', a FlemingHarringtonWeight or a ModestLogrankWeight")
    control = trial.control_hazards
    ratios = _rate_matrix(
        trial.hazard_ratio if hazard_ratios is None else hazard_ratios, "hazard_ratios", *control.shape,
    )
    with np.errstate(over="ignore"):
        experimental = control * ratios
    if approx not in ("asymptotic", "generalized_schoenfeld", "event_driven"):
        raise ValueError("unknown log-rank approximation")
    if approx != "asymptotic" and (np.any(control <= 0) or np.any(experimental <= 0)):
        raise ValueError("log hazard ratios require positive hazards")
    if approx == "event_driven":
        if weight != "logrank" and weight != FlemingHarringtonWeight():
            raise ValueError("event_driven requires a constant unit weight")
        if not np.all(ratios == ratios[0]):
            raise ValueError("event_driven requires proportional hazards within each stratum")
    if not np.isfinite(experimental).all():
        raise ValueError("experimental hazards must be finite")
    with np.errstate(over="ignore"):
        planned = float((trial.accrual_rates * trial.accrual_durations[:, None]).sum())
    if not np.isfinite(planned) or planned <= 0:
        raise ValueError("the trial must have finite, positive projected enrollment")
    times = _calendar(trial, experimental, analysis_times, event_targets, max_time)
    counts = [
        _expected_counts(trial, time, control, experimental)
        for time in times
    ]
    stacked_counts = SurvivalTrialCounts(*(np.stack([getattr(c, name) for c in counts]) for name in (
        "control_events", "experimental_events", "control_enrollment", "experimental_enrollment",
    )))
    allocation = trial.allocation_ratio
    fractions = np.array([1 / (1 + allocation), allocation / (1 + allocation)])
    accrual_ends, accrual = _accrual_curve(trial)
    hazard_ends, curves = _hazard_curves(trial, experimental, fractions)
    truncation = weight.truncation_age if isinstance(weight, ModestLogrankWeight) else None
    breakpoints = hazard_ends if truncation is None else np.r_[hazard_ends, truncation]
    moments = [
        _weighted_moments(time, accrual, curves, fractions, np.r_[breakpoints, time - accrual_ends], weight, approx)
        for time in times
    ]
    score, information, null_information, equal_mean, normalizer = np.array(moments).T
    enrolled = stacked_counts.total_enrollment
    sigma2 = np.divide(information, enrolled, where=enrolled > 0, out=np.full_like(enrolled, np.nan))
    if approx == "event_driven":
        # The event-driven variance uses event probability per planned
        # participant, then multiplies by accrued enrollment at each look.
        sigma2 = information / planned
        information = sigma2 * enrolled
        null_information = null_information * (enrolled / planned)
    theta = np.divide(-score / planned, sigma2, where=sigma2 > 0, out=np.full_like(sigma2, np.nan))
    ahr = np.exp(np.divide(equal_mean, normalizer, where=normalizer > 0, out=np.full_like(normalizer, np.nan)))
    return WeightedLogrankInformation(
        times, stacked_counts, planned, score, sigma2, theta, information, null_information, ahr,
    )


def _binding_upper(fractions, lower, alpha, spending, parameter):
    increments = np.diff(_design_spending(fractions, alpha, "alpha", spending, parameter), prepend=0)
    upper = np.full_like(fractions, np.inf)
    previous = 0.0
    nodes = np.zeros(1)
    mass = np.ones(1)
    for look, (time, minimum, target) in enumerate(zip(fractions, lower, increments, strict=True)):
        stage = _next_stage(time, previous, nodes, mass)
        available = stage.tail(minimum, upper=True)
        if target > available:
            raise ValueError("binding lower boundaries leave insufficient probability for efficacy spending")
        upper[look] = max(minimum, stage.quantile(target, upper=True))
        if look + 1 < len(fractions):
            remaining = max(0.0, available - target)
            nodes, mass = stage.restrict(minimum, upper[look], _increment_sd(time, fractions[look + 1]), remaining)
            previous = time
    return upper


def weighted_logrank_power(
    information: WeightedLogrankInformation,
    *,
    upper_boundaries: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
    information_scale: Literal["null", "alternative", "separate"] = "null",
    alpha: float = 0.025,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    binding: bool = False,
    futility_spending: FutilitySpending | None = None,
    efficacy_timing: ArrayLike | None = None,
    test_efficacy: bool | ArrayLike = True,
    test_futility: bool | ArrayLike = True,
    harm_boundaries: ArrayLike | None = None,
    harm_spending: HarmSpending | None = None,
    test_harm: bool | ArrayLike = True,
) -> WeightedLogrankPower:
    """Project crossings with analysis-specific drift on canonical scales.

    The null or alternative scale can be shared between hypotheses. The
    separate option uses each hypothesis's information, including for its
    standardized Z statistic. Efficacy spending uses the selected null
    scale and includes the lower stops only when binding is true. Both
    actual bounds are applied when reporting crossings under each hypothesis.
    Futility spending uses its selected hypothesis and information timing.
    Optional harm monitoring follows gsDesign2 and keeps the primary
    efficacy/futility design intact. Harm is also reported as an exclusive
    subset of the primary lower crossing probability.
    """
    if not isinstance(information, WeightedLogrankInformation):
        raise ValueError("information must be a WeightedLogrankInformation")
    if information_scale == "null":
        null, alternative = (information.null_information,) * 2
    elif information_scale == "alternative":
        null, alternative = (information.information,) * 2
    elif information_scale == "separate":
        null, alternative = information.null_information, information.information
    else:
        raise ValueError("information_scale must be 'null', 'alternative' or 'separate'")
    if not isinstance(binding, (bool, np.bool_)):
        raise ValueError("binding must be boolean")
    for times in (null, alternative):
        if not np.isfinite(times).all() or times[0] <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError("information must be positive and strictly increasing")
    means = information.theta * np.sqrt(alternative)
    if not np.isfinite(means).all():
        raise ValueError("the schedule must give a finite drift at every analysis")
    fractions = null / null[-1]
    alternative_fractions = alternative / alternative[-1]
    upper = None if upper_boundaries is None else _bound_vector(upper_boundaries, len(null), "upper_boundaries")
    lower = None if lower_boundaries is None else _bound_vector(lower_boundaries, len(null), "lower_boundaries")
    if (futility_spending is not None or efficacy_timing is not None or callable(spending)
            or test_efficacy is not True or test_futility is not True):
        upper, lower = _spending_boundaries(
            fractions, alternative_fractions, means, upper, lower, alpha=alpha, spending=spending, parameter=parameter,
            binding=binding, efficacy_timing=efficacy_timing, futility=futility_spending, test_efficacy=test_efficacy,
            test_futility=test_futility,
        )
    else:
        if lower is None:
            lower = np.full_like(null, -np.inf)
        if upper is None:
            if binding and np.any(~np.isneginf(lower)):
                upper = _binding_upper(fractions, lower, alpha, spending, parameter)
            else:
                upper = efficacy_boundaries(fractions, alpha=alpha, spending=spending, parameter=parameter).z_boundaries
    if np.any(lower > upper):
        raise ValueError("lower boundaries must not exceed upper boundaries")
    if harm_boundaries is not None or harm_spending is not None:
        harm = _harm_boundaries(fractions, upper, lower, harm_boundaries, harm_spending, test_harm)
        return WeightedLogrankHarmPower(
            upper, lower, HarmProbabilities(fractions, *_crossings(fractions, lower, upper, harm=harm)),
            HarmProbabilities(alternative_fractions, *_crossings(
                alternative_fractions, lower - means, upper - means, harm=harm - means,
            )), harm,
            CrossingProbabilities(fractions, *_crossings(fractions, harm, upper)),
            CrossingProbabilities(alternative_fractions, *_crossings(alternative_fractions, harm - means, upper - means)),
        )
    return WeightedLogrankPower(
        upper, lower,
        CrossingProbabilities(fractions, *_crossings(fractions, lower, upper)),
        CrossingProbabilities(
            alternative_fractions, *_crossings(alternative_fractions, lower - means, upper - means),
        ),
    )


@dataclass(frozen=True)
class BlindedLogrankUpdate:
    """Blinded cumulative counts and recalibrated sequential test."""

    events: NDArray[np.float64]
    updated: NDArray[np.bool_]
    theta: NDArray[np.float64]
    information: NDArray[np.float64]
    operating_characteristics: WeightedLogrankPower

    @property
    def average_hazard_ratio(self):
        return np.exp(-self.theta)

    @property
    def event_fractions(self):
        return self.events / self.events[-1]


def blinded_logrank_update(
    original: WeightedLogrankInformation,
    event_table: Mapping[int, ArrayLike],
    *,
    hazard_ratios: ArrayLike,
    allocation_ratio: float,
    efficacy_timing: ArrayLike | None = None,
    alpha: float = .025,
    spending: str | SpendingFunction = "ldof",
    parameter: float | None = None,
    lower_boundaries: ArrayLike | None = None,
    futility_spending: FutilitySpending | None = None,
    binding: bool = False,
    test_efficacy: bool | ArrayLike = True,
    test_futility: bool | ArrayLike = True,
) -> BlindedLogrankUpdate:
    """Update drift and information from pooled counts as in gs_update_ahr.

    Keys are zero-based looks. Each row gives cumulative counts in the
    same failure-period and stratum order as the prespecified hazard ratios.
    Unreported looks retain the original drift and null information.
    """
    if not isinstance(original, WeightedLogrankInformation):
        raise ValueError("original must be WeightedLogrankInformation")
    if not isinstance(event_table, Mapping) or not event_table:
        raise ValueError("event_table must map at least one look to cumulative counts")
    ratios = np.atleast_1d(_nonnegative_array(hazard_ratios, "hazard_ratios", (0, 1, 2)))
    if np.any(ratios == 0):
        raise ValueError("hazard_ratios must be positive")
    allocation = _scalar(allocation_ratio, "allocation_ratio", positive=True)
    share = (allocation / (1 + allocation)) / (1 + allocation)
    events = original.counts.total_events.astype(float)
    information = original.null_information.astype(float)
    theta = original.theta.astype(float)
    updated = np.zeros(len(events), dtype=bool)
    previous = np.zeros_like(ratios)
    for look in event_table:
        if isinstance(look, bool) or not isinstance(look, Integral) or not 0 <= look < len(events):
            raise ValueError("event_table keys must be zero-based look indices")
    for look in sorted(event_table):
        counts = np.atleast_1d(_nonnegative_array(event_table[look], "counts", (0, 1, 2)))
        if counts.shape != ratios.shape or np.any(counts < previous) or not np.any(counts):
            raise ValueError("cumulative counts must match hazard_ratios, never decrease and have positive totals")
        previous = counts
        events[look] = counts.sum()
        updated[look] = True
        theta[look] = -np.sum(np.log(ratios) * (counts / events[look]))
        information[look] = events[look] * share
    if np.any(np.diff(events) <= 0):
        raise ValueError("updated events must increase across observed and projected looks")
    # Only the drift and null information enter the common-scale test.
    model = replace(original, theta=theta, null_information=information)
    operating = weighted_logrank_power(
        model, information_scale="null", alpha=alpha, spending=spending, parameter=parameter,
        efficacy_timing=efficacy_timing, lower_boundaries=lower_boundaries, binding=binding,
        futility_spending=futility_spending, test_efficacy=test_efficacy, test_futility=test_futility,
    )
    return BlindedLogrankUpdate(events, updated, theta, information, operating)
