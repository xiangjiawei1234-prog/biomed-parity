"""Staged spending under different null and alternative information schedules."""

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .group_sequential import (
    CrossingProbabilities, _bound_vector, _crossings, _design_spending,
    _increment_sd, _information_vector, _next_stage,
)


SpendingFunction = Callable[[float, NDArray[np.float64], float | None], ArrayLike]


@dataclass(frozen=True)
class FutilitySpending:
    """Cumulative lower-tail spending for a specified hypothesis."""

    total: float
    spending: Literal["hsd", "ldof", "ldpocock"] | SpendingFunction = "hsd"
    parameter: float | None = None
    hypothesis: Literal["alternative", "null"] = "alternative"
    timing: ArrayLike | None = None


@dataclass(frozen=True)
class HarmSpending:
    """Lower-tail spending for harm monitoring calibrated under the null."""

    total: float
    spending: Literal["hsd", "ldof", "ldpocock"] | SpendingFunction = "hsd"
    parameter: float | None = None
    timing: ArrayLike | None = None


@dataclass(frozen=True)
class HarmProbabilities(CrossingProbabilities):
    """First crossings with the combined lower tail apportioned to harm and futility."""

    harm: NDArray[np.float64]

    @property
    def futility(self) -> NDArray[np.float64]:
        return np.maximum(self.lower - self.harm, 0.)


def _testing_mask(flags, size, name):
    flags = np.asarray(flags)
    if flags.dtype.kind != "b" or flags.shape not in ((), (size,)):
        raise ValueError(f"{name} must be Boolean or contain one Boolean per analysis")
    return np.broadcast_to(flags, (size,))


def _cumulative_spending(fractions, timing, budget, name, spending, parameter, *, maximum=.5):
    if timing is None:
        timing = fractions
    else:
        timing = np.asarray(timing)
        if (timing.shape != fractions.shape or timing.dtype.kind not in "iuf" or not np.isfinite(timing).all()
                or np.any(np.diff(timing) < 0) or timing[0] < 0 or timing[-1] > 1):
            raise ValueError("spending times must be nondecreasing in [0, 1] with one value per analysis")
        timing = timing.astype(float)
    if callable(spending):
        if not isinstance(budget, Real) or not 0 < budget < maximum:
            raise ValueError(f"{name} must be in (0, {maximum})")
        if parameter is not None and (not isinstance(parameter, Real) or not np.isfinite(parameter)):
            raise ValueError("parameter must be a finite real number")
        cumulative = np.asarray(spending(float(budget), timing.copy(), parameter))
        if (cumulative.shape != timing.shape or cumulative.dtype.kind not in "iuf"
                or not np.isfinite(cumulative).all() or np.any(np.diff(cumulative) < 0)
                or cumulative[0] < 0 or cumulative[-1] > budget):
            raise ValueError("a custom spending function must return nondecreasing cumulative spend within the budget")
    else:
        cumulative = _design_spending(timing, budget, name, spending, parameter, force_total=timing[-1] == 1,
                                       maximum=maximum)
    return cumulative


def _spending_increments(fractions, timing, testing, budget, name, spending, parameter):
    cumulative = _cumulative_spending(fractions, timing, budget, name, spending, parameter)
    step = np.zeros_like(fractions)
    step[testing] = np.diff(cumulative[testing], prepend=0)
    return step


def _continue(stage, lower, upper, now, later):
    continuation = max(0., stage.mass.sum() - stage.tail(lower, upper=False) - stage.tail(upper, upper=True))
    return stage.restrict(lower, upper, _increment_sd(now, later), continuation)


def _spending_boundaries(
    null, alternative, drift, fixed_upper, fixed_lower, *,
    alpha, spending, parameter, binding, efficacy_timing, futility, test_efficacy, test_futility,
):
    size = len(null)
    test_efficacy = _testing_mask(test_efficacy, size, "test_efficacy")
    test_futility = _testing_mask(test_futility, size, "test_futility")
    if fixed_upper is None:
        alpha_step = _spending_increments(null, efficacy_timing, test_efficacy, alpha, "alpha", spending, parameter)
        upper = np.full(size, np.inf)
        active_upper = alpha_step > 0
    else:
        if efficacy_timing is not None:
            raise ValueError("efficacy_timing requires a spending-based upper boundary")
        upper = np.where(test_efficacy, fixed_upper, np.inf)
        active_upper = ~np.isposinf(upper)
    if futility is None:
        lower = np.full(size, -np.inf) if fixed_lower is None else np.where(test_futility, fixed_lower, -np.inf)
        active_lower = ~np.isneginf(lower)
    else:
        if not isinstance(futility, FutilitySpending) or futility.hypothesis not in ("alternative", "null"):
            raise ValueError("futility_spending must specify a valid FutilitySpending hypothesis")
        if fixed_lower is not None:
            raise ValueError("futility_spending and lower_boundaries are mutually exclusive")
        under_alternative = futility.hypothesis == "alternative"
        lower_time = alternative if under_alternative else null
        lower_mean = drift if under_alternative else np.zeros_like(null)
        beta_step = _spending_increments(lower_time, futility.timing, test_futility, futility.total, "futility total",
                                         futility.spending, futility.parameter)
        lower = np.full(size, -np.inf)
        active_lower = beta_step > 0
    active = np.flatnonzero(active_upper | active_lower)
    un = ln = np.zeros(1)
    um = lm = np.ones(1)
    last = None
    for position, i in enumerate(active):
        u = _next_stage(null[i], 0. if last is None else null[last], un, um)
        if fixed_upper is None:
            upper[i] = u.quantile(alpha_step[i], upper=True)
        if futility is None:
            if lower[i] > upper[i]:
                raise ValueError("lower boundaries must not exceed upper boundaries")
        else:
            l = _next_stage(lower_time[i], 0. if last is None else lower_time[last], ln, lm)
            proposed = l.quantile(beta_step[i], upper=False) + lower_mean[i]
            lower[i] = min(proposed, upper[i])
        if position + 1 < len(active):
            j = active[position + 1]
            un, um = _continue(u, lower[i] if binding else -np.inf, upper[i], null[i], null[j])
            if futility is not None:
                ln, lm = _continue(l, lower[i] - lower_mean[i], upper[i] - lower_mean[i], lower_time[i], lower_time[j])
        last = i
    return upper, lower


def _harm_boundaries(null, upper, lower, fixed_harm, plan, test_harm):
    testing = _testing_mask(test_harm, len(null), "test_harm")
    if plan is not None and fixed_harm is not None:
        raise ValueError("harm_spending and harm_boundaries are mutually exclusive")
    if plan is None:
        harm = _bound_vector(fixed_harm, len(null), "harm_boundaries")
        return np.minimum(np.where(testing, harm, -np.inf), lower)
    if not isinstance(plan, HarmSpending):
        raise ValueError("harm_spending must be a HarmSpending")
    step = _spending_increments(null, plan.timing, testing, plan.total, "harm total", plan.spending, plan.parameter)
    harm = np.full(len(null), -np.inf)
    active = np.flatnonzero((step > 0) | ~np.isposinf(upper))
    nodes, mass = np.zeros(1), np.ones(1)
    previous = 0.
    for position, i in enumerate(active):
        stage = _next_stage(null[i], previous, nodes, mass)
        harm[i] = min(stage.quantile(step[i], upper=False), lower[i])
        if position + 1 < len(active):
            nodes, mass = _continue(stage, harm[i], upper[i], null[i], null[active[position + 1]])
            previous = null[i]
    return harm


def normal_harm_probabilities(
    information_fractions: ArrayLike,
    efficacy_boundaries: ArrayLike,
    futility_boundaries: ArrayLike,
    harm_boundaries: ArrayLike,
    *,
    effect: float = 0.,
    test_futility: bool | ArrayLike = True,
    test_harm: bool | ArrayLike = True,
) -> HarmProbabilities:
    """Split first stops for normal Z statistics into efficacy, futility, and harm.

    Efficacy is the upper tail. If a Z statistic crosses both lower
    thresholds, count it in harm. A missing lower stop at a look can be
    represented by a negative infinite boundary or a False testing flag.
    """
    info = _information_vector(information_fractions)
    size = len(info)
    upper = _bound_vector(efficacy_boundaries, size, "efficacy_boundaries")
    futility = _bound_vector(futility_boundaries, size, "futility_boundaries")
    harm = _bound_vector(harm_boundaries, size, "harm_boundaries")
    futility = np.where(_testing_mask(test_futility, size, "test_futility"), futility, -np.inf)
    harm = np.where(_testing_mask(test_harm, size, "test_harm"), harm, -np.inf)
    lower = np.maximum(futility, harm)
    if np.any(lower > upper):
        raise ValueError("lower boundaries must not exceed efficacy boundaries")
    if not isinstance(effect, Real) or not np.isfinite(effect):
        raise ValueError("effect must be a finite real number")
    drift = effect * np.sqrt(info)
    return HarmProbabilities(info, *_crossings(info, lower - drift, upper - drift, harm=harm - drift))
