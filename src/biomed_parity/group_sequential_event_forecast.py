"""Conditional event forecasts from an observed survival risk set."""

from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .group_sequential_reassessment import ConditionalPowerRule, Reassessment, _vector
from .group_sequential_survival import SurvivalTrial, _expected_counts, _rate_matrix, _scalar


@dataclass(frozen=True)
class InterimEventForecast:
    """Reset the event clock using observed events and participants still at risk.

    Supply one age since enrollment and an arm flag per participant at the
    cutoff. Optional stratum indices start at zero. The original trial's
    accrual schedule only applies strictly after cutoff.
    """

    trial: SurvivalTrial
    cutoff: float
    observed_events: int
    ages: ArrayLike
    experimental: ArrayLike
    strata: ArrayLike | None = None
    hazard_ratios: ArrayLike | None = None
    _future: SurvivalTrial | None = field(init=False, repr=False)
    _treated: NDArray = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.trial, SurvivalTrial):
            raise ValueError("trial must be a SurvivalTrial")
        _scalar(self.cutoff, "cutoff", positive=False)
        if isinstance(self.observed_events, bool) or not isinstance(self.observed_events, Integral) or self.observed_events < 0:
            raise ValueError("observed_events must be a nonnegative integer")
        ages, flags = np.asarray(self.ages), np.asarray(self.experimental)
        if (ages.ndim != 1 or ages.dtype.kind not in "iuf" or not np.isfinite(ages).all()
                or np.any(ages < 0) or np.any(ages > self.cutoff)):
            raise ValueError("ages must be a finite vector between zero and cutoff")
        if flags.shape != ages.shape or (flags.size and flags.dtype.kind != "b"):
            raise ValueError("experimental must have one boolean per age")
        trial = self.trial
        shape = trial.control_hazards.shape
        if self.strata is None and shape[1] > 1 and ages.size:
            raise ValueError("strata are required for a stratified trial")
        indices = np.zeros(ages.size, dtype=int) if self.strata is None else np.asarray(self.strata)
        if (indices.shape != ages.shape or (indices.size and indices.dtype.kind not in "iu")
                or np.any(indices < 0) or np.any(indices >= shape[1])):
            raise ValueError("strata must contain one valid zero-based index per age")
        ratios = _rate_matrix(trial.hazard_ratio if self.hazard_ratios is None else self.hazard_ratios,
                              "hazard_ratios", *shape)
        with np.errstate(over="ignore"):
            treated = trial.control_hazards * ratios
        if not np.isfinite(treated).all():
            raise ValueError("experimental hazards must be finite")
        for key, value in (("ages", ages.astype(float)), ("experimental", flags.astype(bool)),
                           ("strata", indices.astype(int)), ("hazard_ratios", ratios.copy()), ("_treated", treated)):
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        ends = np.cumsum(trial.accrual_durations)
        remaining = ends > self.cutoff
        future = None
        if remaining.any():
            future = replace(trial, accrual_rates=trial.accrual_rates[remaining],
                             accrual_durations=np.diff(np.r_[self.cutoff, ends[remaining]]))
        object.__setattr__(self, "_future", future)

    def expected_events(self, time: float) -> float:
        """Observed events plus conditional incidence in both cohorts."""
        elapsed = _scalar(time, "time", positive=False) - self.cutoff
        if elapsed < 0:
            raise ValueError("time must be at or after cutoff")
        trial = self.trial
        s, arm = self.strata, self.experimental
        alive = np.ones_like(self.ages)
        total = float(self.observed_events)
        # Start with survival 1 at each attained age, avoiding division by
        # survival since entry, which can underflow in long follow-up.
        start = 0.
        for j, end in enumerate(np.r_[np.cumsum(trial.hazard_durations), np.inf]):
            width = np.maximum(0., np.minimum(elapsed, end - self.ages) - np.maximum(0., start - self.ages))
            hazard = np.where(arm, self._treated[j, s], trial.control_hazards[j, s])
            rate = hazard + np.where(arm, trial.experimental_dropout[j, s], trial.control_dropout[j, s])
            share = np.divide(hazard, rate, out=np.zeros_like(rate), where=rate > 0)
            total += np.sum(alive * share * -np.expm1(-rate * width))
            alive *= np.exp(-rate * width)
            start = end
        if self._future is not None:
            total += _expected_counts(self._future, elapsed, trial.control_hazards, self._treated).total_events
        return float(total)

    def analysis_times(self, targets: ArrayLike, *, max_time: float) -> NDArray:
        """Invert cumulative expected events for strictly increasing targets."""
        targets = _vector(targets, "targets")
        if targets[0] < self.observed_events or np.any(np.diff(targets) <= 0):
            raise ValueError("targets must increase from at least observed_events")
        if self.expected_events(max_time) < targets[-1]:
            raise ValueError("targets exceed projected events at max_time")
        start = self.cutoff
        times = []
        for target in targets:
            start = brentq(lambda t: self.expected_events(t) - target, start, max_time)
            times.append(start)
        return np.asarray(times)

    def reassess(self, rule: ConditionalPowerRule, interim_z: float, *, max_time: float) -> tuple[Reassessment, float]:
        """Return a continuous decision and the projected calendar time for its ceiling."""
        if rule.interim != self.observed_events:
            raise ValueError("rule.interim must equal observed_events in event units")
        decision = rule.reassess(interim_z)
        if decision.total.size != 1:
            raise ValueError("supply a single interim_z")
        if decision.stopped[0]:
            return decision, self.cutoff
        target = np.ceil(decision.total[0])
        return decision, float(self.analysis_times(target, max_time=max_time)[0])
