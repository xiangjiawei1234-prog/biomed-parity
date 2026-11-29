"""Clock-forward probabilities and state occupancy time for spline competing risks."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec

from .population_mortality import PopulationMortality
from .royston_parmar import _as_rp_gamma, _monotone_grid, _real_array, _spline_at, royston_parmar
from .royston_parmar_bootstrap import _coefficient_draws, _replace_coefficients
from .royston_parmar_regression import RoystonParmarFit, _link_terms
from .royston_parmar_standardization import RoystonParmarScenario, _profiles


@dataclass(frozen=True)
class RoystonParmarCompeting:
    """State probabilities and expected time in state since event-free entry."""

    times: NDArray[np.float64]
    states: tuple[str, ...]
    occupancy: NDArray[np.float64]
    time_in_state: NDArray[np.float64]
    individual_occupancy: NDArray[np.float64] | None
    individual_time_in_state: NDArray[np.float64] | None


@dataclass(frozen=True)
class RoystonParmarCompetingBootstrap:
    """Point predictions and inference across aligned coefficient draws."""

    point: RoystonParmarCompeting
    occupancy_draws: NDArray[np.float64]
    time_in_state_draws: NDArray[np.float64]
    occupancy_standard_error: NDArray[np.float64]
    time_in_state_standard_error: NDArray[np.float64]
    occupancy_interval: NDArray[np.float64]
    time_in_state_interval: NDArray[np.float64]
    valid_draws: NDArray[np.bool_]
    coefficient_draws: dict[str, NDArray[np.float64]]


class _CompetingNumericalError(ValueError):
    """A supplied coefficient set cannot form a finite competing-risk curve."""


@dataclass(frozen=True)
class _Cause:
    fit: RoystonParmarFit
    gamma: NDArray[np.float64]

    def validate(self):
        for gamma in np.unique(self.gamma, axis=0):
            try:
                _monotone_grid(gamma, self.fit.knots, self.fit.timescale, require_positive_tail=False)
            except ValueError as error:
                raise _CompetingNumericalError("cause-specific splines must give nonnegative hazards") from error

    def distribution(self, time):
        return royston_parmar(time, self.gamma, knots=self.fit.knots,
                               scale=self.fit.scale, timescale=self.fit.timescale)

    def initial_log_survival(self, entry):
        if entry > 0:
            return self.distribution(entry).log_survival
        knot = self.fit.knots[0] if self.fit.timescale == "log" else 0.
        eta, slope = _spline_at(np.full(len(self.gamma), knot), self.gamma,
                                np.broadcast_to(self.fit.knots, self.gamma.shape))
        if self.fit.timescale == "log":
            eta = np.where(slope > 0, -np.inf, eta)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return _link_terms(eta, self.fit.scale).log_survival


def _population_for_causes(models, profiles, weights, mortality):
    profiles = {} if profiles is None else profiles
    if not isinstance(profiles, Mapping) or set(profiles) - models.keys():
        raise ValueError("profiles must be keyed by fitted cause names")
    encoded = []
    sizes = set()
    for name, fit in models.items():
        scenario = profiles.get(name, RoystonParmarScenario())
        if not isinstance(scenario, RoystonParmarScenario) or scenario.weights is not None or scenario.population_mortality is not None:
            raise ValueError("each cause profile must supply only design or ancillary rows; use shared weights and mortality")
        gamma, _, _, _ = _profiles(fit, scenario)
        encoded.append(_as_rp_gamma(gamma, fit.knots, fit.spline))
        sizes.add(len(gamma))
    if mortality is not None:
        sizes.add(len(mortality))
    if weights is not None:
        weights = _real_array(weights, "weights")
        if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("weights must be a finite nonnegative vector with positive total")
        sizes.add(len(weights))
    varying = sizes - {1}
    if len(varying) > 1:
        raise ValueError("all cause profiles, mortality rows and weights must align")
    count = next(iter(varying), 1)
    if weights is not None and len(weights) != count:
        raise ValueError("weights must contain one entry for each target profile")
    weights = np.ones(count) if weights is None else weights
    keep = weights > 0
    scaled = weights[keep] / weights.max()
    normalized = scaled / scaled.sum()
    causes = tuple(_Cause(fit, np.broadcast_to(gamma, (count, gamma.shape[1]))[keep])
                   for fit, gamma in zip(models.values(), encoded, strict=True))
    if mortality is not None and len(mortality) > 1 and not np.all(keep):
        mortality = mortality.subset(keep)
    return causes, normalized, mortality


def predict_royston_parmar_competing(
    models: Mapping[str, RoystonParmarFit],
    times: ArrayLike,
    *,
    profiles: Mapping[str, RoystonParmarScenario] | None = None,
    weights: ArrayLike | None = None,
    entry: float = 0.,
    population_mortality: PopulationMortality | None = None,
    population_cause: str = "background",
    return_individual: bool = False,
) -> RoystonParmarCompeting:
    """Combine cause-specific spline hazards for a shared event-free cohort.

    Each cause uses its own Royston–Parmar link and encoded design rows.
    A single profile broadcasts across the target population. Expected
    population mortality can be added as a separate absorbing event.
    Times are absolute from the model origin. Results condition on being
    event free at entry and measure time in each state after that entry.
    Individual output includes the positive-weight profiles in input order.
    """
    if not isinstance(models, Mapping) or not models or any(
        not isinstance(name, str) or not name or name == "event_free" or not isinstance(fit, RoystonParmarFit)
        for name, fit in models.items()
    ):
        raise ValueError("models must map distinct cause names to RoystonParmarFit values")
    if not isinstance(entry, Real) or isinstance(entry, (bool, np.bool_)) or not np.isfinite(entry) or entry < 0:
        raise ValueError("entry must be a finite nonnegative time")
    if not isinstance(return_individual, (bool, np.bool_)):
        raise ValueError("return_individual must be boolean")
    time = _real_array(times, "times")
    if time.ndim != 1 or not len(time) or not np.isfinite(time).all() or np.any(time < entry):
        raise ValueError("times must be a nonempty vector of finite times at or after entry")
    states = ("event_free", *models)
    if population_mortality is not None:
        if not isinstance(population_mortality, PopulationMortality):
            raise ValueError("population_mortality must be a PopulationMortality")
        if not isinstance(population_cause, str) or not population_cause or population_cause in states:
            raise ValueError("population_cause must name a distinct absorbing state")
        states += (population_cause,)

    causes, normalized, mortality = _population_for_causes(models, profiles, weights, population_mortality)
    for cause in causes:
        cause.validate()
    boundaries = []
    baseline = [cause.initial_log_survival(entry) for cause in causes]
    with np.errstate(over="ignore", under="ignore"):
        for cause in causes:
            knots = cause.fit.knots
            boundaries.append(np.exp(knots) if cause.fit.timescale == "log" else knots)
    if mortality is not None:
        boundaries.append(mortality.breakpoints)
        baseline.append(-mortality.evaluate(entry).cumulative_hazard)
    log_entry_survival = np.column_stack(np.broadcast_arrays(*baseline))
    if not np.isfinite(log_entry_survival).all():
        raise _CompetingNumericalError("conditional prediction requires representable cumulative risk at entry")
    breaks = np.unique(np.concatenate(boundaries))

    def survival_density(t):
        columns = [cause.distribution(t) for cause in causes]
        log_survival = [column.log_survival for column in columns]
        log_hazard = [column.log_hazard for column in columns]
        if mortality is not None:
            population = mortality.evaluate(t)
            log_survival.append(-population.cumulative_hazard)
            with np.errstate(divide="ignore"):
                log_hazard.append(np.log(population.hazard))
        after_entry = np.column_stack(np.broadcast_arrays(*log_survival)) - log_entry_survival
        combined = np.minimum(after_entry, 0.).sum(axis=1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            failure = np.exp(combined[:, None] + np.column_stack(np.broadcast_arrays(*log_hazard)))
        failure[np.isneginf(combined)] = 0.
        return np.exp(combined), failure

    def average(rows):
        return rows if return_individual else np.einsum("n,nk->k", normalized, rows)[None, :]

    def integrand(t):
        survival, density = survival_density(t)
        return average(np.column_stack((survival, density, density * (t - entry))))

    moments = np.zeros((len(normalized) if return_individual else 1, 2 * len(states) - 1))
    values, order = np.unique(time, return_inverse=True)
    probabilities, durations = [], []
    start = entry
    for stop in values:
        if stop > start:
            interior = breaks[(breaks > start) & (breaks < stop)]
            increment, _ = quad_vec(integrand, start, stop, points=interior,
                                    epsrel=2e-10, epsabs=1e-11, norm="max")
            if not np.isfinite(increment).all():
                raise _CompetingNumericalError("could not integrate finite competing risks on the requested interval")
            moments += increment
        alive = np.ones(len(normalized)) if stop == entry else survival_density(stop)[0]
        incidence = moments[:, 1:len(states)]
        absorbed_time = np.maximum((stop - entry) * incidence - moments[:, len(states):], 0.)
        probabilities.append(np.column_stack((average(alive[:, None])[:, 0], incidence)))
        durations.append(np.column_stack((moments[:, 0], absorbed_time)))
        start = stop
    probability = np.asarray(probabilities)[order]
    duration = np.asarray(durations)[order]
    if return_individual:
        marginal = np.einsum("n,tnk->tk", normalized, probability)
        marginal_time = np.einsum("n,tnk->tk", normalized, duration)
        return RoystonParmarCompeting(time, states, marginal, marginal_time, probability, duration)
    return RoystonParmarCompeting(time, states, probability[:, 0], duration[:, 0], None, None)


def bootstrap_royston_parmar_competing(
    models: Mapping[str, RoystonParmarFit],
    times: ArrayLike,
    *,
    profiles: Mapping[str, RoystonParmarScenario] | None = None,
    weights: ArrayLike | None = None,
    entry: float = 0.,
    population_mortality: PopulationMortality | None = None,
    population_cause: str = "background",
    coefficient_draws: Mapping[str, ArrayLike] | None = None,
    n_resamples: int | None = None,
    seed: int | np.random.Generator | None = None,
    confidence_level: float = 0.95,
) -> RoystonParmarCompetingBootstrap:
    """Compute pointwise percentile intervals for occupancy and time in state.

    The default samples each fitted cause independently from its asymptotic
    normal coefficient distribution. Supply aligned coefficient draws by
    cause to retain external dependence between the parameter estimates.
    Draws without a valid competing risk curve are marked and excluded.
    """
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    options = dict(profiles=profiles, weights=weights, entry=entry,
                   population_mortality=population_mortality, population_cause=population_cause)
    point = predict_royston_parmar_competing(models, times, **options)
    if coefficient_draws is None:
        generator = np.random.default_rng(seed)
        samples = {name: _coefficient_draws(fit, None, n_resamples, generator) for name, fit in models.items()}
    else:
        if not isinstance(coefficient_draws, Mapping) or coefficient_draws.keys() != models.keys():
            raise ValueError("coefficient_draws must map each modeled cause to a draw matrix")
        samples = {
            name: _coefficient_draws(fit, coefficient_draws[name], n_resamples, seed)
            for name, fit in models.items()
        }
    counts = {len(draws) for draws in samples.values()}
    if len(counts) != 1:
        raise ValueError("coefficient draw matrices must have the same number of rows")
    count = counts.pop()
    occupancy = np.full((count, *point.occupancy.shape), np.nan)
    times_in_state = np.full_like(occupancy, np.nan)
    valid = np.zeros(count, dtype=bool)
    for i in range(count):
        simulated = {name: _replace_coefficients(fit, samples[name][i]) for name, fit in models.items()}
        try:
            result = predict_royston_parmar_competing(simulated, point.times, **options)
        except _CompetingNumericalError:
            continue
        occupancy[i] = result.occupancy
        times_in_state[i] = result.time_in_state
        valid[i] = True
    if not np.any(valid):
        raise ValueError("no coefficient draw yielded a valid competing risk curve")

    tail = (1 - confidence_level) / 2

    def summarize(draws):
        complete = draws[valid]
        bounds = np.moveaxis(np.quantile(complete, (tail, 1 - tail), axis=0), 0, -1)
        deviation = complete.std(axis=0, ddof=1) if len(complete) > 1 else np.full(complete.shape[1:], np.nan)
        return deviation, bounds

    occupancy_error, occupancy_bounds = summarize(occupancy)
    stay_error, stay_bounds = summarize(times_in_state)
    return RoystonParmarCompetingBootstrap(
        point, occupancy, times_in_state, occupancy_error, stay_error, occupancy_bounds, stay_bounds, valid, samples,
    )
