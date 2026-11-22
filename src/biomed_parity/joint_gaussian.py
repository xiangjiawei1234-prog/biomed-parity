"""Gaussian longitudinal and piecewise proportional-hazards joint models."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import exprel, logsumexp, roots_hermitenorm

from .joint_prediction import DynamicSurvivalPrediction, JointPredictionDraw, dynamic_survival_prediction


@dataclass(frozen=True)
class GaussianJointParameters:
    """Parameters for a current-value shared Gaussian random-effects model."""

    longitudinal_intercept: float
    longitudinal_slope: float
    residual_sd: float
    random_effect_covariance: ArrayLike
    baseline_rates: ArrayLike
    association: float
    longitudinal_coefficients: ArrayLike = ()
    survival_coefficients: ArrayLike = ()


@dataclass(frozen=True)
class GaussianJointLikelihood:
    """Marginal joint and longitudinal-only log likelihoods."""

    log_likelihood: float
    individual: NDArray[np.float64]
    longitudinal: NDArray[np.float64]


@dataclass(frozen=True)
class GaussianJointFit:
    """Joint maximum-likelihood estimates and optimizer diagnostics."""

    parameters: GaussianJointParameters
    baseline_breakpoints: NDArray[np.float64]
    log_likelihood: float
    converged: bool
    iterations: int
    message: str
    covariance: NDArray[np.float64] | None
    parameter_names: tuple[str, ...]

    def predict_survival(
        self,
        measurement_times: ArrayLike,
        measurements: ArrayLike,
        landmark: float,
        horizons: ArrayLike,
        *,
        longitudinal_covariates: ArrayLike = (),
        survival_covariates: ArrayLike = (),
        quadrature_order: int = 48,
    ) -> DynamicSurvivalPrediction:
        """Predict conditional risks for one subject at the fitted parameters."""
        p = self.parameters
        marker = _finite(longitudinal_covariates, "longitudinal_covariates")
        survival = _finite(survival_covariates, "survival_covariates")
        if marker.shape != np.shape(p.longitudinal_coefficients):
            raise ValueError("longitudinal_covariates must match the fitted longitudinal coefficient vector")
        if survival.shape != np.shape(p.survival_coefficients):
            raise ValueError("survival_covariates must match the fitted survival coefficient vector")
        draw = JointPredictionDraw(
            p.longitudinal_intercept + float(np.dot(marker, p.longitudinal_coefficients)),
            p.longitudinal_slope, p.residual_sd, p.random_effect_covariance, p.baseline_rates,
            p.association, float(np.dot(survival, p.survival_coefficients)),
        )
        return dynamic_survival_prediction(
            measurement_times, measurements, landmark, horizons, [draw],
            baseline_breakpoints=self.baseline_breakpoints, quadrature_order=quadrature_order,
        )


def _finite(value, name):
    result = np.asarray(value)
    if result.dtype.kind not in "biuf" or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return result.astype(float, copy=False)


def _design(value, n, name):
    result = np.empty((n, 0)) if value is None else _finite(value, name)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or len(result) != n:
        raise ValueError(f"{name} must contain one finite row per subject")
    return result


def _period_exposure(times, breaks):
    starts = np.r_[0., breaks]
    final = np.minimum(times[:, None], np.r_[breaks, np.inf])
    initial = np.minimum(times[:, None], starts)
    return initial[:, None, :], final[:, None, :]


@dataclass(frozen=True)
class _JointData:
    time: NDArray[np.float64]
    marker: NDArray[np.float64]
    observed: NDArray[np.bool_]
    exit_time: NDArray[np.float64]
    event: NDArray[np.bool_]
    entry: NDArray[np.float64]
    breaks: NDArray[np.float64]
    event_period: NDArray[np.intp]
    exposure: tuple[NDArray[np.float64], NDArray[np.float64]]
    entry_exposure: tuple[NDArray[np.float64], NDArray[np.float64]] | None
    longitudinal_design: NDArray[np.float64]
    survival_design: NDArray[np.float64]

    @classmethod
    def prepare(cls, times, markers, exit_time, event, entry, breaks, longitudinal, survival):
        exit_time = _finite(exit_time, "exit_time")
        events = _finite(event, "event")
        if exit_time.ndim != 1 or not len(exit_time) or events.shape != exit_time.shape:
            raise ValueError("exit_time and event must have one value per subject")
        if np.any((events != 0) & (events != 1)):
            raise ValueError("event must contain 0 for right censoring or 1 for an observed event")
        n = len(exit_time)
        if entry is None:
            entry = np.zeros(n)
        else:
            entry = _finite(entry, "entry")
        if entry.shape != (n,) or np.any(entry < 0) or np.any(exit_time < entry):
            raise ValueError("entry and exit_time must be aligned nonnegative times in chronological order")
        breaks = _finite(breaks, "baseline_breakpoints")
        if breaks.ndim != 1 or np.any(breaks <= 0) or np.any(np.diff(breaks) <= 0):
            raise ValueError("baseline_breakpoints must be a vector of increasing positive times")
        times = tuple(_finite(row, "measurement times") for row in times)
        markers = tuple(_finite(row, "measurements") for row in markers)
        if len(times) != n or len(markers) != n:
            raise ValueError("times and measurements must provide one vector per subject")
        for upper, time, marker in zip(exit_time, times, markers, strict=True):
            if time.ndim != 1 or marker.shape != time.shape or np.any((time < 0) | (time > upper)):
                raise ValueError("measurement times must be aligned with measurements and fall before exit")
        width = max(map(len, times))
        time = np.zeros((n, width))
        marker = np.zeros_like(time)
        observed = np.zeros(time.shape, dtype=bool)
        for i, (u, y) in enumerate(zip(times, markers, strict=True)):
            time[i, :len(u)] = u
            marker[i, :len(u)] = y
            observed[i, :len(u)] = True
        return cls(
            time, marker, observed, exit_time, events.astype(bool), entry, breaks,
            np.searchsorted(breaks, exit_time, side="right"), _period_exposure(exit_time, breaks),
            _period_exposure(entry, breaks) if np.any(entry) else None,
            _design(longitudinal, n, "longitudinal_design"), _design(survival, n, "survival_design"),
        )


@lru_cache(maxsize=32)
def _normal_rule(order, dimension):
    base, weights = roots_hermitenorm(order)
    with np.errstate(divide="ignore"):
        logweights = np.log(weights) - 0.5 * np.log(2 * np.pi)
    if dimension == 1:
        return base[:, None], logweights
    return np.column_stack((np.repeat(base, order), np.tile(base, order))), np.add.outer(
        logweights, logweights
    ).ravel()


def _quadrature_order(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError("quadrature_order must be a positive integer")
    return int(value)


def _cumulative_hazard(intercept, slope, exposure, log_rates):
    start, stop = exposure
    duration = stop - start
    change = slope[..., None] * duration
    maximum = np.where(slope[..., None] >= 0, stop, start)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        log_integral = (np.log(duration) + intercept[..., None] + slope[..., None] * maximum
                        + np.log(exprel(-np.abs(change))) + log_rates)
        log_integral = np.where((duration == 0) | np.isneginf(log_rates), -np.inf, log_integral)
        return np.exp(logsumexp(log_integral, axis=-1))


def _survival_predictors(intercept, slope, offset, association, random):
    random_slope = 0 if random.shape[-1] == 1 else random[..., 1]
    return offset[:, None] + association * (intercept[:, None] + random[..., 0]), (
        association * (slope + random_slope)
    )


def _evaluate(data, effects, slope, sigma, root, rates, association, offsets, node, logweights):
    design = np.ones((*data.time.shape, root.shape[0]))
    if root.shape[0] == 2:
        design[..., 1] = data.time
    design *= data.observed[..., None]
    scaled_design = np.einsum("nmd,dk->nmk", design, root) / sigma
    residual = ((data.marker - effects[:, None] - slope * data.time) * data.observed) / sigma
    precision = np.eye(root.shape[0]) + np.einsum("nmd,nmk->ndk", scaled_design, scaled_design)
    information = np.einsum("nmd,nm->nd", scaled_design, residual)
    cholesky = np.linalg.cholesky(precision)
    center = np.linalg.solve(precision, information[..., None])[..., 0]
    standardized_residual = residual - np.einsum("nmd,nd->nm", scaled_design, center)
    longitudinal = -0.5 * (
        data.observed.sum(axis=1) * (np.log(2 * np.pi) + 2 * np.log(sigma))
        + 2 * np.log(np.diagonal(cholesky, axis1=-2, axis2=-1)).sum(axis=1)
        + np.einsum("nm,nm->n", standardized_residual, standardized_residual)
        + np.einsum("nd,nd->n", center, center)
    )
    draws = np.linalg.solve(cholesky.swapaxes(-1, -2), np.broadcast_to(node.T, (len(center), *node.T.shape)))
    random = np.einsum("nqd,kd->nqk", center[:, None, :] + draws.swapaxes(-1, -2), root)
    intercept, change = _survival_predictors(effects, slope, offsets, association, random)
    with np.errstate(divide="ignore"):
        log_rates = np.log(rates)
    cumulative = _cumulative_hazard(intercept, change, data.exposure, log_rates)
    log_hazard = intercept + change * data.exit_time[:, None] + log_rates[data.event_period, None]
    conditional = logsumexp(logweights + np.where(data.event[:, None], log_hazard, 0.) - cumulative, axis=1)
    individual = longitudinal + conditional
    if data.entry_exposure is not None:
        prior = np.einsum("qd,kd->qk", node, root)[None, :, :]
        intercept, change = _survival_predictors(effects, slope, offsets, association, prior)
        cumulative_entry = _cumulative_hazard(intercept, change, data.entry_exposure, log_rates)
        individual -= logsumexp(logweights - cumulative_entry, axis=1)
    return GaussianJointLikelihood(float(individual.sum()), individual, longitudinal)


def _parameter_components(parameters, data):
    individual = _finite([
        parameters.longitudinal_intercept, parameters.longitudinal_slope,
        parameters.residual_sd, parameters.association,
    ], "scalar model parameters")
    if individual.shape != (4,) or individual[2] <= 0:
        raise ValueError("model parameters must be scalars and residual_sd must be positive")
    covariance = _finite(parameters.random_effect_covariance, "random_effect_covariance")
    if covariance.shape not in ((1, 1), (2, 2)) or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0):
        raise ValueError("random_effect_covariance must be a symmetric 1×1 or 2×2 matrix")
    covariance = (covariance + covariance.T) / 2
    rates = _finite(parameters.baseline_rates, "baseline_rates")
    if rates.shape != (len(data.breaks) + 1,) or np.any(rates < 0):
        raise ValueError("baseline_rates must contain one nonnegative rate per period")
    longitudinal = _finite(parameters.longitudinal_coefficients, "longitudinal_coefficients")
    survival = _finite(parameters.survival_coefficients, "survival_coefficients")
    if longitudinal.shape != (data.longitudinal_design.shape[1],) or survival.shape != (data.survival_design.shape[1],):
        raise ValueError("the coefficient vectors must match their respective designs")
    return individual, covariance, rates, longitudinal, survival


def gaussian_joint_log_likelihood(
    times,
    measurements,
    exit_time: ArrayLike,
    event: ArrayLike,
    parameters: GaussianJointParameters,
    *,
    baseline_breakpoints: ArrayLike = (),
    entry: ArrayLike | None = None,
    longitudinal_design: ArrayLike | None = None,
    survival_design: ArrayLike | None = None,
    quadrature_order: int = 15,
) -> GaussianJointLikelihood:
    """Evaluate the marginal likelihood of shared Gaussian trajectories and failure times.

    Each subject has one vector of visit times and Gaussian measurements.
    Fixed marker covariates act on its intercept. A 1×1 or 2×2 covariance
    gives a random intercept or a jointly normal intercept and slope.
    The survival model has a piecewise baseline and current-marker effect.
    """
    data = _JointData.prepare(times, measurements, exit_time, event, entry, baseline_breakpoints,
                              longitudinal_design, survival_design)
    scalars, covariance, rates, longitudinal, survival = _parameter_components(parameters, data)
    intercept, slope, sigma, association = scalars
    try:
        root = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        if values[0] < -1e-12 * max(values[-1], 0):
            raise ValueError("random_effect_covariance must be positive semidefinite") from None
        root = vectors * np.sqrt(np.maximum(values, 0))
    effects = intercept + np.einsum("np,p->n", data.longitudinal_design, longitudinal)
    offsets = np.einsum("np,p->n", data.survival_design, survival)
    nodes, weights = _normal_rule(_quadrature_order(quadrature_order), root.shape[0])
    return _evaluate(data, effects, slope, sigma, root, rates, association, offsets, nodes, weights)


def _initial_model(data, random_slope, event_counts, exposure):
    subject, visit = np.nonzero(data.observed)
    times = data.time[subject, visit]
    responses = data.marker[subject, visit]
    design = np.column_stack((np.ones(len(times)), times, data.longitudinal_design[subject]))
    fixed, _, rank, _ = np.linalg.lstsq(design, responses, rcond=None)
    if rank != design.shape[1] or len(times) <= rank:
        raise ValueError("the longitudinal fixed effects require a full-rank design and residual observations")
    if data.survival_design.shape[1]:
        survival_with_intercept = np.column_stack((np.ones(len(data.exit_time)), data.survival_design))
        if np.linalg.matrix_rank(survival_with_intercept) != survival_with_intercept.shape[1]:
            raise ValueError("survival_design must have full rank without an intercept")
    marker_scale = np.sqrt(np.mean((responses - np.einsum("np,p->n", design, fixed)) ** 2))
    marker_scale = max(marker_scale, 1e-6 * max(float(np.std(responses)), 1.))
    standard_deviations = [marker_scale / np.sqrt(2)]
    if random_slope:
        standard_deviations.append(marker_scale / (2 * np.ptp(times)))
    rates = np.divide(event_counts, exposure, out=np.zeros_like(exposure), where=exposure > 0)
    return GaussianJointParameters(
        fixed[0], fixed[1], marker_scale / np.sqrt(2),
        np.diag(np.square(standard_deviations)), rates, 0., fixed[2:],
        np.zeros(data.survival_design.shape[1]),
    )


def _joint_covariance(objective, natural_parameters, estimate, total):
    steps = np.finfo(float).eps ** 0.25 * np.maximum(1., np.abs(estimate))
    directions = np.diag(steps)
    at_estimate = objective(estimate)
    information = np.empty((len(steps), len(steps)))
    jacobian = []
    for i, offset in enumerate(directions):
        plus, minus = estimate + offset, estimate - offset
        information[i, i] = (objective(plus) - 2 * at_estimate + objective(minus)) / steps[i]**2
        jacobian.append((natural_parameters(plus) - natural_parameters(minus)) / (2 * steps[i]))
        for j, cross in enumerate(directions[:i]):
            mixed = (objective(plus + cross) - objective(plus - cross)
                     - objective(minus + cross) + objective(minus - cross))
            information[i, j] = information[j, i] = mixed / (4 * steps[i] * steps[j])
    if not np.isfinite(information).all():
        return None
    try:
        transform = np.column_stack(jacobian)
        solved = cho_solve(cho_factor(information), transform.T)
    except np.linalg.LinAlgError:
        return None
    covariance = np.einsum("ik,kj->ij", transform, solved) / total
    return (covariance + covariance.T) / 2


def fit_gaussian_joint(
    times,
    measurements,
    exit_time: ArrayLike,
    event: ArrayLike,
    *,
    baseline_breakpoints: ArrayLike = (),
    entry: ArrayLike | None = None,
    longitudinal_design: ArrayLike | None = None,
    survival_design: ArrayLike | None = None,
    random_slope: bool = False,
    initial: GaussianJointParameters | None = None,
    quadrature_order: int = 15,
    max_iterations: int = 300,
    tolerance: float = 1e-7,
    compute_covariance: bool = True,
) -> GaussianJointFit:
    """Fit a shared current-value Gaussian joint model by maximum likelihood.

    The time origin is zero, and an event at a breakpoint belongs to the
    period starting there. The joint density is conditioned on survival to
    each entry time. Periods with neither events nor pre-entry exposure have
    a fitted rate of zero.
    Increase the quadrature order to check the accuracy of the fitted integral.
    Covariance is on the natural parameter scale in `parameter_names` order.
    """
    if not isinstance(random_slope, (bool, np.bool_)):
        raise ValueError("random_slope must be boolean")
    if not isinstance(compute_covariance, (bool, np.bool_)):
        raise ValueError("compute_covariance must be boolean")
    if not isinstance(max_iterations, Integral) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    data = _JointData.prepare(times, measurements, exit_time, event, entry, baseline_breakpoints,
                              longitudinal_design, survival_design)
    event_counts = np.bincount(data.event_period[data.event], minlength=len(data.breaks) + 1)
    active = event_counts > 0
    if not np.any(active):
        raise ValueError("fitting requires at least one observed event")
    entry_exposure = data.entry_exposure
    duration = data.exposure[1] - data.exposure[0]
    selection = np.zeros_like(active)
    if entry_exposure is not None:
        before_entry = entry_exposure[1] - entry_exposure[0]
        selection = ~active & (before_entry.sum(axis=(0, 1)) > 0)
        duration -= before_entry
    exposure = duration.sum(axis=(0, 1))
    if np.any(exposure[active] <= 0):
        raise ValueError("event-containing baseline periods require positive time at risk")
    starting = _initial_model(data, random_slope, event_counts, exposure)
    scalars, covariance, rates, longitudinal, survival = _parameter_components(
        starting if initial is None else initial, data
    )
    dimension = 2 if random_slope else 1
    if covariance.shape != (dimension, dimension) or np.any(rates[active] <= 0):
        raise ValueError("initial covariance must match random_slope and event periods need positive rates")
    try:
        lower = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        raise ValueError("initial random_effect_covariance must be positive definite") from None
    nodes, weights = _normal_rule(_quadrature_order(quadrature_order), dimension)
    n_longitudinal = len(longitudinal)
    n_survival = len(survival)
    covariance_tail = [lower[1, 0], np.log(lower[1, 1])] if random_slope else []
    selection_start = rates[selection]
    if initial is None and np.any(selection):
        selection_start = np.full(selection_start.shape, event_counts.sum() / exposure.sum())
    initial_vector = np.r_[scalars[:2], longitudinal, survival, scalars[3], np.log(scalars[2]),
                          np.log(lower[0, 0]), covariance_tail, np.log(rates[active]), selection_start]
    fixed_end = 2 + n_longitudinal + n_survival
    covariance_end = fixed_end + 2 + (3 if random_slope else 1)
    event_rates_end = covariance_end + int(active.sum())

    def unpack(vector):
        intercept, slope = vector[:2]
        fixed_marker = vector[2:2 + n_longitudinal]
        fixed_survival = vector[2 + n_longitudinal:fixed_end]
        association = vector[fixed_end]
        sigma, first_sd = np.exp(vector[fixed_end + 1:fixed_end + 3])
        if random_slope:
            cross, log_second = vector[fixed_end + 3:covariance_end]
            root = np.array([[first_sd, 0.], [cross, np.exp(log_second)]])
        else:
            root = np.array([[first_sd]])
        baseline = np.zeros_like(rates)
        baseline[active] = np.exp(vector[covariance_end:event_rates_end])
        baseline[selection] = vector[event_rates_end:]
        return intercept, slope, fixed_marker, fixed_survival, association, sigma, root, baseline

    def objective(vector):
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            intercept, slope, fixed_marker, fixed_survival, association, sigma, root, baseline = unpack(vector)
            if sigma <= 0 or not np.isfinite(sigma) or not np.isfinite(root).all():
                return np.inf
            effects = intercept + np.einsum("np,p->n", data.longitudinal_design, fixed_marker)
            offsets = np.einsum("np,p->n", data.survival_design, fixed_survival)
            try:
                likelihood = _evaluate(data, effects, slope, sigma, root, baseline, association, offsets, nodes, weights)
            except np.linalg.LinAlgError:
                return np.inf
        value = -likelihood.log_likelihood / len(data.event)
        return value if np.isfinite(value) else np.inf

    if not np.isfinite(objective(initial_vector)):
        raise ValueError("initial parameters must give a finite joint log likelihood")
    if np.any(selection):
        bounds = [(None, None)] * event_rates_end + [(0., None)] * int(selection.sum())
        result = minimize(objective, initial_vector, method="L-BFGS-B", jac="3-point", bounds=bounds,
                          options={"maxiter": max_iterations, "gtol": tolerance, "ftol": 1e-14})
    else:
        result = minimize(objective, initial_vector, method="BFGS", jac="3-point",
                          options={"maxiter": max_iterations, "gtol": tolerance})
    intercept, slope, fixed_marker, fixed_survival, association, sigma, root, baseline = unpack(result.x)
    random_covariance = np.einsum("ij,kj->ik", root, root)
    fitted = GaussianJointParameters(intercept, slope, sigma, random_covariance, baseline, association,
                                    fixed_marker, fixed_survival)
    lower_indices = np.tril_indices(dimension)

    def natural_parameters(vector):
        mu, change, marker, survival, value, sd, factor, hazard = unpack(vector)
        entries = np.einsum("ij,kj->ik", factor, factor)[lower_indices]
        return np.r_[mu, change, marker, survival, value, sd, entries, hazard]

    names = (
        "longitudinal_intercept", "longitudinal_slope",
        *(f"longitudinal_coefficients[{i}]" for i in range(n_longitudinal)),
        *(f"survival_coefficients[{i}]" for i in range(n_survival)),
        "association", "residual_sd",
        *(f"random_effect_covariance[{i},{j}]" for i, j in zip(*lower_indices, strict=True)),
        *(f"baseline_rates[{i}]" for i in range(len(rates))),
    )
    covariance = None
    if compute_covariance and result.success and np.all(baseline[selection] > np.finfo(float).eps**0.25):
        covariance = _joint_covariance(objective, natural_parameters, result.x, len(data.event))
    return GaussianJointFit(
        fitted, data.breaks, float(-len(data.event) * result.fun), bool(result.success), int(result.nit),
        str(result.message), covariance, names,
    )
