"""Population-standardized summaries of a fitted Royston–Parmar model."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

from .population_mortality import PopulationMortality
from .royston_parmar import _as_rp_gamma, _monotone_grid, _real_array, royston_parmar_basis_transform
from .royston_parmar_regression import RoystonParmarFit, _link_terms, _time_basis


IntervalTransform = Literal["none", "log", "loglog", "logit"]


@dataclass(frozen=True)
class RoystonParmarScenario:
    """Encoded rows and optional weights of a standardization population."""

    design: ArrayLike | None = None
    ancillary: Mapping[int, ArrayLike] | None = None
    weights: ArrayLike | None = None
    population_mortality: PopulationMortality | None = None


@dataclass(frozen=True)
class StandardizedCurve:
    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64] | None
    confidence_intervals: NDArray[np.float64] | None


@dataclass(frozen=True)
class StandardizedSurvival:
    """Marginal estimates with shared-fit contrasts between scenarios."""

    evaluation: NDArray[np.float64]
    measure: str
    curves: dict[str, StandardizedCurve]
    contrasts: dict[str, StandardizedCurve]
    reference: str | None


def _profiles(fit, scenario):
    supplied = scenario.ancillary or {}
    if not isinstance(supplied, Mapping) or set(supplied) - set(fit.ancillary_coefficients):
        raise ValueError("ancillary inputs must use fitted gamma indices")
    specifications = [(0, fit.coefficients, scenario.design)]
    specifications.extend((key, fit.ancillary_coefficients[key], supplied.get(key))
                          for key in sorted(fit.ancillary_coefficients))
    sizes = set()
    population = scenario.population_mortality
    if population is not None:
        if not isinstance(population, PopulationMortality):
            raise ValueError("population_mortality must be a PopulationMortality")
        if not fit.relative_survival:
            raise ValueError("population mortality requires a relative survival fit")
        if len(population) != 1:
            sizes.add(len(population))
    designs = {}
    for key, coefficients, value in specifications:
        if value is None:
            continue
        array = _real_array(value, "scenario design")
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[1] != len(coefficients) or not np.isfinite(array).all():
            raise ValueError("scenario design must have one finite column per fitted coefficient")
        designs[key] = array
        sizes.add(len(array))
    if scenario.weights is not None:
        weights = _real_array(scenario.weights, "scenario weights")
        if weights.ndim != 1:
            raise ValueError("scenario weights must be a vector")
        sizes.add(len(weights))
    if len(sizes) > 1 or 0 in sizes:
        raise ValueError("scenario designs, weights, and mortality profiles must have the same nonzero row count")
    count = next(iter(sizes), 1)
    weights = np.ones(count) if scenario.weights is None else weights
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("scenario weights must be finite and nonnegative with positive total")
    keep = weights > 0
    weights = weights[keep] / weights[keep].max()
    weights /= weights.sum()
    if population is not None and len(population) != 1 and not np.all(keep):
        population = population.subset(keep)
    gamma = np.broadcast_to(fit.gamma, (len(weights), len(fit.gamma))).copy()
    terms = {}
    for key, coefficients, _ in specifications:
        matrix = designs.get(key)
        terms[key] = np.zeros((len(weights), len(coefficients))) if matrix is None else matrix[keep]
        gamma[:, key] += terms[key] @ coefficients
    return gamma, terms, weights, population


class _Population:
    def __init__(self, fit, scenario, infer):
        self.gamma, self.designs, self.weights, self.population = _profiles(fit, scenario)
        self.fit = fit
        self.infer = infer
        self.transform = None if fit.spline == "rp" else royston_parmar_basis_transform(fit.knots, source=fit.spline)
        self.parameter_count = len(fit.gamma) + sum(matrix.shape[1] for matrix in self.designs.values())

    def _gradient(self, basis, slopes, predictor, slope):
        primary = predictor.sum() * basis + slope.sum() * slopes
        effects = [
            (predictor @ design) * basis[index] + (slope @ design) * slopes[index]
            for index, design in self.designs.items()
        ]
        return np.concatenate((primary, *effects))

    def _time_terms(self, time):
        basis, slopes = _time_basis(np.array([time]), self.fit.knots, self.fit.timescale, self.transform)
        basis, slopes = basis[0], slopes[0]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            links = _link_terms(self.gamma @ basis, self.fit.scale)
        return basis, slopes, links

    def evaluate(self, time, *, density=False):
        if time == 0:
            zeros = np.zeros(self.parameter_count) if self.infer else np.empty(0)
            hazard = 0.
            if density and self.population is not None:
                hazard = np.dot(self.weights, np.broadcast_to(self.population.evaluate(0.).hazard, self.weights.shape))
            return np.r_[1., zeros], np.r_[hazard, zeros] if density else None
        basis, slopes, links = self._time_terms(time)
        population = None if self.population is None else self.population.evaluate(time)
        population_weights = self.weights if population is None else self.weights * population.survival
        survival_mass = population_weights * np.exp(links.log_survival)
        survival = survival_mass.sum()
        mass = population_weights * np.exp(links.log_density)
        gradient = np.empty(0)
        if self.infer:
            gradient = self._gradient(basis, slopes, -mass, np.zeros_like(mass))
        distribution = np.r_[survival, gradient]
        if not density:
            return distribution, None
        slope = self.gamma @ slopes
        time_scale = time if self.fit.timescale == "log" else 1.
        positive = slope > 0
        with np.errstate(over="ignore"):
            density_mass = (mass * np.maximum(slope, 0)) / time_scale
            combined = density_mass if population is None else density_mass + survival_mass * population.hazard
            if self.infer:
                predictor_score = np.multiply(density_mass, links.density_score,
                                              where=density_mass != 0, out=np.zeros_like(density_mass))
                if population is not None:
                    predictor_score -= mass * population.hazard
                gradient = self._gradient(basis, slopes, predictor_score, (mass * positive) / time_scale)
        return distribution, np.r_[combined.sum(), gradient]

    def curve(self, evaluation, measure):
        if measure == "rmst":
            with np.errstate(over="ignore", under="ignore"):
                boundaries = np.exp(self.fit.knots) if self.fit.timescale == "log" else self.fit.knots
            if self.population is not None:
                boundaries = np.union1d(boundaries, self.population.breakpoints)
            values, order = np.unique(evaluation, return_inverse=True)
            integral = np.zeros(1 + (self.parameter_count if self.infer else 0))
            estimates = []
            start = 0.0
            for stop in values:
                if stop > start:
                    interior = boundaries[(boundaries > start) & (boundaries < stop)]
                    increment, _ = quad_vec(lambda t: self.evaluate(t)[0], start, stop,
                                            epsabs=1e-10, epsrel=2e-9, points=interior)
                    integral = integral + increment
                estimates.append(integral)
                start = stop
            return np.asarray(estimates)[order]
        if measure == "quantile":
            for gamma in _as_rp_gamma(self.gamma, self.fit.knots, self.fit.spline):
                _monotone_grid(gamma, self.fit.knots, self.fit.timescale)
            return np.asarray([self.quantile(q) for q in evaluation])
        estimates = []
        for time in evaluation:
            survival, density = self.evaluate(time, density=measure == "hazard")
            if density is None:
                estimates.append(survival)
            elif survival[0] <= 0:
                estimates.append(np.full_like(survival, np.nan))
            else:
                hazard = density[0] / survival[0]
                estimates.append(np.r_[hazard, (density[1:] - hazard * survival[1:]) / survival[0]])
        return np.asarray(estimates)

    def quantile(self, q):
        upper_tail = q > 0.5
        target = 1 - q if upper_tail else q

        def equation(log_time):
            time = np.exp(log_time)
            _, _, links = self._time_terms(time)
            if self.population is None:
                probability = self.weights @ np.exp(links.log_survival if upper_tail else links.log_cdf)
            else:
                background = self.population.evaluate(time)
                if upper_tail:
                    probability = self.weights @ np.exp(links.log_survival - background.cumulative_hazard)
                else:
                    all_cdf = np.exp(links.log_cdf) - np.exp(links.log_survival) * np.expm1(-background.cumulative_hazard)
                    probability = self.weights @ all_cdf
            return target - probability if upper_tail else probability - target

        lower = np.log(np.nextafter(0., 1.))
        upper = np.log(np.finfo(float).max)
        if equation(lower) >= 0:
            return np.zeros(1 + (self.parameter_count if self.infer else 0))
        if equation(upper) < 0:
            raise ValueError("marginal quantile exceeds the supported time range")
        time = np.exp(brentq(equation, lower, upper, xtol=2e-12))
        if not self.infer:
            return np.array([time])
        survival, density = self.evaluate(time, density=True)
        gradient = survival[1:] / density[0] if density[0] > 0 else np.full_like(survival[1:], np.nan)
        return np.r_[time, gradient]


def _curve_summary(values, gradient, covariance, critical, transform):
    if critical is None:
        return StandardizedCurve(values, None, None)
    variance = np.einsum("ij,jk,ik->i", gradient, covariance, gradient)
    error = np.sqrt(np.maximum(variance, 0))
    if transform == "none":
        delta = critical * error
        return StandardizedCurve(values, error, np.column_stack((values - delta, values + delta)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if transform == "log":
            center, delta = np.log(values), critical * error / values
            bounds = np.exp(np.column_stack((center - delta, center + delta)))
            boundary = values == 0
        elif transform == "loglog":
            log_values = np.log(values)
            center, delta = np.log(-log_values), -critical * error / (values * log_values)
            bounds = np.exp(-np.exp(np.column_stack((center + delta, center - delta))))
            boundary = (values == 0) | (values == 1)
        else:
            center, delta = logit(values), critical * error / (values * (1 - values))
            bounds = expit(np.column_stack((center - delta, center + delta)))
            boundary = (values == 0) | (values == 1)
    boundary &= error == 0
    bounds[boundary] = values[boundary, None]
    return StandardizedCurve(values, error, bounds)


def standardize_royston_parmar(
    fit: RoystonParmarFit,
    evaluation: ArrayLike,
    scenarios: Mapping[str, RoystonParmarScenario] | None = None,
    *,
    measure: Literal["survival", "hazard", "rmst", "quantile"] = "survival",
    contrast: Literal["difference", "ratio"] | None = None,
    reference: str | None = None,
    confidence_level: float | None = None,
    transform: IntervalTransform = "log",
    contrast_transform: IntervalTransform | None = None,
) -> StandardizedSurvival:
    """Average predictions over population rows and compute shared-fit delta intervals.

    A relative survival fit gives net measures. Supply population mortality
    in each scenario to obtain all-cause measures.
    """
    if not isinstance(fit, RoystonParmarFit):
        raise ValueError("fit must be a RoystonParmarFit")
    if measure not in ("survival", "hazard", "rmst", "quantile"):
        raise ValueError("measure must be survival, hazard, rmst, or quantile")
    values = _real_array(evaluation, "evaluation")
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("evaluation must be a nonempty vector of finite nonnegative values")
    if measure == "quantile" and np.any((values <= 0) | (values >= 1)):
        raise ValueError("quantile probabilities must be strictly between 0 and 1")
    scenarios = {"baseline": RoystonParmarScenario()} if scenarios is None else scenarios
    if not isinstance(scenarios, Mapping) or not scenarios or any(
        not isinstance(name, str) or not name or not isinstance(scenario, RoystonParmarScenario)
        for name, scenario in scenarios.items()
    ):
        raise ValueError("scenarios must map nonempty names to RoystonParmarScenario inputs")
    if contrast not in (None, "difference", "ratio"):
        raise ValueError("contrast must be difference or ratio")
    if contrast is not None:
        reference = next(iter(scenarios)) if reference is None else reference
        if reference not in scenarios or len(scenarios) < 2:
            raise ValueError("a contrast requires at least two scenarios and a valid reference")
        if len({scenario.population_mortality is not None for scenario in scenarios.values()}) > 1:
            raise ValueError("a contrast requires consistent net or all-cause measures across scenarios")
    elif reference is not None:
        raise ValueError("reference requires a contrast")
    if contrast_transform is None:
        contrast_transform = "log" if contrast == "ratio" else "none"
    if any(name not in ("none", "log", "loglog", "logit") for name in (transform, contrast_transform)):
        raise ValueError("interval transforms must be none, log, loglog, or logit")
    critical = None
    if confidence_level is not None:
        if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if fit.covariance is None:
            raise ValueError("delta intervals require fitted coefficient covariance")
        critical = norm.isf((1 - confidence_level) / 2)
    estimates = {
        name: _Population(fit, scenario, critical is not None).curve(values, measure)
        for name, scenario in scenarios.items()
    }
    curves = {
        name: _curve_summary(estimate[:, 0], estimate[:, 1:], fit.covariance, critical, transform)
        for name, estimate in estimates.items()
    }
    contrasts = {}
    if reference is not None:
        baseline, baseline_gradient = estimates[reference][:, 0], estimates[reference][:, 1:]
        for name, estimate in estimates.items():
            if name == reference:
                continue
            point, gradient = estimate[:, 0], estimate[:, 1:]
            if contrast == "difference":
                value, slope = point - baseline, gradient - baseline_gradient
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    value = np.where(baseline != 0, point / baseline, np.nan)
                    slope = (gradient - value[:, None] * baseline_gradient) / baseline[:, None]
            contrasts[name] = _curve_summary(value, slope, fit.covariance, critical, contrast_transform)
    return StandardizedSurvival(values, measure, curves, contrasts, reference)
