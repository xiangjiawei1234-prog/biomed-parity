"""Linear, raking, and logit calibration of survey weights against known totals."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit

from ._survival_inputs import _encode_labels
from ._survey_taylor import _survey_covariance
from .survey_replicates import SurveyReplicateDesign


@dataclass(frozen=True)
class SurveyCalibrationResult:
    """Calibrated weights and benchmark agreement in the supplied column order."""

    weights: NDArray[np.float64]
    multipliers: NDArray[np.float64]
    control_totals: NDArray[np.float64]
    residuals: NDArray[np.float64]
    relative_errors: NDArray[np.float64]
    rank: int
    iterations: int
    converged: bool


@dataclass(frozen=True)
class SurveyCalibratedTotal:
    """Calibrated totals with one-stage Taylor covariance."""

    estimate: NDArray[np.float64]
    covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    design_df: int
    calibration: SurveyCalibrationResult


def _numeric(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array.astype(float)


def _calibration_inputs(weights, variables, population, variance, epsilon):
    weights = _numeric(weights, "weights")
    if weights.ndim != 1 or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("weights must be a nonnegative vector with at least one positive value")
    matrix = _numeric(variables, "variables")
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[0] != weights.size or matrix.shape[1] == 0:
        raise ValueError("variables must have one row per weight and at least one control column")
    population = np.atleast_1d(_numeric(population, "population"))
    if population.shape != (matrix.shape[1],):
        raise ValueError("population must have one total per control column")
    limits = _numeric(epsilon, "epsilon")
    if limits.shape not in ((), (1,), population.shape) or np.any(limits <= 0):
        raise ValueError("epsilon must be positive, with one value or one value per control")
    limits = np.broadcast_to(limits, population.shape)

    sigma2 = np.ones(weights.size)
    if variance is not None:
        sigma2 = np.atleast_1d(_numeric(variance, "variance"))
        if sigma2.shape != weights.shape:
            if sigma2.shape != population.shape:
                raise ValueError("variance must have one value per row or one coefficient per control")
            sigma2 = matrix @ sigma2
        if np.any(sigma2 <= 0) or not np.isfinite(sigma2).all():
            raise ValueError("variance must give a strictly positive finite value for each row")
    return weights, matrix, population, sigma2, limits


def _calibration_basis(weights, matrix, sigma2):
    positive = weights > 0
    supported = matrix[positive]
    # Scaling columns before factorization avoids dependence on units of measurement.
    scales = np.max(np.abs(supported), axis=0)
    scales = np.where(scales > 0, scales, 1)
    standardized = matrix / scales
    weighted = standardized[positive] * np.sqrt(weights[positive] / sigma2[positive])[:, None]
    _, singular_values, vectors = np.linalg.svd(weighted, full_matrices=False)
    cutoff = np.finfo(float).eps * max(weighted.shape) * singular_values[0]
    keep = singular_values > cutoff
    return standardized, scales, singular_values[keep], vectors[keep]


def _calibration_bounds(bounds, size, calfun, *, weights=None):
    if bounds is None:
        if calfun == "logit":
            raise ValueError("logit calibration requires finite bounds with lower < 1 < upper")
        return None
    try:
        lower, upper = (np.asarray(side) for side in bounds)
    except (TypeError, ValueError) as error:
        raise ValueError("bounds must contain lower and upper limits") from error
    for side in (lower, upper):
        if side.shape not in ((), (1,), (size,)) or side.dtype.kind not in "buif" or np.isnan(side).any():
            raise ValueError("each bound must be a number or have one value per weight")
    lower, upper = (np.broadcast_to(side.astype(float), (size,)) for side in (lower, upper))
    if np.isposinf(lower).any() or np.isneginf(upper).any() or np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds and must admit finite multipliers")
    if weights is not None:
        positive = weights > 0
        inactive = (0., 2.) if calfun == "logit" else (-np.inf, np.inf)
        with np.errstate(over="ignore"):
            lower, upper = (
                np.divide(side, weights, out=np.full(size, value), where=positive)
                for side, value in zip((lower, upper), inactive, strict=True)
            )
        if calfun == "raking":
            if np.any(upper[positive] < 0):
                raise ValueError("absolute raking bounds must admit nonnegative weights")
            lower[positive] = np.maximum(lower[positive], 0.)
        if np.isposinf(lower).any() or np.isneginf(upper).any():
            raise ValueError("absolute bounds require representable calibration multipliers")
    if calfun == "logit" and (
        not (np.isfinite(lower).all() and np.isfinite(upper).all()) or np.any((lower >= 1) | (upper <= 1))
    ):
        if weights is not None:
            raise ValueError("absolute logit bounds must strictly bracket each positive input weight")
        raise ValueError("logit calibration requires finite bounds with lower < 1 < upper")
    if np.isneginf(lower).all() and np.isposinf(upper).all():
        return None
    return lower, upper


def _initial_weight_scale(weights, matrix, population, scales):
    sample = matrix.T @ weights
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = population / (sample * scales)
    # survey rescales very small base weights before generalized raking.
    return ratios.mean() if np.isfinite(ratios).all() and np.all(ratios > 20) else 1.0


def _raking(weights, matrix, basis, population, scales, sigma2, limits, maxit):
    initial_scale = _initial_weight_scale(weights, matrix, population, scales)
    base = weights * initial_scale
    reduced = matrix @ basis.T
    total = population / scales
    relative_scale = scales / (1 + np.abs(population))
    target = basis @ total
    coefficients = np.zeros(basis.shape[0])
    multipliers = np.ones(weights.size)
    residual = total - matrix.T @ base
    if np.all(np.abs(residual) * relative_scale < limits):
        return multipliers * initial_scale, 0

    for iteration in range(1, maxit + 1):
        calibrated = base * multipliers
        gradient = target - reduced.T @ calibrated
        weighted = reduced * np.sqrt(calibrated / sigma2)[:, None]
        jacobian = weighted.T @ weighted
        step = np.linalg.lstsq(jacobian, gradient, rcond=256 * np.finfo(float).eps)[0]
        error = np.linalg.norm(residual * relative_scale)

        # Damping keeps exponentials finite and reduces population-total error.
        for _ in range(40):
            candidate = coefficients + step
            with np.errstate(over="ignore", invalid="ignore"):
                proposed = np.exp((reduced @ candidate) / sigma2)
                candidate_residual = total - matrix.T @ (base * proposed)
                candidate_error = np.linalg.norm(candidate_residual * relative_scale)
            if np.isfinite(candidate_error) and candidate_error < error:
                coefficients, multipliers, residual = candidate, proposed, candidate_residual
                break
            step *= 0.5
        else:
            break
        if np.all(np.abs(residual) * relative_scale < limits):
            break
    return multipliers * initial_scale, iteration


def _bounded_distance(eta, bounds, calfun):
    lower, upper = bounds
    if calfun == "logit":
        span = upper - lower
        slope = span / ((upper - 1) * (1 - lower))
        log_odds = slope * eta + np.log(1 - lower) - np.log(upper - 1)
        probability = expit(log_odds)
        return lower + span * probability, span * slope * probability * expit(-log_odds)

    active = (eta > lower - 1) & (eta < upper - 1)
    if calfun == "linear":
        return np.clip(1 + eta, lower, upper), active.astype(float)
    # The bounded raking derivative in survey 4.5 uses the same cutoffs as linear calibration.
    with np.errstate(over="ignore"):
        raw = np.exp(eta)
    return np.clip(raw, lower, upper), np.where(active, raw, 0)


def _bounded_calibration(weights, matrix, basis, population, scales, sigma2, limits, maxit, bounds, calfun, *, rescale):
    initial_scale = _initial_weight_scale(weights, matrix, population, scales) if rescale else 1.0
    if initial_scale != 1:
        warnings.warn(f"bounds are applied after rescaling weights by {initial_scale:.3g}", RuntimeWarning, stacklevel=3)
    base = weights * initial_scale
    reduced = matrix @ basis.T
    total = population / scales
    relative_scale = scales / (1 + np.abs(population))
    coefficients = np.zeros(basis.shape[0])
    multipliers, derivative = _bounded_distance(np.zeros(weights.size), bounds, calfun)
    residual = total - matrix.T @ (base * multipliers)
    iteration = 1
    while True:
        jacobian = reduced.T @ (reduced * (base * derivative / sigma2)[:, None])
        step = np.linalg.lstsq(jacobian, basis @ residual, rcond=256 * np.finfo(float).eps)[0]
        candidate = coefficients + step
        multipliers, derivative = _bounded_distance((reduced @ candidate) / sigma2, bounds, calfun)
        while iteration < maxit and not (np.isfinite(multipliers).all() and np.isfinite(derivative).all()):
            iteration += 1
            step *= 0.5
            candidate = coefficients + step
            multipliers, derivative = _bounded_distance((reduced @ candidate) / sigma2, bounds, calfun)
        coefficients = candidate
        residual = total - matrix.T @ (base * multipliers)
        if np.all(np.abs(residual) * relative_scale < limits) or iteration == maxit:
            return multipliers * initial_scale, iteration
        iteration += 1


def _absolute_calibration(weights, matrix, basis, population, scales, sigma2, bounds, multipliers, maxit, calfun):
    positive = weights > 0
    reduced = np.einsum("ni,ki->nk", matrix[positive], basis)
    target = basis @ (population / scales)
    normalizer = max(float(weights.max()), float(np.max(np.abs(target))))
    target = target / normalizer
    base = weights[positive] / normalizer
    variance = sigma2[positive]
    lower, upper = (limit[positive] for limit in bounds)

    if calfun == "logit":
        span = upper - lower
        inverse_slope = (upper - 1) * ((1 - lower) / span)
        origin = np.log(1 - lower) - np.log(upper - 1)
        origin_softplus = np.logaddexp(0., origin)
    elif calfun == "raking":
        with np.errstate(divide="ignore"):
            cut_lower, cut_upper = np.log(lower), np.log(upper)
    else:
        cut_lower, cut_upper = lower - 1, upper - 1

    def distance(predictor):
        if calfun == "logit":
            log_odds = origin + predictor / inverse_slope
            probability = expit(log_odds)
            multiplier = lower + span * probability
            derivative = (span / inverse_slope) * probability * expit(-log_odds)
            primitive = (lower * predictor + span * inverse_slope
                         * (np.logaddexp(0., log_odds) - origin_softplus))
            return multiplier, derivative, primitive

        clipped = np.clip(predictor, cut_lower, cut_upper)
        active = (predictor > cut_lower) & (predictor < cut_upper)
        if calfun == "raking":
            multiplier = np.exp(clipped)
            primitive = multiplier
            derivative = np.where(active, multiplier, 0.)
        else:
            multiplier = 1 + clipped
            primitive = clipped * (1 + 0.5 * clipped)
            derivative = active
        multiplier = np.clip(multiplier, lower, upper)
        extension = np.multiply(multiplier, predictor - clipped,
                                out=np.zeros_like(multiplier), where=multiplier != 0)
        return multiplier, derivative, primitive + extension

    _, _, constant = distance(np.zeros_like(base))

    def evaluate(coef):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            predictor = np.einsum("ni,i->n", reduced, coef) / variance
            adjustment, derivative, primitive = distance(predictor)
            value = np.dot(base * variance, primitive - constant) - np.dot(target, coef)
            gradient = np.einsum("ni,n->i", reduced, base * adjustment) - target
        return value, gradient, derivative, adjustment

    def loss(coef):
        value, gradient, _, _ = evaluate(coef)
        return value, gradient

    # The dual has one variable per independent control, even with many rows.
    # An infeasible benchmark can leave the dual unbounded. Final convergence
    # is checked against the achieved controls after applying the weight limits.
    with np.errstate(over="ignore", invalid="ignore"):
        result = minimize(loss, np.zeros(len(basis)), method="BFGS", jac=True,
                          options={"maxiter": int(maxit), "gtol": 1e-13})
    coef = result.x
    iterations = int(result.nit)
    _, gradient, derivative, adjustment = evaluate(coef)
    for _ in range(min(5, maxit - iterations)):
        error = np.max(np.abs(gradient))
        if error < 1e-14 or not (np.isfinite(gradient).all() and np.isfinite(derivative).all()):
            break
        information = np.einsum("ni,n,nj->ij", reduced, base * derivative / variance, reduced)
        step = np.linalg.lstsq(information, gradient, rcond=256 * np.finfo(float).eps)[0]
        candidate = coef - step
        _, candidate_gradient, candidate_derivative, candidate_adjustment = evaluate(candidate)
        iterations += 1
        if not np.max(np.abs(candidate_gradient)) < error:
            break
        coef, gradient, derivative, adjustment = candidate, candidate_gradient, candidate_derivative, candidate_adjustment
    updated = multipliers.copy()
    if np.isfinite(adjustment).all():
        updated[positive] = np.clip(adjustment, lower, upper)
    return updated, iterations

def calibrate(
    weights: ArrayLike,
    variables: ArrayLike,
    population: ArrayLike,
    *,
    calfun: str = "linear",
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    variance: ArrayLike | None = None,
    epsilon: ArrayLike = 1e-7,
    maxit: int = 50,
    force: bool = False,
    bounds_const: bool = False,
) -> SurveyCalibrationResult:
    """Calibrate existing sample weights using linear, raking, or logit distances.

    Supply one row per observation and one column per known population total.
    Include a column of ones to benchmark the population size. ``variance``
    specifies positive variance factors by row or coefficients evaluated on
    ``variables``. Supply ``bounds=(lower, upper)`` as scalars or per-row
    multiplier limits. With ``bounds_const=True`` these limits apply to the
    final weights, and zero input weights stay zero. Logit calibration
    requires finite bounds strictly bracketing the initial multiplier or
    weight on the selected scale. Iterative distances allow consistent redundant controls.
    A control that is zero in the sample and in the population is redundant.
    Iteration stops when each absolute residual divided by
    ``1 + abs(population)`` is below ``epsilon``. ``force`` returns the last
    iterate with diagnostics if the requested accuracy was not achieved.
    """
    if calfun not in ("linear", "raking", "logit"):
        raise ValueError("calfun must be 'linear', 'raking', or 'logit'")
    if not isinstance(maxit, Integral) or isinstance(maxit, (bool, np.bool_)) or maxit < 1:
        raise ValueError("maxit must be a positive integer")
    if not isinstance(force, (bool, np.bool_)):
        raise ValueError("force must be Boolean")
    if not isinstance(bounds_const, (bool, np.bool_)):
        raise ValueError("bounds_const must be Boolean")
    weights, matrix, population, sigma2, limits = _calibration_inputs(
        weights, variables, population, variance, epsilon,
    )
    bounds = _calibration_bounds(bounds, weights.size, calfun, weights=weights if bounds_const else None)
    informative = np.any(matrix != 0, axis=0) | (population != 0)
    multipliers = np.ones(weights.size)
    if bounds is not None:
        multipliers = np.clip(multipliers, *bounds)
    rank = iterations = 0
    if informative.any():
        controls = population[informative]
        work, scales, singular, basis = _calibration_basis(weights, matrix[:, informative], sigma2)
        rank = singular.size
        if bounds is None and calfun == "linear" and rank != work.shape[1]:
            raise ValueError("linear calibration requires independent control columns with positive-weight support")
        if bounds is None and rank < work.shape[1]:
            normalized = controls / scales
            unsupported = (normalized - basis.T @ (basis @ normalized)) * scales
            if np.any(np.abs(unsupported) / (1 + np.abs(controls)) >= limits[informative]):
                raise ValueError("population controls are inconsistent with the positive-weight sample")

        if bounds is not None and bounds_const and rank:
            multipliers, iterations = _absolute_calibration(
                weights, work, basis, controls, scales, sigma2, bounds, multipliers, maxit, calfun,
            )
        elif bounds is not None:
            multipliers, iterations = _bounded_calibration(
                weights, work, basis, controls, scales, sigma2, limits[informative], maxit, bounds, calfun,
                rescale=not bounds_const,
            )
        elif rank and calfun == "linear":
            discrepancy = controls / scales - work.T @ weights
            coefficients = basis.T @ ((basis @ discrepancy) / singular**2)
            multipliers = 1 + (work @ coefficients) / sigma2
            iterations = 1
        elif rank:
            multipliers, iterations = _raking(
                weights, work, basis, controls, scales, sigma2, limits[informative], maxit,
            )

    calibrated = weights * multipliers
    achieved = matrix.T @ calibrated
    residuals = achieved - population
    relative_errors = np.abs(residuals) / (1 + np.abs(population))
    converged = bool(np.all(relative_errors < limits))
    if not converged:
        message = f"calibration failed to converge (maximum relative control error {relative_errors.max():.6g})"
        if not force:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return SurveyCalibrationResult(calibrated, multipliers, achieved, residuals, relative_errors,
                                   rank, iterations, converged)


def calibrate_replicates(
    design: SurveyReplicateDesign,
    variables: ArrayLike,
    population: ArrayLike,
    *,
    calfun: str = "linear",
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    variance: ArrayLike | None = None,
    epsilon: ArrayLike = 1e-7,
    maxit: int = 50,
    bounds_const: bool = False,
) -> SurveyReplicateDesign:
    """Calibrate the full-sample weights and each replicate to the same totals.

    Absolute limits are applied to the full sample and each replicate's
    nonzero analysis weights. When bounded full-sample calibration succeeds,
    replicates that miss the tolerance emit a numbered warning and return
    their final iterate.
    """
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    settings = dict(calfun=calfun, bounds=bounds, variance=variance, epsilon=epsilon, maxit=maxit,
                    bounds_const=bounds_const)
    sampling = calibrate(design.sampling_weights, variables, population, **settings)
    original = design.analysis_weights
    replicates = np.empty_like(original)
    bounded = _calibration_bounds(
        bounds, original.shape[0], calfun, weights=design.sampling_weights if bounds_const else None,
    ) is not None
    for index, weights in enumerate(original.T):
        try:
            if bounded:
                with warnings.catch_warnings(record=True) as messages:
                    warnings.simplefilter("always", RuntimeWarning)
                    fit = calibrate(weights, variables, population, force=True, **settings)
                for message in messages:
                    warnings.warn(f"replicate {index + 1}: {message.message}", message.category, stacklevel=2)
            else:
                fit = calibrate(weights, variables, population, **settings)
            replicates[:, index] = fit.weights
        except (ValueError, RuntimeError) as error:
            raise type(error)(f"replicate {index + 1}: {error}") from error

    sampling.weights.setflags(write=False)
    replicates.setflags(write=False)
    iterative = calfun != "linear" or bounded
    calibrated = replace(
        design, sampling_weights=sampling.weights, replicate_weights=replicates, combined_weights=True,
        _df_override=design._df_override if iterative else None,
    )
    if iterative:
        # survey retains the original full-design degrees of freedom for iterative calibration.
        # A later domain subset computes its own rank unless the user supplied df.
        calibrated.__dict__["design_df"] = design.design_df
    return calibrated


def calibrated_total(
    values: ArrayLike,
    weights: ArrayLike,
    variables: ArrayLike,
    population: ArrayLike,
    *,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    calfun: str = "linear",
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    variance: ArrayLike | None = None,
    epsilon: ArrayLike = 1e-7,
    maxit: int = 50,
    bounds_const: bool = False,
) -> SurveyCalibratedTotal:
    """Estimate totals and GREG Taylor covariance for a one-stage design.

    Supply PSU labels, sampling strata and finite-population fractions by
    row as appropriate. The default treats each row as its own PSU in one
    stratum, with a negligible first-stage sampling fraction.
    """
    calibration = calibrate(weights, variables, population, calfun=calfun, bounds=bounds, variance=variance,
                            epsilon=epsilon, maxit=maxit, bounds_const=bounds_const)
    weights, controls, _, sigma2, _ = _calibration_inputs(weights, variables, population, variance, epsilon)
    n = weights.size
    data = _numeric(values, "values")
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[0] != n or data.shape[1] == 0:
        raise ValueError("values must have one row per sampled unit and at least one outcome")
    clusters = np.arange(n) if psu is None else _encode_labels(psu, None, n, "psu")[1]
    groups = np.zeros(n, dtype=int) if strata is None else _encode_labels(strata, None, n, "strata")[1]
    fractions = np.zeros(n) if fpc is None else _numeric(fpc, "fpc")
    if fractions.shape != (n,) or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("fpc must contain one sampling fraction in [0, 1] per observation")

    # R projects totals using the original design weights, with an additional
    # variance factor for unbounded linear calibration.
    regression = calfun == "linear" and _calibration_bounds(
        bounds, n, calfun, weights=weights if bounds_const else None,
    ) is None
    projection_weights = np.sqrt(weights / sigma2) if regression else np.sqrt(weights)
    scales = np.max(np.abs(controls[weights > 0]), axis=0)
    scaled_controls = controls / np.where(scales > 0, scales, 1)
    coefficients = np.linalg.lstsq(
        scaled_controls * projection_weights[:, None], data * projection_weights[:, None], rcond=None,
    )[0]
    residuals = data - scaled_controls @ coefficients
    covariance, design_df = _survey_covariance(calibration.weights[:, None] * residuals, groups, clusters, fractions)
    return SurveyCalibratedTotal(calibration.weights @ data, covariance, np.sqrt(np.diag(covariance)),
                                 design_df, calibration)
