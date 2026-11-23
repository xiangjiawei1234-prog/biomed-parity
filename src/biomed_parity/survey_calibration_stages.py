"""Calibration factors common to sampling units and benchmarks within stages."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _encode_labels
from .survey_calibration import (
    SurveyCalibrationResult, _calibration_bounds, _calibration_inputs, _numeric, calibrate,
)
from .survey_cox import _survey_covariance
from .survey_replicates import SurveyReplicateDesign


@dataclass(frozen=True)
class SurveyClusterCalibration:
    """Row weights, achieved row margins, and the fitted cluster calibration."""

    weights: NDArray[np.float64]
    multipliers: NDArray[np.float64]
    control_totals: NDArray[np.float64]
    relative_errors: NDArray[np.float64]
    matched: bool
    groups: tuple
    cluster_fit: SurveyCalibrationResult


@dataclass(frozen=True)
class SurveyStageCalibration:
    """Calibrated design weights and local fits on conditional weights."""

    weights: NDArray[np.float64]
    multipliers: NDArray[np.float64]
    prefix_weights: NDArray[np.float64]
    stage: int
    cluster_fits: dict


@dataclass(frozen=True)
class SurveyStageTotal:
    """Calibrated estimates and multistage Taylor covariance."""

    estimate: NDArray[np.float64]
    covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    design_df: int
    calibration: SurveyStageCalibration


def _group_sum(values, codes, size):
    result = np.zeros((size,) + values.shape[1:])
    np.add.at(result, codes, values)
    return result


def _group_inputs(weights, matrix, variance, codes, size, convention):
    cluster_weights = _group_sum(weights, codes, size)
    counts = np.bincount(codes, minlength=size)
    means = _group_sum(matrix, codes, size) / counts[:, None]
    cluster_variance = _group_sum(variance, codes, size) / counts
    if convention == "standard":
        positive = cluster_weights > 0
        weighted = _group_sum(weights[:, None] * matrix, codes, size)
        means[positive] = weighted[positive] / cluster_weights[positive, None]
        weighted = _group_sum(weights * variance, codes, size)
        cluster_variance[positive] = weighted[positive] / cluster_weights[positive]
    return cluster_weights, means, cluster_variance


def _group_bounds(bounds, weights, cluster_weights, codes, calfun, bounds_const, convention):
    limits = _calibration_bounds(bounds, len(weights), calfun, weights=weights if bounds_const else None)
    if limits is None:
        return None, False
    positive = weights > 0
    present = cluster_weights > 0
    lower = np.full(len(present), -np.inf)
    upper = np.full(len(present), np.inf)
    np.maximum.at(lower, codes[positive], limits[0][positive])
    np.minimum.at(upper, codes[positive], limits[1][positive])
    if np.any(lower > upper):
        raise ValueError("rows in at least one cluster have no common calibration multiplier")
    if calfun == "logit":
        lower[~present], upper[~present] = 0., 2.
    if bounds_const or convention == "standard":
        lower[present] *= cluster_weights[present]
        upper[present] *= cluster_weights[present]
        return (lower, upper), True
    return (lower, upper), False


def calibrate_cluster_constant(
    weights: ArrayLike,
    variables: ArrayLike,
    population: ArrayLike,
    aggregate_index: ArrayLike,
    *,
    calfun: str = "linear",
    variance: ArrayLike | None = None,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    bounds_const: bool = False,
    epsilon: ArrayLike = 1e-7,
    maxit: int = 50,
    force: bool = False,
    convention: str = "standard",
) -> SurveyClusterCalibration:
    """Calibrate the population using one multiplier per sampling unit.

    Provide the sampled unit from the desired stage as `aggregate_index`.
    The standard convention matches the original weighted controls.
    The survey convention calibrates the arithmetic cluster means using
    summed cluster weights, as in survey's aggregate.stage and
    aggregate.index paths. The two coincide when weights are constant
    within units. Bounds intersect the limits for rows with positive weights.
    """
    if convention not in ("standard", "survey"):
        raise ValueError("convention must be 'standard' or 'survey'")
    if not isinstance(bounds_const, (bool, np.bool_)):
        raise ValueError("bounds_const must be Boolean")
    weights, matrix, population, variance, epsilon = _calibration_inputs(
        weights, variables, population, variance, epsilon,
    )
    groups, codes = _encode_labels(aggregate_index, None, len(weights), "aggregate_index")
    cluster_weights, controls, cluster_variance = _group_inputs(weights, matrix, variance, codes, len(groups), convention)
    limits, absolute = _group_bounds(bounds, weights, cluster_weights, codes, calfun, bounds_const, convention)
    fit = calibrate(
        cluster_weights, controls, population, calfun=calfun, variance=cluster_variance,
        bounds=limits, bounds_const=absolute, epsilon=epsilon, maxit=maxit, force=force,
    )
    multipliers = fit.multipliers[codes]
    adjusted = weights * multipliers
    totals = np.einsum("ij,i->j", matrix, adjusted)
    errors = np.abs(totals - population) / (1 + np.abs(population))
    return SurveyClusterCalibration(adjusted, multipliers, totals, errors, bool(np.all(errors < epsilon)),
                                    groups, fit)


def calibrate_cluster_replicates(
    design: SurveyReplicateDesign,
    variables: ArrayLike,
    population: ArrayLike,
    aggregate_index: ArrayLike,
    *,
    calfun: str = "linear",
    variance: ArrayLike | None = None,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    bounds_const: bool = False,
    epsilon: ArrayLike = 1e-7,
    maxit: int = 50,
    convention: str = "standard",
) -> SurveyReplicateDesign:
    """Apply cluster-constant calibration to the sample and each replicate."""
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    inputs = dict(calfun=calfun, bounds=bounds, variance=variance, epsilon=epsilon, maxit=maxit,
                  bounds_const=bounds_const, convention=convention)
    sampling = calibrate_cluster_constant(design.sampling_weights, variables, population, aggregate_index, **inputs)
    original = design.analysis_weights
    bounded = _calibration_bounds(
        bounds, original.shape[0], calfun, weights=design.sampling_weights if bounds_const else None,
    ) is not None
    if convention == "survey":
        _, codes = _encode_labels(aggregate_index, None, len(sampling.weights), "aggregate_index")
        centered = design.sampling_weights - (
            _group_sum(design.sampling_weights, codes, len(sampling.groups)) / np.bincount(codes)
        )[codes]
        counts = np.bincount(codes)
        variances = _group_sum(centered**2, codes, len(counts)) / np.maximum(counts - 1, 1)
        if np.sqrt(variances.max()) > 0.01 * design.sampling_weights.mean():
            warnings.warn("sampling weights are not constant within aggregate_index", RuntimeWarning, stacklevel=2)
    replicates = np.empty_like(original)
    iterative = calfun != "linear" or bounded
    for i, weights in enumerate(original.T):
        try:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always", RuntimeWarning)
                calibrated = calibrate_cluster_constant(
                    weights, variables, population, aggregate_index, force=iterative, **inputs,
                )
            for message in messages:
                warnings.warn(f"replicate {i + 1}: {message.message}", message.category, stacklevel=2)
            replicates[:, i] = calibrated.weights
        except (ValueError, RuntimeError) as error:
            raise type(error)(f"replicate {i + 1}: {error}") from error
    sampling.weights.setflags(write=False)
    replicates.setflags(write=False)
    calibrated = replace(
        design, sampling_weights=sampling.weights, replicate_weights=replicates, combined_weights=True,
        _df_override=design._df_override if iterative else None,
    )
    if iterative:
        calibrated.__dict__["design_df"] = design.design_df
    return calibrated


def _stage_groups(clusters, n):
    labels = np.asarray(clusters, dtype=object)
    if labels.ndim == 1:
        labels = labels[:, None]
    if labels.ndim != 2 or len(labels) != n or not labels.shape[1]:
        raise ValueError("clusters must have one row per unit and one column per stage")
    for index, column in enumerate(labels.T, start=1):
        _encode_labels(column, None, n, f"clusters at stage {index}")
    return labels


def _stage_probabilities(probabilities, n, stage):
    values = _numeric(probabilities, "stage_probabilities")
    if values.ndim == 1:
        values = values[:, None]
    if (values.ndim != 2 or len(values) != n or values.shape[1] < stage
            or np.any((values <= 0) | (values > 1))):
        raise ValueError("stage_probabilities must contain row-aligned conditional probabilities in (0, 1]")
    return values


def calibrate_within_stage(
    weights: ArrayLike,
    variables: ArrayLike,
    population: Mapping,
    clusters: ArrayLike,
    stage_probabilities: ArrayLike,
    *,
    stage: int = 1,
    variance: ArrayLike | None = None,
    epsilon: ArrayLike = 1e-7,
) -> SurveyStageCalibration:
    """Match known totals separately within each unit of a positive stage.

    The first stage is numbered one. Supply earlier conditional inclusion
    probabilities through the selected stage, with one column per stage.
    Population keys are unit identifiers at stage one and tuples of nested
    identifiers for deeper stages. Calibration uses linear distance on
    weights conditional on that unit being sampled.
    """
    if not isinstance(stage, Integral) or isinstance(stage, (bool, np.bool_)) or stage < 1:
        raise ValueError("stage must be a positive integer")
    initial_controls = _numeric(variables, "variables")
    n_controls = initial_controls.shape[1] if initial_controls.ndim == 2 else 1
    weights, matrix, _, sigma2, limits = _calibration_inputs(
        weights, initial_controls, np.zeros(n_controls), variance, epsilon,
    )
    labels = _stage_groups(clusters, len(weights))
    if stage > labels.shape[1]:
        raise ValueError("stage is greater than the number of cluster columns")
    probabilities = _stage_probabilities(stage_probabilities, len(weights), stage)
    prefix_probability = probabilities[:, :stage].prod(axis=1)
    if not prefix_probability.all():
        raise ValueError("joint inclusion probabilities through stage must be positive")
    with np.errstate(over="ignore"):
        prefix_weights = 1 / prefix_probability
    if not np.isfinite(prefix_weights).all():
        raise ValueError("inverse stage probabilities must be finite")

    groups = {}
    for i, row in enumerate(labels[:, :stage]):
        key = row[0] if stage == 1 else tuple(row)
        groups.setdefault(key, []).append(i)
    if not isinstance(population, Mapping) or set(population) != set(groups):
        raise ValueError("population must map every sampled stage cluster to its control totals")
    multipliers = np.empty(len(weights))
    fits = {}
    for key, rows in groups.items():
        rows = np.asarray(rows)
        if np.any(prefix_weights[rows] != prefix_weights[rows[0]]):
            raise ValueError(f"cluster {key!r}: stage weights must be constant within each sampling unit")
        try:
            fit = calibrate(
                weights[rows] * prefix_probability[rows], matrix[rows], population[key],
                variance=sigma2[rows], epsilon=limits,
            )
        except (ValueError, RuntimeError) as error:
            raise type(error)(f"cluster {key!r}: {error}") from error
        multipliers[rows] = fit.multipliers
        fits[key] = fit
    return SurveyStageCalibration(weights * multipliers, multipliers, prefix_weights, int(stage), fits)


def _variance_codes(labels, n):
    return np.column_stack([
        _encode_labels(column, None, n, "sampling labels")[1] for column in labels.T
    ])


def calibrated_stage_total(
    values: ArrayLike,
    weights: ArrayLike,
    variables: ArrayLike,
    population: Mapping,
    clusters: ArrayLike,
    stage_probabilities: ArrayLike,
    *,
    stage: int = 1,
    strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    variance: ArrayLike | None = None,
    epsilon: ArrayLike = 1e-7,
) -> SurveyStageTotal:
    """Estimate totals and their recursive Taylor covariance after stage calibration.

    The sampling-unit matrix is nested by column. First-stage labels
    must be distinct across strata. Supply finite-population fractions by
    row and stage for multistage variance. Omitting fpc gives first-stage
    with-replacement variance. A stratum without fpc is with-replacement.
    """
    calibration = calibrate_within_stage(
        weights, variables, population, clusters, stage_probabilities,
        stage=stage, variance=variance, epsilon=epsilon,
    )
    n = len(calibration.weights)
    labels = _stage_groups(clusters, n)
    cluster_codes = _variance_codes(labels, n)
    n_stages = cluster_codes.shape[1]
    stratification = np.zeros_like(cluster_codes)
    if strata is not None:
        values_by_stage = _stage_groups(strata, n)
        if values_by_stage.shape[1] > n_stages:
            raise ValueError("strata cannot specify more stages than clusters")
        stratification[:, :values_by_stage.shape[1]] = _variance_codes(values_by_stage, n)
    fractions = np.zeros((n, n_stages))
    if fpc is not None:
        supplied = _numeric(fpc, "fpc")
        if supplied.ndim == 1:
            supplied = supplied[:, None]
        if (supplied.ndim != 2 or len(supplied) != n or not 1 <= supplied.shape[1] <= n_stages
                or np.any((supplied < 0) | (supplied > 1))):
            raise ValueError("fpc must contain row-by-stage sampling fractions in [0, 1]")
        fractions[:, :supplied.shape[1]] = supplied
    for cluster in np.unique(cluster_codes[:, 0]):
        if len(np.unique(stratification[cluster_codes[:, 0] == cluster, 0])) != 1:
            raise ValueError("first-stage clusters must be uniquely labelled across strata")

    outcome = _numeric(values, "values")
    if outcome.ndim == 1:
        outcome = outcome[:, None]
    if outcome.ndim != 2 or len(outcome) != n or not outcome.shape[1]:
        raise ValueError("values must have one row per sampling unit and at least one outcome")
    benchmark = next(iter(population.values()))
    weights, design, _, sigma2, _ = _calibration_inputs(weights, variables, benchmark, variance, epsilon)
    condition = weights / calibration.prefix_weights
    root_variance = np.sqrt(sigma2)
    projection_matrix = design * (np.sqrt(condition) / root_variance)[:, None]
    weighted_outcome = calibration.weights[:, None] * outcome

    def recursive(rows, current, rows_outcome):
        cluster = cluster_codes[rows, current]
        stratum = stratification[rows, current]
        fraction = fractions[rows, current]
        covariance, df = _survey_covariance(rows_outcome, stratum, cluster, fraction)
        if fpc is not None and current + 1 < n_stages:
            nesting = np.column_stack((stratum, cluster))
            for group in np.unique(nesting, axis=0):
                selected = np.all(nesting == group, axis=1)
                unit = rows[selected]
                continuation = fraction[selected][0]
                if continuation == 0:
                    continue
                if current + 1 == stage:
                    target = outcome[unit] / root_variance[unit, None]
                    basis = projection_matrix[unit]
                    projected = np.linalg.lstsq(basis, target, rcond=None)[0]
                    residual = target - np.einsum("ij,jk->ik", basis, projected)
                    residual *= (calibration.weights[unit] * root_variance[unit])[:, None]
                else:
                    residual = rows_outcome[selected]
                subtotal, _ = recursive(unit, current + 1, residual)
                covariance += continuation * subtotal
        return covariance, df

    covariance, df = recursive(np.arange(n), 0, weighted_outcome)
    return SurveyStageTotal(weighted_outcome.sum(axis=0), covariance, np.sqrt(np.diag(covariance)), df, calibration)
