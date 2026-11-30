"""Case-bootstrap inference for semiparametric interval regression."""

from dataclasses import dataclass
from math import ceil, fsum
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr, ndtri

from ._survival_inputs import _encode_labels
from .interval_regression import (
    IntervalRegressionFit, StratifiedIntervalRegressionFit, _real_design, fit_interval_regression,
)


@dataclass(frozen=True)
class IntervalSurvivalBootstrap:
    """Bootstrap survival bounds at each profile and time.

    Arrays of predictions and intervals have axes (profile, time, bound),
    with the lower identification bound first. Replicates have an additional
    first axis for successful draws, in resampling order.
    """

    times: NDArray[np.float64]
    moderators: NDArray[np.float64]
    estimate: NDArray[np.float64]
    replicates: NDArray[np.float64]
    failed_replicates: tuple[int, ...]
    standard_error: NDArray[np.float64]
    pointwise_lower: NDArray[np.float64]
    pointwise_upper: NDArray[np.float64]
    simultaneous_lower: NDArray[np.float64]
    simultaneous_upper: NDArray[np.float64]
    simultaneous_critical_value: float
    transform: Literal["identity", "arcsin_sqrt"]
    confidence_level: float
    strata: tuple[str | Real, ...] | None = None


@dataclass(frozen=True)
class IntervalRegressionBootstrap:
    """Original fit, successful bootstrap slopes, and Wald inference."""

    fit: IntervalRegressionFit | StratifiedIntervalRegressionFit
    replicates: NDArray[np.float64]
    failed_replicates: tuple[int, ...]
    covariance: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    z: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    cluster_levels: tuple[str | Real, ...] | None = None
    survival: IntervalSurvivalBootstrap | None = None


def _resample_counts(weights, bootstrap_indices, n_resamples, seed, *, unit="row"):
    n = len(weights)
    total = fsum(weights)
    draw_size = ceil(total)
    positive = weights > 0
    if bootstrap_indices is not None:
        if n_resamples is not None or seed is not None:
            raise ValueError("n_resamples and seed apply when bootstrap_indices is omitted")
        indices = np.asarray(bootstrap_indices)
        if indices.ndim != 2 or indices.shape[0] == 0 or indices.shape[1] != draw_size:
            columns = "ceil(sum(weights))" if unit == "row" else "one column per positive-weight cluster"
            raise ValueError(f"bootstrap_indices must have one row per replicate and {columns}")
        if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= n):
            raise ValueError(f"bootstrap_indices must contain zero-based integer {unit} indices")
        if not positive[indices].all():
            raise ValueError(f"bootstrap_indices cannot select zero-weight {unit}s")
        return len(indices), (np.bincount(row.astype(np.intp, copy=False), minlength=n) for row in indices)

    default_count = 200 if unit == "row" else 1000
    count = default_count if n_resamples is None else n_resamples
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count < 1:
        raise ValueError("n_resamples must be a positive integer")
    if draw_size > np.iinfo(np.int64).max:
        raise ValueError("bootstrap draw size exceeds the supported range")
    rng = np.random.default_rng(seed)
    probabilities = weights[positive] / total

    def draw_counts():
        for _ in range(count):
            multiplicity = np.zeros(n, dtype=np.int64)
            multiplicity[positive] = rng.multinomial(draw_size, probabilities)
            yield multiplicity

    return count, draw_counts()


def _prediction_grid(times, moderators, coefficients):
    times = np.asarray(times)
    if (
        times.ndim != 1 or not times.size or times.dtype.kind not in "biuf"
        or not np.isfinite(times).all() or np.any(times < 0)
    ):
        raise ValueError("prediction_times must be a nonempty vector of finite nonnegative times")
    profiles = np.zeros(len(coefficients)) if moderators is None else _real_design(moderators)
    if profiles.ndim == 1:
        profiles = profiles[None, :]
    if profiles.ndim != 2 or not len(profiles) or profiles.shape[1] != len(coefficients):
        raise ValueError("prediction_moderators must provide one value per fitted coefficient in each profile")
    return times.astype(float), profiles


def _predict_survival(fit, times, profiles, strata):
    with np.errstate(over="ignore", invalid="ignore"):
        if strata is None:
            distributions = [fit.distribution(profile) for profile in profiles]
        else:
            distributions = [fit.distribution(profile, stratum=level) for profile, level in zip(profiles, strata)]
        predictions = np.stack([distribution.survival_bounds(times) for distribution in distributions])
    if not np.isfinite(predictions).all():
        raise ValueError("survival prediction must be finite at every profile and time")
    return np.clip(predictions, 0, 1)


def _survival_summary(times, profiles, estimate, draws, failures, transform, level, strata):
    replicates = np.asarray(draws).reshape((-1, *estimate.shape))
    critical_value = np.nan
    if len(replicates) < 2:
        error, pointwise_lower, pointwise_upper, simultaneous_lower, simultaneous_upper = np.full(
            (5, *estimate.shape), np.nan,
        )
    else:
        error = replicates.std(axis=0, ddof=1)
        tail = (1 - level) / 2
        pointwise_lower, pointwise_upper = np.quantile(replicates, [tail, 1 - tail], axis=0)
        if transform == "arcsin_sqrt":
            center = np.arcsin(np.sqrt(estimate))
            deviations = np.arcsin(np.sqrt(replicates)) - center
            max_scale = np.pi / 2
        else:
            center = estimate
            deviations = replicates - center
            max_scale = 1.0
        maxima = np.abs(deviations).max(axis=(1, 2, 3))
        critical_value = float(np.quantile(maxima, level))
        if critical_value == 0:
            simultaneous_lower = estimate.copy()
            simultaneous_upper = estimate.copy()
        else:
            simultaneous_lower = np.clip(center - critical_value, 0, max_scale)
            simultaneous_upper = np.clip(center + critical_value, 0, max_scale)
            if transform == "arcsin_sqrt":
                simultaneous_lower = np.minimum(np.sin(simultaneous_lower) ** 2, estimate)
                simultaneous_upper = np.maximum(np.sin(simultaneous_upper) ** 2, estimate)
    return IntervalSurvivalBootstrap(
        times, profiles, estimate, replicates, tuple(failures), error,
        pointwise_lower, pointwise_upper, simultaneous_lower, simultaneous_upper,
        critical_value, transform, level, strata,
    )


def bootstrap_interval_regression(
    left: ArrayLike,
    right: ArrayLike,
    moderators: ArrayLike,
    *,
    model: Literal["ph", "po"] = "ph",
    bounds: tuple[bool, bool] = (False, True),
    weights: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    clusters: ArrayLike | None = None,
    bootstrap_indices: ArrayLike | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
    confidence_level: float = 0.95,
    prediction_times: ArrayLike | None = None,
    prediction_moderators: ArrayLike | None = None,
    prediction_strata: ArrayLike | None = None,
    prediction_transform: Literal["identity", "arcsin_sqrt"] = "identity",
) -> IntervalRegressionBootstrap:
    """Refit case or cluster bootstrap samples for slope covariance and Wald intervals.

    Without clusters, each replicate has ceil(sum(weights)) draws in
    proportion to the case weights, and the counts become the fit weights.
    With clusters, sample the positive-weight groups uniformly with
    replacement, drawing as many as there are eligible groups. Multiply
    each row's case weight by its group's multiplicity. Explicit plans
    contain zero-based row indices or indices into sorted cluster_levels;
    alternatively generate n_resamples with a random seed. The defaults
    are 200 case replicates and 1000 cluster replicates.

    The original coefficients center the Wald intervals. Covariance uses
    the sample covariance of the successful estimates. Fewer than two
    successes yield missing inference, with the original fit still returned.

    Supply prediction_times for optional survival bounds from the same fits.
    prediction_moderators gives one profile or a matrix with profiles as rows,
    defaulting to the zero profile. For a stratified fit, prediction_strata gives
    a stratum per profile or a single stratum for all profiles. A replicate
    omitting a requested stratum is excluded from the joint prediction summary.
    Pointwise intervals are empirical percentiles.
    The simultaneous band uses the quantile of maximum absolute deviations from
    the original estimate across profiles, times, and both bounds. The selected
    prediction_transform applies to that deviation calculation and its band.
    """
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    if not isinstance(prediction_transform, str) or prediction_transform not in ("identity", "arcsin_sqrt"):
        raise ValueError("prediction_transform must be 'identity' or 'arcsin_sqrt'")
    if prediction_times is None and (
        prediction_moderators is not None or prediction_strata is not None or prediction_transform != "identity"
    ):
        raise ValueError("prediction_times is required for prediction profile options")
    if strata is None and prediction_strata is not None:
        raise ValueError("prediction_strata requires a stratified fit")
    left, right, moderators = np.asarray(left), np.asarray(right), np.asarray(moderators)
    strata = None if strata is None else np.asarray(strata, dtype=object)
    fit = fit_interval_regression(left, right, moderators, model=model, bounds=bounds, weights=weights, strata=strata)
    survival = None
    if prediction_times is not None:
        times, profiles = _prediction_grid(prediction_times, prediction_moderators, fit.coefficients)
        profile_strata = None
        if strata is not None:
            if prediction_strata is None:
                raise ValueError("prediction_strata is required for profiles in a stratified fit")
            profile_strata = np.asarray(prediction_strata, dtype=object)
            if profile_strata.ndim == 0:
                profile_strata = np.repeat(profile_strata, len(profiles))
            if profile_strata.shape != (len(profiles),):
                raise ValueError("prediction_strata must supply one stratum per profile")
            profile_strata = tuple(profile_strata.tolist())
        survival_estimate = _predict_survival(fit, times, profiles, profile_strata)
        survival_draws = []
        survival_failures = []
    case_weights = np.ones(len(left)) if weights is None else np.asarray(weights, dtype=float)
    levels = None
    if clusters is None:
        count, samples = _resample_counts(case_weights, bootstrap_indices, n_resamples, seed)
    else:
        levels, codes = _encode_labels(clusters, None, len(left), "clusters")
        eligible = np.bincount(codes[case_weights > 0], minlength=len(levels)) > 0
        if eligible.sum() < 2:
            raise ValueError("cluster bootstrap requires at least two positive-weight clusters")
        count, cluster_counts = _resample_counts(eligible, bootstrap_indices, n_resamples, seed, unit="cluster")
        samples = (case_weights * multiplicity[codes] for multiplicity in cluster_counts)

    size = len(fit.coefficients)
    estimates = np.empty((count, size))
    failures = []
    successful = 0
    for i, sample_weights in enumerate(samples):
        # Reversing the summation order can recover a numerical optimization
        # failure without changing the rows, weights, or likelihood.
        for step in (1, -1):
            try:
                refit = fit_interval_regression(
                    left[::step], right[::step], moderators[::step],
                    model=model, bounds=bounds, weights=sample_weights[::step],
                    strata=None if strata is None else strata[::step],
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(refit.coefficients).all():
                estimates[successful] = refit.coefficients
                successful += 1
                if prediction_times is not None:
                    try:
                        survival_draws.append(_predict_survival(refit, times, profiles, profile_strata))
                    except ValueError:
                        survival_failures.append(i)
                break
        else:
            failures.append(i)
            if prediction_times is not None:
                survival_failures.append(i)

    estimates = estimates[:successful].copy()
    if successful < 2:
        covariance = np.full((size, size), np.nan)
    else:
        centered = estimates - estimates.mean(axis=0)
        covariance = np.einsum("ij,ik->jk", centered, centered) / (successful - 1)
    standard_error = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = fit.coefficients / standard_error
    pvalue = 2 * ndtr(-np.abs(z))
    margin = -ndtri((1 - confidence_level) / 2) * standard_error
    if prediction_times is not None:
        survival = _survival_summary(
            times, profiles, survival_estimate, survival_draws, survival_failures,
            prediction_transform, confidence_level, profile_strata,
        )
    return IntervalRegressionBootstrap(
        fit, estimates, tuple(failures), covariance, standard_error, z, pvalue,
        fit.coefficients - margin, fit.coefficients + margin, levels, survival,
    )
