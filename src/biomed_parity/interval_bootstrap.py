"""Case-bootstrap inference for semiparametric interval regression."""

from dataclasses import dataclass
from math import ceil, fsum
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr, ndtri

from ._survival_inputs import _encode_labels
from .interval_regression import IntervalRegressionFit, fit_interval_regression


@dataclass(frozen=True)
class IntervalRegressionBootstrap:
    """Original fit, successful bootstrap slopes, and Wald inference."""

    fit: IntervalRegressionFit
    replicates: NDArray[np.float64]
    failed_replicates: tuple[int, ...]
    covariance: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    z: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    cluster_levels: tuple[str | Real, ...] | None = None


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


def bootstrap_interval_regression(
    left: ArrayLike,
    right: ArrayLike,
    moderators: ArrayLike,
    *,
    model: Literal["ph", "po"] = "ph",
    bounds: tuple[bool, bool] = (False, True),
    weights: ArrayLike | None = None,
    clusters: ArrayLike | None = None,
    bootstrap_indices: ArrayLike | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
    confidence_level: float = 0.95,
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
    """
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    left, right, moderators = np.asarray(left), np.asarray(right), np.asarray(moderators)
    fit = fit_interval_regression(left, right, moderators, model=model, bounds=bounds, weights=weights)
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
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(refit.coefficients).all():
                estimates[successful] = refit.coefficients
                successful += 1
                break
        else:
            failures.append(i)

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
    return IntervalRegressionBootstrap(
        fit, estimates, tuple(failures), covariance, standard_error, z, pvalue,
        fit.coefficients - margin, fit.coefficients + margin, levels,
    )
