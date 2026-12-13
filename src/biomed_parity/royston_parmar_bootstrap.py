"""Parametric bootstrap for standardized Royston–Parmar measures."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .royston_parmar import _real_array
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_standardization import (
    RoystonParmarScenario, StandardizedCurve, StandardizedSurvival, standardize_royston_parmar,
)


@dataclass(frozen=True)
class StandardizedSurvivalBootstrap(StandardizedSurvival):
    """Point estimates, percentile inference and replicate-by-point predictions."""

    coefficient_draws: NDArray[np.float64]
    curve_draws: dict[str, NDArray[np.float64]]
    contrast_draws: dict[str, NDArray[np.float64]]


def _coefficient_draws(fit, fixed_draws, n_resamples, seed):
    mean = np.concatenate((
        fit.gamma, fit.coefficients,
        *(fit.ancillary_coefficients[key] for key in sorted(fit.ancillary_coefficients)),
    ))
    if fixed_draws is not None:
        if n_resamples is not None or seed is not None:
            raise ValueError("n_resamples and seed apply when coefficient_draws is omitted")
        samples = _real_array(fixed_draws, "coefficient_draws")
        if samples.ndim != 2 or not len(samples) or samples.shape[1] != mean.size:
            raise ValueError("coefficient_draws must have one row per draw and one column per coefficient")
        if not np.isfinite(samples).all():
            raise ValueError("coefficient_draws must be finite")
        return samples.copy()
    count = 1000 if n_resamples is None else n_resamples
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count < 1:
        raise ValueError("n_resamples must be a positive integer")
    if fit.covariance is None:
        raise ValueError("generating coefficient draws requires fitted coefficient covariance")
    covariance = _real_array(fit.covariance, "covariance")
    if covariance.shape != (mean.size, mean.size) or not np.isfinite(covariance).all():
        raise ValueError("covariance must be a finite square matrix with one row per coefficient")
    scale = np.max(np.abs(covariance)) or 1.0
    unit = covariance / scale
    if not np.allclose(unit, unit.T, rtol=0, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    values, vectors = np.linalg.eigh((unit + unit.T) * 0.5)
    if values[0] < -1e-12 * max(1.0, values[-1]):
        raise ValueError("covariance must be positive semidefinite")
    factor = vectors * (np.sqrt(np.maximum(values, 0)) * np.sqrt(scale))
    standard = np.random.default_rng(seed).standard_normal((count, mean.size))
    samples = mean + np.einsum("ij,kj->ik", standard, factor)
    if not np.isfinite(samples).all():
        raise ValueError("sampled coefficients exceed the supported numerical range")
    return samples


def _replace_coefficients(fit, draw):
    baseline_stop = len(fit.gamma)
    location_stop = baseline_stop + len(fit.coefficients)
    start = location_stop
    ancillary = {}
    for key in sorted(fit.ancillary_coefficients):
        stop = start + len(fit.ancillary_coefficients[key])
        ancillary[key] = draw[start:stop]
        start = stop
    return replace(
        fit, gamma=draw[:baseline_stop], coefficients=draw[baseline_stop:location_stop],
        ancillary_coefficients=ancillary, diagnostics=None,
    )


def _bootstrap_curve(point, draws, tail):
    standard_error = np.full(len(point.estimate), np.nan)
    intervals = np.full((len(point.estimate), 2), np.nan)
    for index, column in enumerate(draws.T):
        finite = column[np.isfinite(column)]
        if not len(finite):
            continue
        scale = np.max(np.abs(finite)) or 1.0
        scaled = finite / scale
        with np.errstate(over="ignore"):
            if len(scaled) > 1:
                standard_error[index] = np.std(scaled, ddof=1) * scale
            intervals[index] = np.quantile(scaled, (tail, 1 - tail)) * scale
    return StandardizedCurve(point.estimate, standard_error, intervals)


def bootstrap_standardize_royston_parmar(
    fit: RoystonParmarFit,
    evaluation: ArrayLike,
    scenarios: Mapping[str, RoystonParmarScenario] | None = None,
    *,
    measure: Literal["survival", "hazard", "rmst", "quantile"] = "survival",
    contrast: Literal["difference", "ratio"] | None = None,
    reference: str | None = None,
    confidence_level: float = 0.95,
    coefficient_draws: ArrayLike | None = None,
    n_resamples: int | None = None,
    seed: int | np.random.Generator | None = None,
) -> StandardizedSurvivalBootstrap:
    """Standardize each simulated coefficient set and summarize finite draws.

    The default uses 1000 NumPy draws from the full-fit multivariate normal
    coefficient distribution. Supply coefficient_draws to use fixed draws
    in baseline, location and ascending ancillary-index order instead.
    Each draw is used in every scenario to retain shared-fit dependence.
    Point estimates use the original fit. Inference uses the sample
    standard deviation and pointwise percentile intervals. Quantile draws
    that do not define a valid distribution leave an aligned missing row.
    """
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    point = standardize_royston_parmar(
        fit, evaluation, scenarios, measure=measure, contrast=contrast, reference=reference,
    )
    samples = _coefficient_draws(fit, coefficient_draws, n_resamples, seed)
    scenarios = {"baseline": RoystonParmarScenario()} if scenarios is None else scenarios
    curve_draws = {name: np.full((len(samples), len(point.evaluation)), np.nan) for name in point.curves}
    for index, draw in enumerate(samples):
        simulated = _replace_coefficients(fit, draw)
        for name, scenario in scenarios.items():
            try:
                curve = standardize_royston_parmar(
                    simulated, point.evaluation, {name: scenario}, measure=measure,
                ).curves[name]
            except ValueError:
                # Invalid quantile curves can arise when Gaussian coefficient
                # draws lose the monotonicity of the fitted spline.
                if measure != "quantile":
                    raise
            else:
                curve_draws[name][index] = curve.estimate

    contrast_draws = {}
    for name in point.contrasts:
        numerator, denominator = curve_draws[name], curve_draws[point.reference]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            contrast_draws[name] = (
                numerator - denominator if contrast == "difference"
                else np.divide(numerator, denominator, where=denominator != 0,
                               out=np.full_like(numerator, np.nan))
            )
    tail = (1 - confidence_level) / 2
    return StandardizedSurvivalBootstrap(
        evaluation=point.evaluation, measure=measure,
        curves={name: _bootstrap_curve(curve, curve_draws[name], tail) for name, curve in point.curves.items()},
        contrasts={name: _bootstrap_curve(curve, contrast_draws[name], tail)
                   for name, curve in point.contrasts.items()},
        reference=point.reference, coefficient_draws=samples,
        curve_draws=curve_draws, contrast_draws=contrast_draws,
    )
