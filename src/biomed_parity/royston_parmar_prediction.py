"""Individual conditional predictions and uncertainty for Royston–Parmar fits."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from .royston_parmar import _monotone_grid, _real_array, royston_parmar, royston_parmar_basis_transform, royston_parmar_quantile
from .royston_parmar_bootstrap import _bootstrap_curve, _coefficient_draws, _replace_coefficients
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_standardization import RoystonParmarScenario, StandardizedCurve, _profiles


PredictionMeasure = Literal["survival", "hazard", "cumhaz", "rmst", "quantile"]


@dataclass(frozen=True)
class RoystonParmarPrediction:
    """Profile-by-evaluation estimates and aligned parametric bootstrap results."""

    measure: PredictionMeasure
    evaluation: NDArray[np.float64]
    entry: NDArray[np.float64]
    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64] | None
    confidence_intervals: NDArray[np.float64] | None
    draws: NDArray[np.float64] | None
    coefficient_draws: NDArray[np.float64] | None
    valid_draws: NDArray[np.bool_] | None


def _restricted_mean(horizons, entries, gamma, options):
    with np.errstate(over="ignore", under="ignore"):
        boundaries = np.exp(options["knots"]) if options["timescale"] == "log" else options["knots"]
    values = np.zeros(len(horizons))
    for start in np.unique(entries):
        initial = royston_parmar(start, gamma, **options).log_survival.item()
        if not np.isfinite(initial):
            raise ValueError("conditional predictions require finite log survival at entry")
        keep = (entries == start) & (horizons > start)
        if not np.any(keep):
            continue

        def survival(time):
            return np.exp(royston_parmar(time, gamma, **options).log_survival.item() - initial)

        ends, inverse = np.unique(horizons[keep], return_inverse=True)
        areas = np.empty(len(ends))
        previous = start
        for index, end in enumerate(ends):
            points = boundaries[(boundaries > previous) & (boundaries < end)]
            integrated = quad(survival, previous, end, points=points, epsabs=1e-10,
                              epsrel=1e-10, limit=len(points) + 100, full_output=True)
            if len(integrated) != 3:
                raise ValueError("conditional RMST quadrature did not converge")
            areas[index] = integrated[0]
            previous = end
        values[keep] = np.cumsum(areas)[inverse]
    return values


def _evaluate_profiles(fit, measure, evaluation, entry, gamma, terms, *, allow_invalid):
    options = dict(knots=fit.knots, scale=fit.scale, timescale=fit.timescale)
    if fit.spline != "rp":
        transform = royston_parmar_basis_transform(fit.knots, source=fit.spline)
        with np.errstate(over="ignore", invalid="ignore"):
            gamma = np.einsum("ij,kj->ki", transform, gamma)
    estimates = np.full(evaluation.shape, np.nan)
    for row, (coefficients, values, starts) in enumerate(zip(gamma, evaluation, entry, strict=True)):
        try:
            _monotone_grid(coefficients, fit.knots, fit.timescale, require_positive_tail=measure == "quantile")
            if measure == "rmst":
                estimate = _restricted_mean(values, starts, coefficients, options)
            elif measure == "quantile":
                initial = royston_parmar(starts, coefficients, **options).log_survival
                if not np.isfinite(initial).all():
                    raise ValueError("conditional predictions require finite log survival at entry")
                estimate = royston_parmar_quantile(
                    initial + np.log1p(-values), coefficients, lower_tail=False, log_p=True, **options,
                )
                # Inversion near a boundary can round just below its conditioning time.
                estimate = np.maximum(estimate, starts)
            else:
                prediction = fit.predict(
                    values, terms[0][row],
                    ancillary={key: terms[key][row] for key in fit.ancillary_coefficients},
                    entry=starts,
                )
                estimate = getattr(prediction, "cumulative_hazard" if measure == "cumhaz" else measure)
            if not np.isfinite(estimate).all():
                raise ValueError("conditional predictions must be finite on the requested grid")
        except ValueError:
            if not allow_invalid:
                raise
        else:
            estimates[row] = estimate
    return estimates


def predict_royston_parmar_profiles(
    fit: RoystonParmarFit,
    evaluation: ArrayLike,
    *,
    measure: PredictionMeasure = "survival",
    design: ArrayLike | None = None,
    ancillary: Mapping[int, ArrayLike] | None = None,
    entry: ArrayLike = 0.0,
    cross: bool = True,
    confidence_level: float | None = None,
    coefficient_draws: ArrayLike | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
) -> RoystonParmarPrediction:
    """Predict individual profiles at finite times or interior quantile probabilities.

    With cross=False, pair each row with one evaluation. Entry broadcasts over
    the resulting grid, with a one-dimensional vector aligned to evaluations.
    Confidence intervals use coefficient draws and give uncertainty about the
    requested conditional summaries. Relative-survival fits return net values.
    """
    if not isinstance(fit, RoystonParmarFit):
        raise ValueError("fit must be a RoystonParmarFit")
    if not isinstance(measure, str) or measure not in ("survival", "hazard", "cumhaz", "rmst", "quantile"):
        raise ValueError("measure must be survival, hazard, cumhaz, rmst, or quantile")
    if not isinstance(cross, (bool, np.bool_)):
        raise ValueError("cross must be a boolean")
    if ancillary is not None and not isinstance(ancillary, Mapping):
        raise ValueError("ancillary prediction inputs must use fitted gamma indices")
    values = np.atleast_1d(_real_array(evaluation, "evaluation"))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("evaluation must be a nonempty vector of finite values")
    if measure == "quantile":
        if np.any((values <= 0) | (values >= 1)):
            raise ValueError("quantile probabilities must lie strictly between zero and one")
    elif np.any(values < 0):
        raise ValueError("prediction horizons must be nonnegative")
    scenario = RoystonParmarScenario(design=design, ancillary=ancillary)
    with np.errstate(over="ignore", invalid="ignore"):
        gamma, terms, _, _ = _profiles(fit, scenario)
    count = len(gamma)
    if cross:
        grid = np.broadcast_to(values, (count, len(values))).copy()
    else:
        if len(values) != count:
            raise ValueError("cross=False requires one evaluation per profile")
        grid = values[:, None].copy()
    starts = _real_array(entry, "entry")
    if not cross and starts.ndim == 1 and len(starts) == count:
        starts = starts[:, None]
    try:
        starts = np.broadcast_to(starts, grid.shape).copy()
    except ValueError as exc:
        raise ValueError("entry must broadcast over the profile-by-evaluation grid") from exc
    if not np.isfinite(starts).all() or np.any(starts < 0):
        raise ValueError("entry must be finite and nonnegative")
    if confidence_level is None:
        if any(option is not None for option in (coefficient_draws, n_resamples, seed)):
            raise ValueError("coefficient draws and resampling options require a confidence_level")
    elif (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
          or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must lie strictly between zero and one")
    estimate = _evaluate_profiles(fit, measure, grid, starts, gamma, terms, allow_invalid=False)
    if confidence_level is None:
        return RoystonParmarPrediction(measure, grid, starts, estimate, None, None, None, None, None)
    samples = _coefficient_draws(fit, coefficient_draws, n_resamples, seed)
    draws = np.empty((len(samples),) + grid.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        for index, draw in enumerate(samples):
            sampled_fit = _replace_coefficients(fit, draw)
            sampled_gamma, _, _, _ = _profiles(sampled_fit, scenario)
            draws[index] = _evaluate_profiles(
                sampled_fit, measure, grid, starts, sampled_gamma, terms, allow_invalid=True,
            )
    valid = np.isfinite(draws).all(axis=-1)
    tail = (1 - confidence_level) / 2
    summary = _bootstrap_curve(StandardizedCurve(estimate.ravel(), None, None), draws.reshape(len(draws), -1), tail)
    return RoystonParmarPrediction(
        measure, grid, starts, estimate, summary.standard_error.reshape(grid.shape),
        summary.confidence_intervals.reshape(grid.shape + (2,)), draws, samples, valid,
    )
