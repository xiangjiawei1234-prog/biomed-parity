"""Posterior predictive crossing probabilities after an interim normal Z."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .group_sequential import CrossingProbabilities, _information_vector, conditional_power


@dataclass(frozen=True)
class PredictivePower(CrossingProbabilities):
    """Future crossing probabilities and the updated masses of the input effects."""

    posterior_weights: NDArray[np.float64]


def _posterior_weights(effects, prior, information, z):
    positive = prior > 0
    means = np.sqrt(information) * effects[positive]
    # Work with log likelihood ratios relative to the closest prior point.
    # This avoids subtracting two squared residuals or exponentiating each
    # density when an interim result is very far into the tails.
    center = np.clip(z, means.min(), means.max())
    with np.errstate(over="ignore", invalid="ignore"):
        reference = means[np.argmin(np.abs(means - center))]
        log_ratio = (means - reference) * (z - (0.5 * means + 0.5 * reference))
    log_ratio[means == reference] = 0.0
    log_weight = np.log(prior[positive]) + log_ratio
    weights = np.exp(log_weight - log_weight.max())
    result = np.zeros_like(prior)
    result[positive] = weights / weights.sum()
    return result


def predictive_power(
    information_fractions: ArrayLike,
    lower_boundaries: ArrayLike,
    upper_boundaries: ArrayLike,
    *,
    look: int,
    z: float,
    effects: ArrayLike,
    prior_weights: ArrayLike | None = None,
    respect_lower: bool = True,
) -> PredictivePower:
    """Average future conditional crossings over a posterior effect grid.

    ``look`` is the zero-based index of a nonfinal analysis and ``z`` is its
    observed statistic. The trial is assumed to continue at this look. Each
    effect is a possible marginal mean of the final Z. Prior weights can be
    discrete masses or quadrature weights times densities and need not sum to
    one. Omit weights for equal prior masses.

    ``upper_total`` matches the trial-level gsPP quantity. The result also
    contains the predictive lower crossing and continuation at each future
    look, with the posterior weights in the original input order.
    """
    info = _information_vector(information_fractions)
    if (not isinstance(look, Integral) or isinstance(look, (bool, np.bool_))
        or not 0 <= look < len(info) - 1):
        raise ValueError("look must be the zero-based index of a nonfinal look")
    if not isinstance(z, Real) or not np.isfinite(z):
        raise ValueError("z must be a finite real number")
    effects = np.atleast_1d(effects)
    if (effects.ndim != 1 or not effects.size or effects.dtype.kind not in "iuf"
        or not np.isfinite(effects).all()):
        raise ValueError("effects must contain at least one finite real effect")
    effects = effects.astype(float)
    weights = np.ones_like(effects) if prior_weights is None else np.atleast_1d(prior_weights)
    if (weights.shape != effects.shape or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights > 0)):
        raise ValueError("prior_weights must provide one finite nonnegative weight per effect with positive total")
    posterior = _posterior_weights(effects, weights.astype(float), info[look], z)

    future = info[look + 1:]
    mixture = np.zeros((3, len(future)))
    for effect, mass in zip(effects, posterior, strict=True):
        if mass > 0:
            result = conditional_power(info, lower_boundaries, upper_boundaries, look=look, z=z,
                                       effect=effect, respect_lower=respect_lower)
            mixture += mass * np.stack((result.upper, result.lower, result.continuing))
    return PredictivePower(future, *mixture, posterior)
