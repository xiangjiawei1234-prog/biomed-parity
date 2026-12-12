"""Profile intervals for the variance scales of a Gaussian mixed Cox model."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import ndtri


_BOUNDS = (-16., 10.)


@dataclass(frozen=True)
class CoxKernelProfile:
    """Intervals in original scale units for estimated kernels only."""

    indices: NDArray[np.intp]
    confidence_level: float
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def _optimize_scales(objective, parameters):
    if not len(parameters):
        return parameters
    if len(parameters) == 1:
        result = minimize_scalar(lambda value: objective([value]), bounds=_BOUNDS, method="bounded",
                                 options={"xatol": 1e-7})
    else:
        result = minimize(objective, parameters, jac="3-point", method="L-BFGS-B", bounds=[_BOUNDS] * len(parameters),
                          options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 150})
    if not result.success:
        raise ArithmeticError("the Cox kernel scales did not converge")
    return np.atleast_1d(result.x)


def _profile_intervals(objective, optimum, loglik, average_variance, estimate, level):
    cutoff = .5 * ndtri((1 - level) / 2)**2 - loglik
    endpoints = np.empty((len(optimum), 2))
    for index, center in enumerate(optimum):
        others = np.arange(len(optimum)) != index

        @cache
        def score(value):
            trial = optimum.copy()
            trial[index] = value

            def nuisance(parameters):
                trial[others] = parameters
                return objective(trial)

            best = _optimize_scales(nuisance, optimum[others])
            return nuisance(best) - cutoff

        for side, limit in enumerate(_BOUNDS):
            # Search outward from the fitted maximum for the first crossing.
            direction = -1 if side == 0 else 1
            previous = center
            step = 1.
            while previous != limit:
                current = float(np.clip(previous + direction * step, *_BOUNDS))
                if score(current) >= 0:
                    root = brentq(score, *sorted((current, previous)), xtol=1e-7)
                    endpoints[index, side] = np.exp(root) / average_variance[index]
                    break
                previous = current
                step *= 2
            else:
                endpoints[index, side] = 0. if side == 0 else np.inf
    return CoxKernelProfile(np.flatnonzero(estimate), level, *endpoints.T)
