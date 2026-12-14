"""Conditional-power reassessment in a two-look independent-increments design."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import chdtri, log_ndtr, ndtr, ndtri, ndtri_exp


@dataclass(frozen=True)
class Reassessment:
    """One row per interim statistic. Revised test fields are NaN on stopping."""

    interim_z: NDArray
    assumed_effect: NDArray
    conditional_power: NDArray
    total: NDArray
    stopped: NDArray
    adjusted: NDArray
    reported_critical: NDArray
    increment_critical: NDArray
    revised_power: NDArray


@dataclass(frozen=True)
class ReassessmentPower:
    effects: NDArray
    power: NDArray
    expected_total: NDArray


def _vector(values, name):
    v = np.atleast_1d(values)
    if v.ndim != 1 or v.size == 0 or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite numeric scalar or vector")
    return v.astype(float)


@dataclass(frozen=True)
class ConditionalPowerRule:
    """Two-stage gsDesign ssrCP rule in continuous information units.

    Supply cumulative sizes (or event counts). A unit effect produces a
    mean Z of sqrt(size). An omitted assumed_effect uses the interim MLE.
    The adjustment window is inclusive. Overrun applies to early stops.
    """

    interim: float
    planned: float
    lower: float
    upper: float
    final_upper: float
    assumed_effect: float | None = None
    max_factor: float = 2.
    overrun: float = 0.
    target: float = .9
    window: tuple[float, float] | None = None
    rule: Literal["z2NC", "z2Z", "z2Fisher"] = "z2NC"

    def __post_init__(self):
        for field in ("interim", "planned", "lower", "upper", "final_upper",
                      "max_factor", "overrun", "target", "assumed_effect"):
            value = getattr(self, field)
            if field == "assumed_effect" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or (
                not np.isfinite(value) and not (field == "lower" and value == -np.inf)
            ):
                raise ValueError(f"invalid {field}")
        if not 0 < self.interim < self.planned or not 0 <= self.overrun <= self.planned - self.interim:
            raise ValueError("require 0 < interim < planned and overrun within the second stage")
        if self.lower >= self.upper or self.max_factor <= 1 or not 0 < self.target < 1:
            raise ValueError("check interim boundaries, max_factor and target")
        if self.rule not in ("z2NC", "z2Z", "z2Fisher"):
            raise ValueError("unknown combination rule")
        pair = (.5, self.target) if self.window is None else _vector(self.window, "window")
        if len(pair) != 2 or not 0 < pair[0] < pair[1] < 1:
            raise ValueError("window must contain two increasing probabilities in (0, 1)")
        object.__setattr__(self, "window", tuple(pair))

    def _critical(self, z, extra):
        if self.rule == "z2Fisher":
            log_p = -.5 * chdtri(4, ndtr(-self.final_upper)) - log_ndtr(-z)
            return -ndtri_exp(np.minimum(log_p, 0.))
        if self.rule == "z2NC":
            extra = self.planned - self.interim
        return (self.final_upper * np.sqrt(self.interim + extra) - z * np.sqrt(self.interim)) / np.sqrt(extra)

    def _initial(self, z):
        theta = z / np.sqrt(self.interim) if self.assumed_effect is None else np.full_like(z, self.assumed_effect)
        extra = self.planned - self.interim
        critical = self._critical(z, extra)
        return theta, critical, ndtr(theta * np.sqrt(extra) - critical)

    def reassess(self, interim_z: ArrayLike) -> Reassessment:
        """Apply the rule, distinguishing the R table from the final increment test."""
        z = _vector(interim_z, "interim_z")
        theta, critical, cp = self._initial(z)
        stop = (z <= self.lower) | (z >= self.upper)
        adjust = ~stop & (cp >= self.window[0]) & (cp <= self.window[1])
        total = np.where(stop, self.interim + self.overrun, self.planned)
        if adjust.any():
            cut = critical[adjust]
            # gsDesign 3.11.0 performs six additional updates for z2Z.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                for iteration in range(7 if self.rule == "z2Z" else 1):
                    if iteration:
                        cut = self._critical(z[adjust], total[adjust] - self.interim)
                    needed = ((cut + ndtri(self.target)) / theta[adjust]) ** 2
                    total[adjust] = np.minimum(self.planned * self.max_factor, self.interim + needed)
        if not np.isfinite(total).all() or np.any(total[~stop] <= self.interim):
            raise ValueError("reassessment produced an undefined second stage")
        extra = total - self.interim
        actual = np.where(stop, np.nan, self._critical(z, np.where(stop, 1., extra)))
        return Reassessment(z, theta, cp, total, stop, adjust, self._critical(z, self.planned),
                            actual, ndtr(theta * np.sqrt(extra) - actual))

    def operating_characteristics(self, effects: ArrayLike) -> ReassessmentPower:
        """Integrate rejection probability and total size over the interim Z."""
        effects = _vector(effects, "effects")
        means = np.sqrt(self.interim) * effects
        early = ndtr(means - self.upper)
        stopped = early + ndtr(self.lower - means)
        integral = np.zeros((2, len(effects)))
        lo, hi = max(self.lower, means.min() - 12), min(self.upper, means.max() + 12)
        if lo < hi:
            # Bound each normal mass separately, including widely separated effects.
            knots = (means[:, None] + [-10., 0., 10.]).ravel()
            points = list(knots[(knots > lo) & (knots < hi)])
            for threshold in self.window:
                def gap(z):
                    return self._initial(np.float64(z))[2] - threshold
                if gap(lo) < 0 < gap(hi):
                    points.append(brentq(gap, lo, hi))

            extra = self.planned * self.max_factor - self.interim

            def cap_gap(z):
                theta = z / np.sqrt(self.interim) if self.assumed_effect is None else self.assumed_effect
                return ndtr(theta * np.sqrt(extra) - self._critical(z, extra)) - self.target

            if cap_gap(lo) < 0 < cap_gap(hi):
                points.append(brentq(cap_gap, lo, hi))

            def density(z):
                decision = self.reassess(z)
                n = decision.total[0]
                reject = ndtr(effects * np.sqrt(n - self.interim) - decision.increment_critical[0])
                weight = np.exp(-.5 * (z - means)**2) / np.sqrt(2 * np.pi)
                return np.array([weight * reject, weight * n / self.planned])

            integral, error = quad_vec(density, lo, hi, points=points, epsabs=1e-10, epsrel=1e-10)
            if not np.isfinite(error) or error > 1e-8:
                raise ArithmeticError("reassessment integration failed to converge")
        return ReassessmentPower(effects, early + integral[0],
                                 stopped * (self.interim + self.overrun) + self.planned * integral[1])
