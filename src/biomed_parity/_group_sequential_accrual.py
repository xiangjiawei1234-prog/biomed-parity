"""Minimum accrual for Gaussian stopping rules with mixed-sign drift."""

from math import sqrt
from numbers import Integral

import numpy as np


def _mixed_accrual(drift, power, target, baseline_enrollment, multiple, *,
                   probability_tolerance=2e-12, strength_tolerance=1e-12):
    """Find the first feasible continuous enrollment or integer multiple."""
    scale = np.max(np.abs(drift))
    direction = drift / scale
    discrete = multiple is not None
    strength_per_unit = scale * sqrt(multiple / baseline_enrollment) if discrete else None

    def strength(point):
        return sqrt(point) * strength_per_unit if discrete else point

    def evaluate(point):
        return power(direction * strength(point))

    def optimistic(first, last):
        # Increasing any coordinate can only help a path reach efficacy
        # before futility with fixed boundaries.
        shift = direction * strength(first)
        positive = direction > 0
        shift[positive] = np.inf if last is None else direction[positive] * strength(last)
        return power(shift)

    at_zero = evaluate(0)
    if at_zero >= target:
        raise ValueError("target power must exceed the efficacy probability at zero drift")
    last = 1
    for _ in range(160 if discrete else 80):
        at_last = evaluate(last)
        if at_last >= target or optimistic(last, None) + probability_tolerance < target:
            break
        last *= 2
    else:
        at_last = evaluate(last)

    pending = [(0, last, at_zero, at_last)]
    while pending:
        left, right, at_left, at_right = pending.pop()
        first = left if at_left >= target else None
        if first is None:
            if optimistic(left, right) + probability_tolerance < target:
                continue
            short = right - left <= (1 if discrete else strength_tolerance * max(1., right))
            if not short:
                middle = (left + right) // 2 if discrete else (left + right) / 2
                at_middle = evaluate(middle)
                pending.extend(((middle, right, at_middle, at_right), (left, middle, at_left, at_middle)))
                continue
            if at_right < target:
                continue
            first = right
        enrollment = int(multiple) * first if discrete else None
        with np.errstate(over="ignore", under="ignore"):
            multiplier = enrollment / baseline_enrollment if discrete else np.square(first / scale)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("the required accrual multiplier is outside the representable range")
        return float(multiplier), enrollment
    raise ValueError("the stopping boundaries cannot attain the target power within the enrollment search range")


def _bounded_design(project, target, baseline_enrollment, multiple, maximum):
    """Evaluate the actual design at every allowed size until one passes."""
    if multiple is None:
        raise ValueError("max_enrollment requires enrollment_multiple")
    if isinstance(maximum, bool) or not isinstance(maximum, Integral) or maximum < multiple:
        raise ValueError("max_enrollment must be an integer at least as large as enrollment_multiple")
    for n in range(int(multiple), int(maximum) + 1, int(multiple)):
        design = project(n / baseline_enrollment, n)
        if not np.isfinite(design.power):
            raise ValueError(f"power could not be evaluated at enrollment {n}")
        if design.power >= target:
            return design
    raise ValueError("no enrollment multiple attains the target power within max_enrollment")
