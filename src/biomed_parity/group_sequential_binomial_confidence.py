"""Exact binomial confidence sets under alternative stopping orderings."""

from dataclasses import dataclass
from math import comb
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import xlog1py, xlogy
from scipy.stats import binom, hypergeom

from .group_sequential_binomial import _open_probability
from .group_sequential_binomial_inference import (
    _terminal_plan,
    _terminal_score,
    binomial_stagewise_confidence_interval,
    binomial_stagewise_median_estimate,
)


_ROOT_TOLERANCE = 4 * np.finfo(float).eps
_MIN_ROOT_STEP = np.finfo(float).tiny


@dataclass(frozen=True)
class BinomialTerminalConfidenceSet:
    """Ordered closed components of an exact binomial confidence set."""

    estimate: float
    intervals: tuple[tuple[float, float], ...]
    confidence_level: float
    ordering: str


def _terminal_counts(sizes, lower, upper, increments):
    """Yield a stopped count and its number of admissible prefixes."""
    paths = np.array([1], dtype=object)
    for index, (size, increment) in enumerate(zip(sizes, increments)):
        choices = np.array([comb(increment, count) for count in range(increment + 1)], dtype=object)
        paths = np.convolve(paths, choices)
        for count, frequency in enumerate(paths):
            if frequency and (index == len(sizes) - 1 or count <= lower[index] or count >= upper[index]):
                yield int(size), count, frequency
                paths[count] = 0


def _likelihood_crossings(size, count, observed_size, observed_count):
    estimate, observed_estimate = count / size, observed_count / observed_size
    smaller, larger = sorted((estimate, observed_estimate))
    count_difference = count - observed_count
    size_difference = size - observed_size
    constant = (xlogy(count, estimate) + xlog1py(size - count, -estimate)
                - xlogy(observed_count, observed_estimate)
                - xlog1py(observed_size - observed_count, -observed_estimate))

    def difference(probability):
        return (constant - xlogy(count_difference, probability)
                - xlog1py(size_difference - count_difference, -probability))

    # Equal signed roots must have the same sign. The only possible interior
    # turning point of the difference of unsigned deviances splits those domains.
    critical = count_difference / size_difference
    roots = []
    for left, right in ((0., smaller), (larger, 1.)):
        if left == right:
            continue
        knots = (left, critical, right) if left < critical < right else (left, right)
        for start, stop in zip(knots, knots[1:]):
            first, last = difference(start), difference(stop)
            if first == 0 and 0 < start < 1:
                roots.append(start)
            if (first < 0 < last) or (last < 0 < first):
                roots.append(brentq(difference, start, stop, xtol=_ROOT_TOLERANCE))
    return roots


def _ordering_breaks(ordering, sizes, counts, observed_size, observed_count):
    breaks = {0.: [], 1.: []}
    if ordering == "mle":
        return breaks
    for index, (size, count) in enumerate(zip(sizes, counts)):
        if size == observed_size:
            continue
        if count * observed_size == observed_count * size:
            cross = observed_count / observed_size
            points = (cross,) if 0 < cross < 1 else ()
        elif ordering == "score":
            if (count**2 * observed_size == observed_count**2 * size
                    or (size - count)**2 * observed_size == (observed_size - observed_count)**2 * size):
                continue
            first_scale, second_scale = np.sqrt(size), np.sqrt(observed_size)
            cross = ((count / first_scale - observed_count / second_scale)
                     * (first_scale + second_scale) / (size - observed_size))
            points = (cross,) if 0 < cross < 1 else ()
        else:
            points = _likelihood_crossings(int(size), int(count), observed_size, observed_count)
        for point in points:
            breaks.setdefault(point, []).append(index)
    merged = {0.: [], 1.: []}
    previous = -1.
    for point in sorted(breaks.keys() - {0., 1.}):
        if point - previous > _ROOT_TOLERANCE:
            previous = float(point)
            merged[previous] = []
        merged[previous].extend(breaks[point])
    return merged


def _split_bernstein(coefficients, fraction):
    """Return Bernstein coefficients to the left and right of a subdivision."""
    work = coefficients.copy()
    left = np.empty_like(work)
    right = np.empty_like(work)
    left[0], right[-1] = work[0], work[-1]
    for index in range(1, work.size):
        work = (1 - fraction) * work[:-1] + fraction * work[1:]
        left[index], right[-index - 1] = work[0], work[-1]
    return left, right


def _sign_changes(values):
    signs = values[values != 0] > 0
    return np.count_nonzero(signs[1:] != signs[:-1])


def _bernstein_roots(coefficients, value, left, right):
    """Locate interior zeros using the sign-variation bound in Bernstein form."""
    if _sign_changes(coefficients) <= 1:
        first, last = value(left), value(right)
        if (first < 0 < last) or (last < 0 < first):
            return [brentq(value, left, right, xtol=_MIN_ROOT_STEP, maxiter=200)]
        return []

    roots = []
    pending = [(coefficients, 0., 1.)]
    while pending:
        local, start, stop = pending.pop()
        if right <= start or stop <= left:
            continue
        changes = _sign_changes(local)
        if changes == 0:
            continue
        if changes == 1 and local[0] != 0 and local[-1] != 0:
            degree = local.size - 1
            indices = np.arange(local.size)

            def local_value(fraction):
                return np.sum(local * binom.pmf(indices, degree, fraction))

            fraction = brentq(local_value, 0., 1., xtol=_MIN_ROOT_STEP, maxiter=200)
            roots.append(start + fraction * (stop - start))
            continue
        middle = (start + stop) / 2
        if stop - start <= _ROOT_TOLERANCE:
            roots.append(middle)
            continue
        first, second = _split_bernstein(local, .5)
        if first[-1] == 0:
            roots.append(middle)
        pending.extend(((second, middle, stop), (first, start, middle)))
    return [root for root in roots if left < root < right]


def _closed_components(intervals):
    components = []
    for left, right in sorted(intervals):
        if components and left <= components[-1][1]:
            components[-1] = (components[-1][0], max(right, components[-1][1]))
        else:
            components.append((left, right))
    return tuple(components)


def binomial_terminal_confidence_set(
    sample_sizes: ArrayLike,
    lower_boundaries: ArrayLike,
    upper_boundaries: ArrayLike,
    *,
    stage: int,
    count: int,
    confidence_level: float = .95,
    alternative: Literal["two-sided", "lower", "upper"] = "two-sided",
    ordering: Literal["stagewise", "mle", "score", "signed_likelihood"] = "stagewise",
) -> BinomialTerminalConfidenceSet:
    """Invert exact inclusive stopping tails, retaining disconnected components.

    The one-sided alternatives impose the corresponding lower or upper bound.
    The two-sided set allocates equal error to both tails. Components can include
    a singleton at an ordering tie. At zero and one, the null distribution is
    deterministic. A zero two-sided confidence level gives the set of null
    probabilities at which the observed outcome is a median of the ranking.
    """
    if alternative not in ("two-sided", "lower", "upper"):
        raise ValueError("alternative must be two-sided, lower or upper")
    median = (alternative == "two-sided" and isinstance(confidence_level, Real)
              and not isinstance(confidence_level, (bool, np.bool_)) and confidence_level == 0)
    confidence_level = 0. if median else _open_probability(confidence_level, "confidence_level")
    if ordering == "stagewise":
        if median:
            bounds = binomial_stagewise_median_estimate(
                sample_sizes, lower_boundaries, upper_boundaries, stage=stage, count=count,
            )
            estimate = count / np.asarray(sample_sizes)[stage - 1]
            return BinomialTerminalConfidenceSet(float(estimate), ((bounds.lower, bounds.upper),), 0., ordering)
        interval = binomial_stagewise_confidence_interval(
            sample_sizes, lower_boundaries, upper_boundaries, stage=stage, count=count,
            confidence_level=confidence_level, alternative=alternative,
        )
        return BinomialTerminalConfidenceSet(
            interval.estimate, ((interval.lower, interval.upper),), confidence_level, ordering,
        )
    if ordering not in ("mle", "score", "signed_likelihood"):
        raise ValueError("ordering must be stagewise, mle, score or signed_likelihood")

    sizes, lower, upper, observed, increments = _terminal_plan(
        sample_sizes, lower_boundaries, upper_boundaries, stage, count,
    )
    observed_size, count = int(sizes[observed]), int(count)
    alpha = (1 - confidence_level) / (2 if alternative == "two-sided" else 1)
    stopped_sizes, stopped_counts, frequencies = zip(*_terminal_counts(sizes, lower, upper, increments))
    fractions = np.array([frequency / comb(size, successes)
                          for size, successes, frequency in zip(stopped_sizes, stopped_counts, frequencies)])
    stopped_sizes, stopped_counts = np.asarray(stopped_sizes), np.asarray(stopped_counts)
    final_size = int(sizes[-1])
    final_counts = np.arange(final_size + 1)
    # Conditional on the final count, a prefix count is hypergeometric.
    # The stopped fraction is constant across all sequences with that prefix count.
    conditional = fractions[:, None] * hypergeom.pmf(
        stopped_counts[:, None], final_size, final_counts, stopped_sizes[:, None],
    )
    breaks = _ordering_breaks(ordering, stopped_sizes, stopped_counts, observed_size, count)
    knots = sorted(breaks)

    def selected(probability, ties=()):
        if ordering == "mle":
            difference = stopped_counts * observed_size - count * stopped_sizes
        else:
            difference = (_terminal_score(stopped_counts, stopped_sizes, probability, ordering)
                          - _terminal_score(count, observed_size, probability, ordering))
        if ties:
            difference[list(ties)] = 0
        if alternative != "upper":
            yield difference >= 0
        if alternative != "lower":
            yield difference <= 0

    accepted = []
    if alternative == "upper" or count == 0:
        accepted.append((0., 0.))
    if alternative == "lower" or count == observed_size:
        accepted.append((1., 1.))
    for probability in knots[1:-1]:
        mass = fractions * binom.pmf(stopped_counts, stopped_sizes, probability)
        if all(mass[mask].sum() >= alpha for mask in selected(probability, breaks[probability])):
            accepted.append((probability, probability))

    for left, right in zip(knots, knots[1:]):
        midpoint = (left + right) / 2
        if not left < midpoint < right:
            continue
        masks = tuple(selected(midpoint))
        coefficients = tuple(conditional[mask].sum(axis=0) - alpha for mask in masks)

        def value(probability, tail):
            return np.sum(coefficients[tail] * binom.pmf(final_counts, final_size, probability))

        roots = tuple(set(_bernstein_roots(polynomial, lambda p: value(p, tail), left, right))
                      for tail, polynomial in enumerate(coefficients))
        cuts = sorted({left, right, *set().union(*roots)})
        for start, stop in zip(cuts, cuts[1:]):
            if all(value((start + stop) / 2, tail) >= 0 for tail in range(len(masks))):
                accepted.append((start, stop))
        for point in cuts[1:-1]:
            if all(point in root or value(point, tail) >= 0 for tail, root in enumerate(roots)):
                accepted.append((point, point))
    return BinomialTerminalConfidenceSet(count / observed_size, _closed_components(accepted), confidence_level, ordering)
