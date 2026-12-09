"""Inversion of the greedy exact binomial spending boundaries."""

import numpy as np
from scipy.stats import beta

from .group_sequential_binomial import (
    _increment_masses,
    _integer_efficacy_path,
    _integer_efficacy_thresholds,
    _stage_count_probabilities,
)


def _bracket_rejection(rejects, low, high, tolerance, max_iterations):
    for _ in range(max_iterations):
        mid = low + (high - low) / 2
        if mid == low or mid == high:
            break
        if rejects(mid):
            high = mid
        else:
            low = mid
        if high - low <= tolerance:
            break
    return low, high


def _last_accepted_probability(sizes, budget, count, tolerance, max_iterations):
    if count == sizes[-1]:
        return 1.
    edge = np.sqrt(np.finfo(float).eps)
    if _integer_efficacy_thresholds(_increment_masses(sizes, 1 - edge), budget)[0][-1] < count:
        return 1.

    # The marginal probability bounds the cumulative crossing probability from
    # below for a boundary at count. An incremental budget can pay for that
    # boundary by itself when its marginal probability is sufficiently small.
    left = np.clip(beta.isf(budget[-1], count + 1, sizes[-1] - count) - tolerance, edge, 1 - edge)
    incremental = np.diff(budget, prepend=0)
    possible = (sizes > count) & (incremental > 0)
    marginal = beta.isf(incremental[possible], count + 1, sizes[possible] - count)
    right = np.clip(np.min(marginal, initial=1.) + tolerance, left, 1 - edge)

    increments = np.diff(sizes, prepend=0)
    support = [np.arange(size + 1) for size in increments]
    no_upper = sizes + 1
    event_time = {}

    def next_event(boundaries, probability):
        cut = right
        for index, boundary in enumerate(boundaries):
            if boundary + 1 >= sizes[index]:
                continue
            end = index + 1
            candidate = (*boundaries[:index], boundary + 1)
            if candidate not in event_time:
                def within_budget(p):
                    masses = _stage_count_probabilities(
                        increments[:end], support[:end], candidate, no_upper[:end], p, 0,
                    )
                    return sum(mass[:rejected].sum() for mass, _, rejected, _ in masses) <= budget[index]

                if within_budget(right):
                    event_time[candidate] = _bracket_rejection(
                        within_budget, probability, right, tolerance / 4, max_iterations,
                    )[1]
                else:
                    event_time[candidate] = np.inf
            cut = min(cut, max(event_time[candidate], probability))
        return cut

    probability = float(left)
    supremum = probability
    while probability < right:
        boundaries, _ = _integer_efficacy_thresholds(_increment_masses(sizes, probability), budget)
        cut = next_event(boundaries, probability)
        if boundaries[-1] < count:
            supremum = cut
        # Recompute the complete greedy path after each event. An earlier
        # boundary increase may decrease a later boundary by spending more.
        probability = min(right, max(np.nextafter(probability, right), cut + tolerance / 8))
    return supremum


def _hull_probability_limits(sizes, counts, budget, tolerance, max_iterations):
    return np.array([
        _last_accepted_probability(sizes[:end], budget[:end], count, tolerance, max_iterations)
        for end, count in enumerate(counts, start=1)
    ])


def _hull_repeated_pvalues(masses, counts, spend_at, low, high, log_tolerance, max_iterations):
    first, last = np.log(low), np.log(high)
    maximum = spend_at(high)
    estimate = np.full(len(counts), low)
    events = {}
    step = log_tolerance / 4
    current = first
    while current < last:
        boundaries, _, required = _integer_efficacy_path(masses, spend_at(np.exp(current)))
        cut = last
        for index in np.flatnonzero(required <= maximum):
            prefix = tuple(boundaries[:index + 1])
            if prefix not in events:
                def affordable(log_alpha):
                    return spend_at(np.exp(log_alpha))[index] >= required[index]

                events[prefix] = _bracket_rejection(affordable, current, last, step, max_iterations)[1]
            cut = min(cut, max(current, events[prefix]))
        estimate[counts > boundaries] = high if cut == last else np.exp(cut)
        # Later bounds can drop at a jump because its earlier prefix changed.
        current = min(last, max(np.nextafter(current, last), cut + step / 2))
    return estimate
