"""Antal–Tillé doubled-half bootstrap for one-stage survey designs."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from ._survival_inputs import _numeric_vector
from .survey_bootstrap import _sampling_groups
from .survey_replicates import SurveyReplicateDesign, svrepdesign


def _pair_marginals(probabilities):
    if len(probabilities) == 2:
        return np.ones(2)
    log_size = np.log1p(-probabilities) - np.log(probabilities)
    largest = int(log_size.argmax())
    sizes = np.exp(log_size - log_size[largest])
    margins = 2 * sizes / sizes.sum()
    if margins[largest] >= 1 - 8 * np.finfo(float).eps:
        rest = np.arange(len(sizes)) != largest
        sizes = np.exp(log_size[rest] - log_size[rest].max())
        margins[rest] = sizes / sizes.sum()
        margins[largest] = 1
    return margins


def _pair_weights(margins):
    """Recover pair probabilities proportional to the product of two weights."""
    largest = int(margins.argmax())
    other = np.arange(len(margins)) != largest
    limit = 0.25 / margins[largest]

    def scaled_root(value):
        return 2 * margins / (1 + np.sqrt(np.maximum(0, 1 - 4 * value * margins)))

    if limit * scaled_root(limit).sum() >= 1:
        normalizer = brentq(lambda v: v * scaled_root(v).sum() - 1, 0, limit, xtol=1e-15)
        return normalizer * scaled_root(normalizer)
    # At most one weight exceeds half the total. The larger quadratic
    # root must correspond to the largest inclusion probability.
    def balance(value):
        roots = scaled_root(value)
        return roots[other].sum() - roots[largest]

    normalizer = brentq(balance, 0, limit, xtol=1e-15)
    weights = normalizer * scaled_root(normalizer)
    weights[largest] = 1 - weights[other].sum()
    return weights


def _ordered_pair(margins, weights, rng):
    fixed = np.flatnonzero(margins == 1)
    if fixed.size:
        first = fixed[0]
        others = margins.copy()
        others[first] = 0
        second = rng.choice(len(margins), p=others / others.sum())
        return (first, second) if rng.random() < 0.5 else (second, first)
    first = rng.choice(len(margins), p=margins / margins.sum())
    others = weights.copy()
    others[first] = 0
    second = rng.choice(len(margins), p=others / others.sum())
    return first, second


def _factors(probabilities, replicates, rng):
    uncertain = np.flatnonzero(probabilities < 1)
    n = len(probabilities)
    if not uncertain.size:
        return np.ones((n, replicates))
    if uncertain.size == 1:
        raise ValueError("a stratum must have at least two noncertainty sampling units")
    margins = _pair_marginals(probabilities[uncertain])
    pair_weights = None if np.any(margins == 1) else _pair_weights(margins)
    factors = (rng.random((replicates, n)) < probabilities).astype(float)
    for draw in factors:
        omitted = np.flatnonzero(draw == 0)
        size = len(omitted)
        if size == 1:
            draw[omitted[0]] = 1
            if rng.random() < 0.5:
                zero, twice = _ordered_pair(margins, pair_weights, rng)
                draw[uncertain[zero]], draw[uncertain[twice]] = 0, 2
        elif size > 1:
            doubled = rng.choice(omitted, size // 2, replace=False)
            draw[doubled] = 2
            if size % 2:
                if rng.random() < 0.25:
                    draw[rng.choice(doubled)] = 3
                else:
                    draw[rng.choice(omitted[draw[omitted] == 0])] = 1
    return factors.T


def antal_tille_bootstrap_design(
    selection_probabilities: ArrayLike,
    *,
    unit_ids: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    replicates: int = 100,
    seed: int | np.random.Generator | None = None,
    mse: bool = False,
) -> SurveyReplicateDesign:
    """Build doubled-half replicates for a stratified single-stage WOR sample.

    Supply each sampled unit's inclusion probability, repeated across rows
    in that cluster. Omit unit_ids to treat each row as a distinct unit.
    Defaults use the inverse inclusion probabilities as sampling weights.
    Integer factors sum to the sampled unit count within each stratum and
    keep certainty units fixed. The returned variance scale is 1/replicates.
    """
    probabilities = _numeric_vector(selection_probabilities, "selection_probabilities")
    if np.any((probabilities <= 0) | (probabilities > 1)):
        raise ValueError("selection_probabilities must be greater than zero and at most one")
    n = len(probabilities)
    for labels, name in ((unit_ids, "unit_ids"), (strata, "strata")):
        if labels is not None and np.asarray(labels).shape not in ((n,), (n, 1)):
            raise ValueError(f"{name} must give a single sampling stage with one label per row")
    if weights is None:
        with np.errstate(over="ignore"):
            weights = 1 / probabilities
    else:
        weights = _numeric_vector(weights, "weights")
    if weights.shape != (n,) or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any():
        raise ValueError("weights must be finite and nonnegative with one value per row and at least one positive value")
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not isinstance(mse, (bool, np.bool_)):
        raise ValueError("mse must be Boolean")

    groups, = _sampling_groups(n, unit_ids, strata, None, "fraction", "antal-tille")
    rng = np.random.default_rng(seed)
    factors = np.ones((n, replicates))
    for group in groups:
        pi = probabilities[group.representatives]
        if not np.array_equal(probabilities[group.rows], pi[group.units]):
            raise ValueError("selection_probabilities must be constant within each sampled unit")
        factors[group.rows] = _factors(pi, replicates, rng)[group.units]
    return svrepdesign(factors, weights, type="other", scale=1 / replicates, combined_weights=False, mse=mse)
