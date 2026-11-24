"""Rao–Wu–Yue–Beaumont bootstrap for single-stage PPSWOR surveys."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from ._survival_inputs import _numeric_vector
from .survey_bootstrap import _indices, _sampling_groups
from .survey_replicates import SurveyReplicateDesign, svrepdesign


def pps_bootstrap_design(
    inclusion_probabilities: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    replicates: int | None = None,
    seed: int | np.random.Generator | None = None,
    draws: Sequence[Sequence[ArrayLike]] | None = None,
    allow_singletons: bool = True,
    mse: bool = False,
) -> SurveyReplicateDesign:
    """Generate replicate factors for stratified unequal-probability sampling without replacement.

    Supply first-order inclusion probabilities by row, constant within each
    sampled PSU. The default base weight is their reciprocal. Explicit case
    weights may differ within a PSU, whose rows share a replicate factor.
    Omit psu to treat each row as a unit, or strata for one stratum.

    Each replicate draws n_h - 1 PSU representatives with replacement and
    uniform probability in a stratum of n_h sampled PSUs. Fixed draws use
    zero-based first-row PSU indices, with one sample per nonsingleton
    stratum in first-appearance order. Replicates default to 100 or len(draws).
    Certainty PSUs and permitted singleton strata have factors of one.

    Uses Beaumont and Émond (2022), equations (21) and (24). Variance uses
    scale 1 / replicates and centers on the replicate mean, or on the
    full-sample estimate if mse=True.
    """
    probabilities = _numeric_vector(inclusion_probabilities, "inclusion_probabilities")
    if np.any((probabilities <= 0) | (probabilities > 1)):
        raise ValueError("inclusion_probabilities must be in (0, 1]")
    if weights is None:
        with np.errstate(over="ignore"):
            weights = 1 / probabilities
    else:
        weights = _numeric_vector(weights, "weights")
    if weights.shape != probabilities.shape or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any():
        raise ValueError("weights must be finite and nonnegative with one value per row and at least one positive value")
    if not isinstance(allow_singletons, (bool, np.bool_)) or not isinstance(mse, (bool, np.bool_)):
        raise ValueError("allow_singletons and mse must be Boolean")
    if draws is not None and seed is not None:
        raise ValueError("draws and seed are mutually exclusive")
    if replicates is None:
        replicates = 100 if draws is None else len(draws)
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if draws is not None and len(draws) != replicates:
        raise ValueError("draws must contain one plan per replicate")
    if (psu is not None and np.ndim(psu) != 1) or (strata is not None and np.ndim(strata) != 1):
        raise ValueError("psu and strata must be vectors for a single-stage design")

    n_rows = len(probabilities)
    groups, = _sampling_groups(n_rows, psu, strata, None, "fraction", "bootstrap")
    n_draws = sum(len(group.representatives) > 1 for group in groups)
    if draws is not None and any(len(plan) != n_draws for plan in draws):
        raise ValueError("each plan must supply one sample per nonsingleton stratum")

    rng = np.random.default_rng(seed)
    factors = np.ones((n_rows, replicates))
    draw_column = 0
    for group in groups:
        representatives = group.representatives
        n = len(representatives)
        pi = probabilities[representatives]
        if np.any(probabilities[group.rows] != pi[group.units]):
            raise ValueError("inclusion_probabilities must be constant within each PSU and stratum")
        if n == 1:
            if not allow_singletons and pi[0] < 1:
                raise ValueError("noncertainty singleton strata require allow_singletons=True")
            continue
        if draws is None:
            counts = rng.multinomial(n - 1, np.full(n, 1 / n), size=replicates).T
        else:
            counts = np.column_stack([
                np.bincount(_indices(plan[draw_column], representatives, n - 1, "each draw"), minlength=n)
                for plan in draws
            ])
        draw_column += 1
        uncertain = pi < 1
        if uncertain.any():
            root = np.sqrt(1 - pi[uncertain])[:, None]
            # Rationalize twice the raw factor to avoid cancellation near
            # zero inclusion probability. The factor of two cancels below.
            raw = pi[uncertain, None] * (2 / (1 + root)) + (2 * n / (n - 1)) * root * counts[uncertain]
            adjusted = np.ones((n, replicates))
            adjusted[uncertain] = (raw / raw.sum(axis=0)) * uncertain.sum()
            factors[group.rows] = adjusted[group.units]
    return svrepdesign(factors, weights, type="bootstrap", combined_weights=False, scale=1 / replicates, mse=mse)
