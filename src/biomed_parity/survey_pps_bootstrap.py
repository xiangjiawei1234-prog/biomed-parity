"""Rao–Wu–Yue–Beaumont bootstrap for PPSWOR and nested SRSWOR surveys."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from ._survival_inputs import _numeric_vector
from .survey_bootstrap import _indices, _sampling_groups
from .survey_replicates import SurveyReplicateDesign, svrepdesign


def _ppswor_factors(probabilities, counts):
    n, replicates = counts.shape
    uncertain = probabilities < 1
    adjusted = np.ones((n, replicates))
    if uncertain.any():
        pi = probabilities[uncertain, None]
        root = np.sqrt(1 - pi)
        # The common factor of two cancels and avoids halving tiny probabilities.
        raw = pi * (2 / (1 + root)) + (2 * n / (n - 1)) * root * counts[uncertain]
        adjusted[uncertain] = (raw / raw.sum(axis=0)) * uncertain.sum()
    return adjusted


def pps_bootstrap_design(
    inclusion_probabilities: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    ssu_probabilities: ArrayLike | None = None,
    ssu: ArrayLike | None = None,
    ssu_strata: ArrayLike | None = None,
    replicates: int | None = None,
    seed: int | np.random.Generator | None = None,
    draws: Sequence[Sequence[ArrayLike]] | None = None,
    allow_singletons: bool = True,
    mse: bool = False,
) -> SurveyReplicateDesign:
    """Generate replicate factors for one- or two-stage PPSWOR surveys.

    Supply first-order inclusion probabilities by row, constant within each
    sampled PSU. Supply ``ssu_probabilities`` to add a second stage of
    simple random sampling without replacement. They are conditional on
    selecting the parent PSU and constant within each of its SSU strata.
    ``ssu`` and ``ssu_strata`` identify the lower units and strata within
    each first-stage PSU. Omitted unit labels treat each row as a unit.
    Explicit analysis weights may differ within units. Default base weights
    are the reciprocals of the products of applicable selection probabilities.

    Each replicate draws n_h - 1 PSU representatives with replacement and
    uniform probability in a stratum of n_h sampled units at each stage.
    Fixed draws use zero-based first-row unit indices, with one sample per
    nonsingleton stratum in stage order and first-appearance order within
    each stage. Replicates default to 100 or len(draws). Noncertainty
    singleton strata are permitted only at the final stage when enabled.
    Certainty units contribute a factor of one at their sampling stage.

    Uses Beaumont and Émond (2022), equations (20), (21), (24), and section
    7. Variance uses scale 1 / replicates and centers on the replicate mean,
    or on the full-sample estimate if mse=True.
    """
    probabilities = _numeric_vector(inclusion_probabilities, "inclusion_probabilities")
    if np.any((probabilities <= 0) | (probabilities > 1)):
        raise ValueError("inclusion_probabilities must be in (0, 1]")
    n_rows = len(probabilities)
    nested = ssu_probabilities is not None
    if not nested and (ssu is not None or ssu_strata is not None):
        raise ValueError("ssu and ssu_strata require ssu_probabilities")
    if (psu is not None and np.ndim(psu) != 1) or (strata is not None and np.ndim(strata) != 1):
        raise ValueError("psu and strata must be vectors for a single-stage design" if not nested else
                         "psu and strata must be first-stage vectors when ssu_probabilities is supplied")
    if nested:
        fractions = _numeric_vector(ssu_probabilities, "ssu_probabilities")
        if fractions.shape != probabilities.shape or np.any((fractions <= 0) | (fractions > 1)):
            raise ValueError("ssu_probabilities must have one value in (0, 1] per row")
        if any(values is not None and np.shape(values) != (n_rows,) for values in (ssu, ssu_strata, psu, strata)):
            raise ValueError("each supplied unit or stratum vector must have one value per row")
        lower_units = np.arange(n_rows) if ssu is None else np.asarray(ssu, dtype=object)
        upper_units = np.arange(n_rows) if psu is None else np.asarray(psu, dtype=object)
        lower_strata = np.zeros(n_rows) if ssu_strata is None else np.asarray(ssu_strata, dtype=object)
        upper_strata = np.zeros(n_rows) if strata is None else np.asarray(strata, dtype=object)
        # The grouping helper's nested route checks stage-constant FPCs. The
        # first factor uses row-specific probabilities, not a first-stage FPC.
        with np.errstate(over="ignore"):
            stages = _sampling_groups(n_rows, np.column_stack((upper_units, lower_units)),
                                      np.column_stack((upper_strata, lower_strata)),
                                      np.column_stack((np.zeros(n_rows), fractions)), "fraction", "mrbbootstrap")
    else:
        stages = _sampling_groups(n_rows, psu, strata, None, "fraction", "bootstrap")
    if weights is None:
        overall_probability = probabilities * fractions if nested else probabilities
        with np.errstate(over="ignore", divide="ignore"):
            weights = 1 / overall_probability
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
    n_draws = sum(len(group.representatives) > 1 for stage in stages for group in stage)
    if draws is not None and any(len(plan) != n_draws for plan in draws):
        raise ValueError("each plan must supply one sample per nonsingleton stratum")

    rng = np.random.default_rng(seed)
    factors = np.ones((n_rows, replicates))
    draw_column = 0
    for stage, groups in enumerate(stages):
        for group in groups:
            representatives = group.representatives
            n = len(representatives)
            pi = probabilities[representatives]
            if stage == 0 and np.any(probabilities[group.rows] != pi[group.units]):
                raise ValueError("inclusion_probabilities must be constant within each PSU and stratum")
            if n == 1:
                probability = group.sampling_fraction if stage else pi[0]
                if probability < 1 and stage < len(stages) - 1:
                    raise ValueError("noncertainty singleton strata are not supported before the final stage")
                if probability < 1 and not allow_singletons:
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
            if stage:
                parent_probability = pi[0]
                fraction = group.sampling_fraction
                shrinkage = np.sqrt((1 - fraction) * (parent_probability / (2 - parent_probability)))
                # Compute 1 - shrinkage without cancellation near zero
                # conditional inclusion in a certainty PSU.
                baseline = ((2 * (1 - parent_probability) + parent_probability * fraction)
                            / (2 - parent_probability) / (1 + shrinkage))
                adjusted = baseline + (n / (n - 1)) * shrinkage * counts
                factors[group.rows] *= adjusted[group.units]
                continue
            factors[group.rows] *= _ppswor_factors(pi, counts)[group.units]
    return svrepdesign(factors, weights, type="bootstrap", combined_weights=False, scale=1 / replicates, mse=mse)
