"""Rao–Wu–Yue–Beaumont bootstrap for multistage complex surveys."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from ._survival_inputs import _numeric_vector
from .survey_bootstrap import _check_draw_end, _indices, _sampling_groups
from .survey_pps_bootstrap import _ppswor_factors
from .survey_replicates import SurveyReplicateDesign, svrepdesign


_METHODS = {"SRSWR", "SRSWOR", "PPSWR", "PPSWOR", "POISSON"}
_WITH_REPLACEMENT = {"SRSWR", "PPSWR"}


def _stage_matrix(values, name, dtype=None):
    values = np.asarray(values, dtype=dtype)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.size:
        raise ValueError(f"{name} must be a nonempty row-by-stage matrix or single-stage vector")
    return values


def _poisson_factors(pi, replicates, rng, replay):
    uncertain = pi < 1
    values = np.ones((len(pi), replicates))
    delta = (1 - pi[uncertain])[:, None]
    if replay is None:
        values[uncertain] = rng.gamma(1 / delta, delta, size=(len(delta), replicates))
    else:
        replay = np.asarray(replay)
        if (replay.shape != (replicates, len(delta)) or replay.dtype.kind not in "iuf"
                or not np.isfinite(replay).all() or np.any(replay < 0)):
            raise ValueError("each Poisson draw must give one finite nonnegative Gamma value per noncertainty unit")
        values[uncertain] = replay.T
    return values


def rwyb_bootstrap_design(
    unit_ids: ArrayLike,
    selection_probabilities: ArrayLike,
    *,
    strata: ArrayLike | None = None,
    sampling_methods: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    replicates: int | None = None,
    seed: int | np.random.Generator | None = None,
    draws: Sequence[Sequence[ArrayLike]] | None = None,
    allow_final_stage_singletons: bool = True,
    mse: bool = False,
    convention: str = "beaumont_emond",
) -> SurveyReplicateDesign:
    """Construct replicate weights for nested stratified sampling stages.

    Matrices are observation by stage. For SRSWOR, PPSWOR and Poisson,
    supply conditional inclusion probabilities; for SRSWR and PPSWR,
    supply the stratum sample size times the probability of each original
    draw, and use a separate unit ID for each draw occurrence. Default base
    weights are the reciprocals of the row products. Only SRSWR allows
    missing probabilities when explicit base weights are supplied.

    Default sampling is PPSWOR. Supply one method per stage, or an
    observation-by-stage matrix with the method constant within each
    conditional sampling stratum. The "beaumont_emond"
    convention uses the article's variance for with-replacement sampling.
    "svrep_0.9.2" reproduces the package's PPSWR correction and uses the
    product of supplied probabilities to shrink factors at later stages.

    Each fixed replicate plan contains one entry per active stratum,
    ordered by stage and then by first row. A nonsingleton non-Poisson
    stratum uses n - 1 sampled zero-based representative row indices.
    A Poisson stratum uses the realized Gamma factors for its noncertainty
    units, in first-appearance order. Certainty-only Poisson cells and
    other singleton strata need no entry.
    """
    unit_ids = _stage_matrix(unit_ids, "unit_ids", object)
    probabilities = _stage_matrix(selection_probabilities, "selection_probabilities")
    if probabilities.shape != unit_ids.shape or probabilities.dtype.kind not in "iuf":
        raise ValueError("selection_probabilities must be real and match the shape of unit_ids")
    probabilities = probabilities.astype(float, copy=False)
    n_rows, n_stages = unit_ids.shape
    if strata is not None:
        strata = _stage_matrix(strata, "strata", object)
        if strata.shape != unit_ids.shape:
            raise ValueError("strata must match the shape of unit_ids")
    methods = np.asarray(["PPSWOR"] * n_stages if sampling_methods is None else sampling_methods, dtype=object)
    if n_stages == 1 and methods.shape == (n_rows,):
        methods = methods[:, None]
    if methods.shape not in ((n_stages,), unit_ids.shape) or any(
        not isinstance(method, str) or method.upper() not in _METHODS for method in methods.flat
    ):
        raise ValueError("sampling_methods must give SRSWR, SRSWOR, PPSWR, PPSWOR or Poisson by stage or by row and stage")
    methods = np.broadcast_to(np.char.upper(methods.astype(str)), unit_ids.shape)
    if convention not in ("beaumont_emond", "svrep_0.9.2"):
        raise ValueError("convention must be 'beaumont_emond' or 'svrep_0.9.2'")
    compatible = convention == "svrep_0.9.2"
    for stage in range(n_stages):
        for method in np.unique(methods[:, stage]):
            pi = probabilities[methods[:, stage] == method, stage]
            optional_probabilities = method == "SRSWR" and weights is not None
            if optional_probabilities:
                pi = pi[~np.isnan(pi)]
            below_minimum = pi < 0 if optional_probabilities else pi <= 0
            if (not np.isfinite(pi).all() or below_minimum.any()
                    or ((compatible or method not in _WITH_REPLACEMENT) and np.any(pi > 1))):
                raise ValueError(f"invalid selection_probabilities for stage {stage + 1} ({method})")
    if weights is None:
        with np.errstate(over="ignore", divide="ignore"):
            weights = 1 / probabilities.prod(axis=1)
    else:
        weights = _numeric_vector(weights, "weights")
    if weights.shape != (n_rows,) or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any():
        raise ValueError("weights must be finite and nonnegative with one value per row and at least one positive value")
    if not isinstance(allow_final_stage_singletons, (bool, np.bool_)) or not isinstance(mse, (bool, np.bool_)):
        raise ValueError("allow_final_stage_singletons and mse must be Boolean")
    if draws is not None and seed is not None:
        raise ValueError("draws and seed are mutually exclusive")
    if replicates is None:
        replicates = 100 if draws is None else len(draws)
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if draws is not None and len(draws) != replicates:
        raise ValueError("draws must contain one plan per replicate")
    stages = _sampling_groups(n_rows, unit_ids, strata, None, "fraction", "rwyb")
    for stage, groups in enumerate(stages):
        for group in groups:
            block = methods[group.rows, stage]
            if np.any(block != block[0]):
                raise ValueError(f"sampling_methods must be constant within each conditional stratum at stage {stage + 1}")
    plans = None if draws is None else [iter(plan) for plan in draws]
    rng = np.random.default_rng(seed)
    factors = np.ones((n_rows, replicates))
    # q = 1 minus the cumulative diagonal relative variance. For consecutive
    # without-replacement stages this is the product of inclusion probabilities.
    q = np.ones(n_rows)
    for stage, groups in enumerate(stages):
        for group in groups:
            rows, representatives = group.rows, group.representatives
            method = methods[rows[0], stage]
            pi = probabilities[representatives, stage]
            unit_probabilities = pi[group.units]
            n = len(pi)
            if not np.array_equal(probabilities[rows, stage], unit_probabilities, equal_nan=True):
                raise ValueError("selection_probabilities must be constant within each sampling unit")
            if method == "SRSWOR" and np.any(pi != pi[0]):
                raise ValueError("SRSWOR probabilities must be constant within each sampling stratum")
            if method in _WITH_REPLACEMENT and np.any(pi > n):
                raise ValueError("a with-replacement probability multiplied by the stratum sample size cannot exceed it")
            if n == 1 and method != "POISSON" and pi[0] != 1:
                if stage + 1 != n_stages or not allow_final_stage_singletons:
                    raise ValueError(f"noncertainty singleton stratum at stage {stage + 1}")
            parent_q = q[rows[0]]
            if compatible and not np.isfinite(parent_q):
                raise ValueError("svrep_0.9.2 requires finite probabilities in stages preceding nested sampling")
            if compatible or method not in _WITH_REPLACEMENT:
                q[rows] *= unit_probabilities
            elif n > 1:
                q[rows] = 0
            needs_draw = (pi < 1).any() if method == "POISSON" else n > 1
            if not needs_draw:
                continue
            replay = None
            if plans is not None:
                try:
                    replay = [next(plan) for plan in plans]
                except StopIteration:
                    raise ValueError("each draw plan must contain one entry per active stratum") from None
            if method == "POISSON":
                preliminary = _poisson_factors(pi, replicates, rng, replay)
            else:
                if replay is None:
                    counts = rng.multinomial(n - 1, np.full(n, 1 / n), size=replicates).T
                else:
                    counts = np.column_stack([
                        np.bincount(_indices(entry, representatives, n - 1, "each draw"), minlength=n)
                        for entry in replay
                    ])
                if method == "PPSWOR":
                    preliminary = _ppswor_factors(pi, counts)
                else:
                    preliminary = (n / (n - 1)) * counts
                    if method == "SRSWOR" or (compatible and method == "PPSWR"):
                        root = np.sqrt(1 - pi[:, None])
                        preliminary = pi[:, None] / (1 + root) + root * preliminary
            shrinkage = np.sqrt(parent_q / (2 - parent_q))
            baseline = 2 * (1 - parent_q) / ((2 - parent_q) * (1 + shrinkage))
            factors[rows] *= (baseline + shrinkage * preliminary)[group.units]
    if plans is not None:
        for plan in plans:
            _check_draw_end(plan)
    return svrepdesign(factors, weights, type="bootstrap", combined_weights=False, scale=1 / replicates, mse=mse)
