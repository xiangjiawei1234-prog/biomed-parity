"""Generate Canty–Davison, Rao–Wu and Preston survey bootstrap weights."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _numeric_vector
from .survey_jackknife import _codes
from .survey_replicates import SurveyReplicateDesign, svrepdesign


@dataclass(frozen=True)
class _SamplingGroup:
    rows: NDArray[np.intp]
    units: NDArray[np.intp]
    representatives: NDArray[np.intp]
    sampling_fraction: float
    population: float
    preceding_fraction: float


_DRAW_END = object()


def _labels(values, n, name):
    values = np.asarray(values, dtype=object)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError(f"{name} must have one row per observation and one column per supplied stage")
    return [_codes(column, n, name)[1] for column in values.T]


def _fpc_matrix(values, n, stages, fpctype):
    if fpctype not in ("fraction", "population"):
        raise ValueError("fpctype must be 'fraction' or 'population'")
    if values is None:
        return np.zeros((n, 0))
    values = np.asarray(values)
    if values.ndim == 0:
        values = np.full((n, 1), values.item())
    elif values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != n or not 1 <= values.shape[1] <= stages:
        raise ValueError("fpc must be scalar, row-aligned, or a row-by-stage matrix")
    if values.dtype.kind not in "iuf" or np.isnan(values).any():
        raise ValueError("fpc must contain real numbers")
    if fpctype == "fraction" and np.any((values < 0) | (values > 1)):
        raise ValueError("fpc fractions must be in [0, 1]")
    if fpctype == "population" and np.any((values < 1) | (values != np.floor(values))):
        raise ValueError("fpc population sizes must be positive integers or infinity")
    return values


def _sampling_groups(n, psu, strata, fpc, fpctype, method):
    identifiers = [np.arange(n)] if psu is None else _labels(psu, n, "psu")
    n_stages = len(identifiers)
    classifications = [np.zeros(n, dtype=int)] if strata is None else _labels(strata, n, "strata")
    if len(classifications) > n_stages:
        raise ValueError("strata cannot specify more stages than psu")
    if method == "subbootstrap" and fpc is not None:
        raise ValueError("subbootstrap supports with-replacement sampling only")
    population_info = _fpc_matrix(fpc, n, n_stages, fpctype)
    if n_stages > 1 and method == "mrbbootstrap" and fpc is None:
        warnings.warn("without fpc, mrbbootstrap uses only the first sampling stage", RuntimeWarning, stacklevel=3)
    if method != "rwyb" and (method != "mrbbootstrap" or fpc is None):
        identifiers = identifiers[:1]
    groups = []
    parent = [(0,)] * n
    preceding = np.ones(n)
    for i, unit in enumerate(identifiers):
        stage_strata = classifications[min(i, len(classifications) - 1)]
        members = {}
        for row, (ancestors, stratum) in enumerate(zip(parent, stage_strata, strict=True)):
            members.setdefault((*ancestors, stratum), []).append(row)
        parent = [(*ancestors, stratum, label) for ancestors, stratum, label in
                  zip(parent, stage_strata, unit, strict=True)]
        stage_groups = []
        for rows in members.values():
            row_index = np.asarray(rows, dtype=np.intp)
            unit_to_index = {}
            representatives = []
            codes = np.empty(len(rows), dtype=np.intp)
            for j, row in enumerate(rows):
                key = unit[row]
                if key not in unit_to_index:
                    unit_to_index[key] = len(unit_to_index)
                    representatives.append(row)
                codes[j] = unit_to_index[key]
            count = len(representatives)
            population, fraction = np.inf, 0.
            if i < population_info.shape[1]:
                values = population_info[row_index, i]
                value = values[0]
                if np.any(values != value):
                    raise ValueError("fpc must be constant within each sampling stratum at every stage")
                if fpctype == "population":
                    if value < count:
                        raise ValueError("fpc population size cannot be less than the number of sampled units")
                    population, fraction = value, count / value
                elif value > 0:
                    population, fraction = count / value, value
            stage_groups.append(_SamplingGroup(row_index, codes, np.asarray(representatives, dtype=np.intp),
                                               fraction, population, preceding[rows[0]]))
            preceding[row_index] *= fraction
        groups.append(stage_groups)
    return groups


def _indices(values, representatives, size, label):
    values = np.asarray(values)
    if values.shape != (size,) or values.dtype.kind not in "iu" or not np.isin(values, representatives).all():
        raise ValueError(f"{label} must give {size} eligible zero-based representative row indices")
    return np.searchsorted(representatives, values)


def _sample(group, size, generator, plan, *, replace, population_order=None):
    representatives = group.representatives
    count = len(representatives)
    if plan is None:
        if population_order is None:
            return generator.choice(count, size=size, replace=replace)
        slots = generator.choice(int(group.population), size=size, replace=False)
        return population_order[slots % count]
    draw = next(plan, _DRAW_END)
    if draw is _DRAW_END:
        raise ValueError("draws must supply one sample for every eligible group")
    indices = _indices(draw, representatives, size, "each draw")
    if population_order is not None:
        repeats, remainder = divmod(int(group.population), count)
        capacity = np.full(count, repeats, dtype=np.int64)
        capacity[population_order[:remainder]] += 1
        if np.any(np.bincount(indices, minlength=count) > capacity):
            raise ValueError("a draw exceeds the finite pseudo-population counts")
    elif not replace and np.unique(indices).size != size:
        raise ValueError("draws without replacement must not repeat a sampled unit")
    return indices


def _check_draw_end(plan):
    if plan is not None and next(plan, _DRAW_END) is not _DRAW_END:
        raise ValueError("draws contain extra samples beyond the eligible groups")


def _single_stage_factors(groups, plans, generator, method, permutations, n_rows):
    counts = np.array([len(group.representatives) for group in groups])
    if method == "subbootstrap" and np.any(counts < 2):
        raise ValueError("subbootstrap requires at least two sampled PSUs in every stratum")
    if method == "bootstrap" and np.all(counts == 1):
        raise ValueError("bootstrap requires at least one stratum with two or more sampled PSUs")
    if permutations is not None and len(permutations) != len(groups):
        raise ValueError("population_order must give one permutation per first-stage stratum")
    if permutations is None and any(plan is not None for plan in plans) and any(
        np.isfinite(group.population) for group in groups
    ):
        raise ValueError("finite-population bootstrap replay requires population_order")
    orders = []
    for i, (group, count) in enumerate(zip(groups, counts, strict=True)):
        order = None
        if np.isfinite(group.population) and group.population >= np.iinfo(np.int64).max:
            raise ValueError("fpc population sizes must fit in signed 64-bit integers")
        if permutations is not None:
            order = _indices(permutations[i], group.representatives, count, "each population permutation")
            if np.unique(order).size != count:
                raise ValueError("population_order must permute the sampled PSU representatives")
        elif np.isfinite(group.population):
            order = generator.permutation(count)
        orders.append(order if np.isfinite(group.population) else None)

    factors = np.empty((n_rows, len(plans)))
    for column, plan in enumerate(plans):
        for group, count, order in zip(groups, counts, orders, strict=True):
            size = count if method == "bootstrap" else count - 1
            sampled = _sample(group, size, generator, plan, replace=True, population_order=order)
            multiplicities = np.bincount(sampled, minlength=count)
            factors[group.rows, column] = (multiplicities[group.units] * count) / size
        _check_draw_end(plan)
    scale = len(plans) - 1
    if method == "bootstrap":
        scale *= 1 - np.mean(1 / counts)
    return factors, 1 / scale


def _preston_factors(stages, plans, generator, n_rows):
    factors = np.ones((n_rows, len(plans)))
    for replicate, plan in enumerate(plans):
        carried = np.ones(n_rows)
        for stage in stages:
            for group in stage:
                rows = group.rows
                count = len(group.representatives)
                half = count // 2
                if not half or carried[rows[0]] == 0:
                    carried[rows] = 0
                    continue
                sampled = _sample(group, half, generator, plan, replace=False)
                selected = np.isin(group.units, sampled)
                fraction = group.preceding_fraction * (1 - group.sampling_fraction)
                adjustment = np.sqrt(fraction * half / (count - half))
                factors[rows, replicate] += carried[rows] * adjustment * ((count / half) * selected - 1)
                carried[rows] *= np.sqrt(count / half) * selected
        _check_draw_end(plan)
    return factors


def as_svrepdesign(
    weights: ArrayLike,
    *,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    type: str = "bootstrap",
    fpc: ArrayLike | None = None,
    fpctype: str = "fraction",
    replicates: int | None = None,
    seed: int | np.random.Generator | None = None,
    draws: Sequence[Sequence[ArrayLike]] | None = None,
    population_order: Sequence[ArrayLike] | None = None,
    mse: bool = False,
) -> SurveyReplicateDesign:
    """Generate bootstrap replicate factors for a simple or stratified design.

    Canty–Davison (bootstrap) and Rao–Wu (subbootstrap) sample first-stage
    PSUs. Preston (mrbbootstrap) can resample successive nested stages when
    psu and fpc have multiple columns. Omitted PSU labels make each row its
    own PSU. FPC columns give within-stratum sampling fractions or population
    unit counts. Unspecified fractions are zero.

    Replicates default to 50 or the length of draws. To replay draws, specify
    each replicate's lists of samples in stage and first-appearance stratum
    order, skipping ineligible Preston groups. Within each sample, use the
    zero-based index of the earliest input row for each drawn unit. Finite
    Canty–Davison replay also needs the fixed permutation of PSU representatives
    that forms the cyclic pseudo-population for each first-stage stratum.
    """
    if type not in ("bootstrap", "subbootstrap", "mrbbootstrap"):
        raise ValueError("type must be 'bootstrap', 'subbootstrap' or 'mrbbootstrap'")
    if not isinstance(mse, (bool, np.bool_)):
        raise ValueError("mse must be Boolean")
    if draws is not None and seed is not None:
        raise ValueError("draws and seed are mutually exclusive")
    if population_order is not None and (type != "bootstrap" or fpc is None):
        raise ValueError("population_order applies only to finite-population bootstrap")
    weights = _numeric_vector(weights, "weights")
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("weights must be nonnegative with at least one positive value")
    if replicates is None:
        replicates = len(draws) if draws is not None else 50
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, Integral) or replicates < 2:
        raise ValueError("replicates must be an integer of at least two")
    if draws is not None and len(draws) != replicates:
        raise ValueError("draws must contain one plan per replicate")
    plans = [None] * replicates if draws is None else [iter(plan) for plan in draws]
    generator = np.random.default_rng(seed)
    n = len(weights)
    stages = _sampling_groups(n, psu, strata, fpc, fpctype, type)
    if type == "mrbbootstrap":
        factors = _preston_factors(stages, plans, generator, n)
        scale = 1.
    else:
        factors, scale = _single_stage_factors(stages[0], plans, generator, type, population_order, n)
    return svrepdesign(factors, weights, type=type, combined_weights=False, scale=scale, mse=mse)
