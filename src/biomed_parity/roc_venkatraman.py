"""Rank-permutation comparisons of complete empirical ROC curves."""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata

from .roc import _binary_inputs
from .roc_thresholds import _resolve_direction


TieMethod = Literal["first", "last", "average", "min", "max", "random"]
UnpairedPrevalence = Literal["proc", "pooled"]


@dataclass(frozen=True)
class PairedROCPermutations:
    """Fixed swaps and unit-uniform rank jitter for paired observations."""

    swap: ArrayLike
    jitter_1: ArrayLike
    jitter_2: ArrayLike
    tie_breakers: tuple[ArrayLike, ArrayLike] | None = None


@dataclass(frozen=True)
class IndependentROCPermutations:
    """Fixed zero-based orders within the pooled controls and pooled cases."""

    control_order: ArrayLike
    case_order: ArrayLike
    jitter_1: ArrayLike
    jitter_2: ArrayLike
    tie_breakers: tuple[ArrayLike, ArrayLike] | None = None


@dataclass(frozen=True)
class VenkatramanROCResult:
    """Whole-curve statistic and its replayable permutation distribution."""

    statistic: float
    p_value: float
    permutation_statistics: NDArray[np.float64]
    paired: bool
    case_fraction: float | None

    @property
    def n_permutations(self) -> int:
        return len(self.permutation_statistics)


def _uniform_rows(values, width, name):
    matrix = np.asarray(values)
    if (matrix.ndim != 2 or matrix.shape[1] != width or not len(matrix)
            or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all()
            or np.any((matrix < 0) | (matrix > 1))):
        raise ValueError(f"{name} must contain unit-uniform rows of length {width}")
    return matrix.astype(float, copy=False)


def _pool_order(values, size, draws, name):
    order = np.asarray(values)
    if (order.shape != (draws, size) or order.dtype.kind not in "iu"
            or not np.all(np.sort(order, axis=1) == np.arange(size))):
        raise ValueError(f"{name} must contain a full zero-based ordering on each draw")
    return order


def _fixed_plans(permutations, paired, cases_1, cases_2, random_ties):
    expected = PairedROCPermutations if paired else IndependentROCPermutations
    if not isinstance(permutations, expected):
        raise ValueError(f"permutations must be {expected.__name__} for this comparison")
    jitter_1 = _uniform_rows(permutations.jitter_1, len(cases_1), "jitter_1")
    jitter_2 = _uniform_rows(permutations.jitter_2, len(cases_2), "jitter_2")
    count = len(jitter_1)
    if len(jitter_2) != count:
        raise ValueError("jitter arrays must have the same number of rows")
    if paired:
        swap = np.asarray(permutations.swap)
        if (swap.shape != jitter_1.shape or swap.dtype.kind not in "biu"
                or not np.isin(swap, (0, 1)).all()):
            raise ValueError("swap must supply one boolean or binary flag per observation and draw")
        plan = (swap.astype(bool, copy=False),)
    else:
        n_cases = int(cases_1.sum() + cases_2.sum())
        n_controls = len(cases_1) + len(cases_2) - n_cases
        plan = (
            _pool_order(permutations.control_order, n_controls, count, "control_order"),
            _pool_order(permutations.case_order, n_cases, count, "case_order"),
        )
    keys = permutations.tie_breakers
    if random_ties:
        if not isinstance(keys, (tuple, list)) or len(keys) != 2:
            raise ValueError("fixed random ties require a tie-breaker matrix for each sample")
        first = _uniform_rows(keys[0], len(cases_1), "first tie_breakers matrix")
        second = _uniform_rows(keys[1], len(cases_2), "second tie_breakers matrix")
        if len(first) != count + 1 or len(second) != count + 1:
            raise ValueError("tie_breakers must include an observed row, then one row per permutation")
        return count, (first[0], second[0]), zip(jitter_1, jitter_2, first[1:], second[1:], *plan, strict=True)
    if keys is not None:
        raise ValueError("tie_breakers apply only to ties_method='random'")
    no_keys = (None,) * count
    return count, (None, None), zip(jitter_1, jitter_2, no_keys, no_keys, *plan, strict=True)


def _generated_plans(rng, count, paired, cases_1, cases_2, random_ties):
    n_cases = int(cases_1.sum() + cases_2.sum())
    n_controls = len(cases_1) + len(cases_2) - n_cases
    for _ in range(count):
        a, b = rng.random(len(cases_1)), rng.random(len(cases_2))
        if paired:
            order = (rng.random(len(cases_1)) > 0.5,)
        else:
            order = (rng.permutation(n_controls), rng.permutation(n_cases))
        keys = (rng.random(len(cases_1)), rng.random(len(cases_2))) if random_ties else (None, None)
        yield a, b, *keys, *order


def _ranks(scores, method, keys):
    if method == "first":
        return rankdata(scores, method="ordinal")
    if method == "last":
        return rankdata(scores[::-1], method="ordinal")[::-1]
    if method == "random":
        rank = np.empty(len(scores), dtype=np.intp)
        rank[np.lexsort((keys, scores))] = np.arange(1, len(scores) + 1)
        return rank
    return rankdata(scores, method=method)


def _threshold_counts(ranks, cases):
    # A possibly half-integer rank joins the cumulative count at its ceiling.
    bins = np.ceil(ranks).astype(np.intp)
    positives = np.bincount(bins[cases], minlength=len(cases) + 1).cumsum()[1:]
    negatives = np.bincount(bins[~cases], minlength=len(cases) + 1).cumsum()[1:]
    return positives, negatives


def _paired_statistic(first, second, cases):
    positive_1, negative_1 = _threshold_counts(first, cases)
    positive_2, negative_2 = _threshold_counts(second, cases)
    return float(np.abs((positive_1 - negative_1) - (positive_2 - negative_2)).sum())


def _error_curve(ranks, cases, weight):
    positives, negatives = _threshold_counts(ranks, cases)
    fraction_cases = positives / positives[-1]
    fraction_controls = negatives / negatives[-1]
    mass = weight * fraction_cases + (1 - weight) * fraction_controls
    error = weight * fraction_cases + (1 - weight) * (1 - fraction_controls)
    support, inverse, counts = np.unique(mass, return_inverse=True, return_counts=True)
    if len(support) < 2:
        raise ValueError("the ranked ROC comparison needs at least two distinct interpolation points per curve")
    errors = np.bincount(inverse, weights=error) / counts
    return support, errors


def _interpolated(grid, support, error):
    above = np.searchsorted(support, grid, side="left")
    above = np.clip(above, 1, len(support) - 1)
    below = above - 1
    fraction = (grid - support[below]) / (support[above] - support[below])
    value = error[below] + (error[above] - error[below]) * fraction
    return np.where(grid == support[above], error[above], value)


def _independent_statistic(first, second, cases_1, cases_2, weight):
    grid_1, errors_1 = _error_curve(first, cases_1, weight)
    grid_2, errors_2 = _error_curve(second, cases_2, weight)
    grid = np.union1d(grid_1, grid_2)
    grid = grid[(grid >= max(grid_1[0], grid_2[0])) & (grid <= min(grid_1[-1], grid_2[-1]))]
    gap = np.abs(_interpolated(grid, grid_1, errors_1) - _interpolated(grid, grid_2, errors_2))
    terms = (gap[1:] + gap[:-1]) * np.diff(grid) / 2
    return float(np.add.accumulate(terms)[-1]) if len(terms) else 0.


def _redistribute(first, second, cases_1, cases_2, control_order, case_order):
    output_1, output_2 = np.empty_like(first), np.empty_like(second)
    for labels_1, labels_2, order in ((~cases_1, ~cases_2, control_order), (cases_1, cases_2, case_order)):
        pooled = np.r_[first[labels_1], second[labels_2]][order]
        cut = int(labels_1.sum())
        output_1[labels_1], output_2[labels_2] = pooled[:cut], pooled[cut:]
    return output_1, output_2


def venkatraman_roc_test(
    labels: ArrayLike,
    scores_1: ArrayLike,
    scores_2: ArrayLike,
    *,
    labels_2: ArrayLike | None = None,
    paired: bool | None = None,
    direction_1: Literal["<", ">", "auto"] = "<",
    direction_2: Literal["<", ">", "auto"] = "<",
    ties_method: TieMethod = "first",
    unpaired_prevalence: UnpairedPrevalence = "proc",
    n_permutations: int | None = None,
    random_state: int | np.random.Generator | None = None,
    permutations: PairedROCPermutations | IndependentROCPermutations | None = None,
) -> VenkatramanROCResult:
    """Compare two complete, empirical binary ROC curves by permutation.

    One label vector implies subject-paired inputs unless paired is set.
    Scores are ranked in ascending raw order, as in pROC. Curve directions
    are used only to diagnose differently oriented scores.

    By default, 2,000 permutations are generated and the p-value is the
    fraction at least as large as the observed statistic. Fixed plans
    supply unit-uniform jitter and either paired swap flags or independent
    pool permutations. For random ties the two tie-breaker matrices put
    the observed keys first, followed by one row per permutation.

    For independent samples, the pROC-compatible weight divides the pooled
    case count by twice the first sample size. The pooled option divides by
    the combined sample size.
    """
    is_paired = labels_2 is None if paired is None else paired
    if not isinstance(is_paired, (bool, np.bool_)):
        raise ValueError("paired must be boolean")
    labels_1, first = _binary_inputs(labels, scores_1)
    labels_2, second = _binary_inputs(labels_1 if labels_2 is None else labels_2, scores_2)
    cases_1, cases_2 = labels_1 == 1, labels_2 == 1
    if any(not np.any(group) or np.all(group) for group in (cases_1, cases_2)):
        raise ValueError("each ROC sample must contain cases and controls")
    if is_paired and not np.array_equal(cases_1, cases_2):
        raise ValueError("paired curves must have identical labels in subject order")
    direction_1 = _resolve_direction(cases_1, first, direction_1)
    direction_2 = _resolve_direction(cases_2, second, direction_2)
    if direction_1 != direction_2:
        warn("Venkatraman's test uses ascending ranks even for curves with different directions", stacklevel=2)
    if ties_method not in ("first", "last", "average", "min", "max", "random"):
        raise ValueError("ties_method must be first, last, average, min, max, or random")
    if unpaired_prevalence not in ("proc", "pooled"):
        raise ValueError("unpaired_prevalence must be 'proc' or 'pooled'")
    if n_permutations is not None and (
            not isinstance(n_permutations, Integral) or isinstance(n_permutations, bool) or n_permutations < 1):
        raise ValueError("n_permutations must be a positive integer")

    random_ties = ties_method == "random"
    if permutations is None:
        count = 2000 if n_permutations is None else int(n_permutations)
        rng = np.random.default_rng(random_state)
        keys = (rng.random(len(first)), rng.random(len(second))) if random_ties else (None, None)
        plans = _generated_plans(rng, count, is_paired, cases_1, cases_2, random_ties)
    else:
        if random_state is not None:
            raise ValueError("permutations and random_state are mutually exclusive")
        count, keys, plans = _fixed_plans(permutations, is_paired, cases_1, cases_2, random_ties)
        if n_permutations is not None and count != n_permutations:
            raise ValueError("n_permutations must match the supplied plans")
    first, second = _ranks(first, ties_method, keys[0]), _ranks(second, ties_method, keys[1])

    case_fraction = None
    if is_paired:
        def statistic(a, b):
            return _paired_statistic(a, b, cases_1)
    else:
        denominator = 2 * len(first) if unpaired_prevalence == "proc" else len(first) + len(second)
        case_fraction = int(cases_1.sum() + cases_2.sum()) / denominator

        def statistic(a, b):
            return _independent_statistic(a, b, cases_1, cases_2, case_fraction)

    observed = statistic(first, second)
    results = np.empty(count)
    for i, (jitter_1, jitter_2, keys_1, keys_2, *order) in enumerate(plans):
        a, b = first + jitter_1 - 0.5, second + jitter_2 - 0.5
        if is_paired:
            # The measurement crossing to the other sample keeps its
            # original rank, while the measurement staying put gets jitter.
            swap = order[0]
            a, b = np.where(swap, second, a), np.where(swap, first, b)
        else:
            a, b = _redistribute(a, b, cases_1, cases_2, *order)
        results[i] = statistic(_ranks(a, ties_method, keys_1), _ranks(b, ties_method, keys_2))
    return VenkatramanROCResult(observed, float(np.mean(results >= observed)), results, bool(is_paired), case_fraction)
