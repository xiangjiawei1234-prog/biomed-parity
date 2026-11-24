"""Continuous penalty selection for binary logistic models."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize, minimize_scalar

from .rms_logistic import PenalizedLogisticFit, _finite_array
from .rms_penalty import PenaltyCriterion, PenaltyNullModel, trace_logistic_penalties


@dataclass(frozen=True)
class LogisticPenaltyOptimization:
    """Selected penalty, fitted model, score, and search diagnostics."""

    penalty: float | dict[str, float]
    effective_df: float
    likelihood_ratio: float
    criterion: PenaltyCriterion
    objective: float
    best_fit: PenalizedLogisticFit
    adjusted_covariance: NDArray[np.float64]
    null_model: PenaltyNullModel
    target_df: float | None
    n_evaluations: int
    at_boundary: bool


def _search_inputs(penalty, bounds, complex_more):
    names = tuple(penalty) if isinstance(penalty, Mapping) else ()
    if isinstance(penalty, Mapping) and not names:
        raise ValueError("named penalty starts must contain at least one term type")
    raw_start = list(penalty.values()) if names else [penalty]
    start = _finite_array(raw_start, "penalty starts")
    if start.shape != (len(raw_start),):
        raise ValueError("each penalty start must be a scalar")
    if isinstance(bounds, Mapping):
        if not names or set(bounds) != set(names):
            raise ValueError("named bounds must specify exactly the named penalty terms")
        limits = _finite_array([bounds[name] for name in names], "bounds")
    else:
        limits = _finite_array(bounds, "bounds")
        if limits.shape != (2,):
            raise ValueError("bounds must contain a lower and upper limit")
        limits = np.broadcast_to(limits, (len(start), 2))
    if limits.shape != (len(start), 2) or np.any(limits[:, 0] < 0) or np.any(limits[:, 1] < limits[:, 0]):
        raise ValueError("penalty bounds must be finite, nonnegative, and ordered")
    lower, upper = limits.T
    if np.any((start < lower) | (start > upper)):
        raise ValueError("penalty starts must fall within bounds")
    if names and complex_more:
        if np.any(start[1:] < start[:-1]):
            raise ValueError("named penalty starts must be nondecreasing when complex_more is true")
        lower = np.maximum.accumulate(lower)
        upper = np.minimum.accumulate(upper[::-1])[::-1]
    return names, start, lower, upper


def _scalar_search(evaluate, start, lower, upper, criterion, target, df_tolerance):
    lo, hi, initial = np.log1p([lower, upper, start])
    raw_points = np.clip(np.expm1(np.linspace(lo, hi, 49)), lower, upper)
    raw_points = np.unique(np.r_[lower, raw_points, np.clip(start, lower, upper), upper])
    points = np.log1p(raw_points)

    def sample(point):
        return evaluate(float(np.clip(np.expm1(point), lower, upper)))

    def score(trial):
        return -np.inf if trial is None else getattr(trial, criterion)[0]

    trials = [evaluate(penalty) for penalty in raw_points]
    if target is not None:
        def difference(point):
            trial = sample(point)
            return np.nan if trial is None else trial.effective_df[0] - target

        differences = np.array([np.nan if trial is None else trial.effective_df[0] - target for trial in trials])
        roots = [trial for trial, residual in zip(trials, differences, strict=True)
                 if abs(residual) <= df_tolerance]
        for a, b, fa, fb in zip(points[:-1], points[1:], differences[:-1], differences[1:], strict=True):
            if np.isfinite(fa) and np.isfinite(fb) and fa != 0 and fb != 0 and np.signbit(fa) != np.signbit(fb):
                try:
                    root = sample(brentq(difference, a, b, xtol=1e-13))
                except ValueError:
                    continue
                if root is not None and abs(root.effective_df[0] - target) <= df_tolerance:
                    roots.append(root)
        if not roots:
            absolute = np.abs(differences)
            for index in range(1, len(points) - 1):
                if absolute[index] < min(absolute[index - 1], absolute[index + 1]):
                    # The effective DF may touch the target at a turning point.
                    result = minimize_scalar(lambda point: abs(difference(point)), method="bounded",
                                             bounds=(points[index - 1], points[index + 1]),
                                             options={"xatol": 1e-13})
                    if abs(difference(result.x)) <= df_tolerance:
                        roots.append(sample(result.x))
        if not roots:
            raise ValueError("target_df was not attained within the penalty bounds")
        return min(roots, key=lambda trial: abs(np.log1p(_path_strength(trial)) - initial))

    scores = np.array([score(trial) for trial in trials])
    candidates = [trial for trial in trials if np.isfinite(score(trial))]
    for index, current in enumerate(scores):
        left, right = max(index - 1, 0), min(index + 1, len(points) - 1)
        before, after = scores[left], scores[right]
        if current >= max(before, after) and current > min(before, after) and points[left] < points[right]:
            result = minimize_scalar(lambda point: -score(sample(point)), method="bounded",
                                     bounds=(points[left], points[right]), options={"xatol": 1e-10})
            trial = sample(result.x)
            if np.isfinite(score(trial)):
                candidates.append(trial)
    if not candidates:
        raise ValueError(f"no penalty candidate has a finite {criterion} score")
    return max(candidates, key=score)


def _path_strength(trial):
    # Named DF paths are normalized so that the largest multiplier equals the path strength.
    return float(np.max(trial.penalties[0]))


def _named_search(evaluate, start, lower, upper, criterion, complex_more):
    lo, hi = np.log1p(lower), np.log1p(upper)
    initial = np.log1p(start)
    free = hi > lo

    def expand(vector):
        point = lo.copy()
        point[free] = vector
        return np.clip(np.expm1(point), lower, upper)

    def score(vector):
        trial = evaluate(expand(vector))
        return -np.inf if trial is None else getattr(trial, criterion)[0]

    constraints = ()
    if complex_more:
        differences = np.diff(np.eye(len(start)), axis=0)
        fixed_part = differences[:, ~free] @ lo[~free]
        free_part = differences[:, free]
        constraints = ({"type": "ineq", "fun": lambda vector: fixed_part + free_part @ vector,
                        "jac": lambda vector: free_part},)
    candidates = []

    def add(vector):
        point = expand(vector)
        for limit in (lower, upper):
            tolerance = np.minimum(32 * np.finfo(float).eps * np.maximum(1., np.abs(limit)),
                                   (upper - lower) * 1e-8)
            point = np.where(np.abs(limit - point) <= tolerance, limit, point)
        if complex_more:
            pair_scale = np.maximum(1., np.maximum(point[1:], point[:-1]))
            if np.any(np.diff(point) < -1e-10 * pair_scale):
                return
            point = np.maximum.accumulate(point)
        trial = evaluate(point)
        if trial is not None and np.isfinite(getattr(trial, criterion)[0]):
            candidates.append(trial)

    for point in np.unique([initial, lo, (lo + hi) / 2, hi], axis=0):
        point = point[free]
        add(point)
        if not np.any(free) or not np.isfinite(score(point)):
            continue
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.filterwarnings("ignore", message="Values in x were outside bounds during a minimize step",
                                    category=RuntimeWarning)
            result = minimize(lambda vector: -score(vector), point, method="SLSQP" if constraints else "L-BFGS-B",
                              bounds=list(zip(lo[free], hi[free], strict=True)), constraints=constraints,
                              options={"ftol": 1e-13, "maxiter": 150})
        add(result.x)
    if not candidates:
        raise ValueError(f"no penalty candidate has a finite {criterion} score")
    return max(candidates, key=lambda trial: getattr(trial, criterion)[0])


def optimize_logistic_penalty(
    x: ArrayLike,
    y: ArrayLike,
    penalty: float | Mapping[str, float] = 1.,
    *,
    bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (0., 1e4),
    target_df: float | None = None,
    df_tolerance: float = 1e-8,
    term_types: Sequence[str] | None = None,
    penalty_matrix: ArrayLike | None = None,
    categorical_blocks: Sequence[Sequence[int]] = (),
    criterion: PenaltyCriterion = "aicc",
    complex_more: bool = True,
    weights: ArrayLike | None = None,
    normwt: bool = False,
    offset: ArrayLike = 0,
    null_model: PenaltyNullModel = "with_offset",
) -> LogisticPenaltyOptimization:
    """Search continuous, bounded penalties for a binary logistic model.

    With a scalar start, maximize the information-criterion score or match
    an effective slope degrees of freedom. Named starts tune separate term
    strengths. For a named target-DF search, keep the relative strengths
    from the start fixed and adjust their common scale. As in the grid
    search, named strengths can be constrained to be nondecreasing.
    """
    if not isinstance(criterion, str) or criterion not in ("aicc", "aic", "bic"):
        raise ValueError("criterion must be 'aicc', 'aic', or 'bic'")
    if not isinstance(complex_more, (bool, np.bool_)):
        raise ValueError("complex_more must be boolean")
    tolerance = _finite_array(df_tolerance, "df_tolerance")
    if tolerance.ndim != 0 or tolerance <= 0:
        raise ValueError("df_tolerance must be finite and strictly positive")
    if target_df is not None:
        target = _finite_array(target_df, "target_df")
        if target.ndim != 0 or target < 0:
            raise ValueError("target_df must be a nonnegative scalar")
        target_df = float(target)
    x = _finite_array(x, "x")
    names, start, lower, upper = _search_inputs(penalty, bounds, complex_more)
    cache = {}

    def evaluate(vector):
        values = tuple(np.atleast_1d(vector))
        if values not in cache:
            strengths = dict(zip(names, values, strict=True)) if names else values[0]
            try:
                cache[values] = trace_logistic_penalties(
                    x, y, strengths, term_types=term_types, penalty_matrix=penalty_matrix,
                    categorical_blocks=categorical_blocks, criterion="aic", include_zero=False,
                    complex_more=False, weights=weights, normwt=normwt, offset=offset, null_model=null_model,
                )
            except np.linalg.LinAlgError:
                cache[values] = None
        return cache[values]

    evaluate(start)
    if len(start) == 1 or target_df is not None:
        scale = float(start.max())
        if len(start) > 1 and scale <= 0:
            raise ValueError("a named target-DF search requires at least one positive starting strength")
        relative = np.ones_like(start) if len(start) == 1 else start / scale
        positive = relative > 0
        with np.errstate(over="ignore"):
            scale_min = np.max(lower[positive] / relative[positive])
            scale_max = np.min(upper[positive] / relative[positive])

        def evaluate_scale(strength):
            return evaluate(np.clip(strength * relative, lower, upper))

        selected = _scalar_search(
            evaluate_scale, scale, scale_min, scale_max, criterion, target_df, float(tolerance),
        )
    else:
        selected = _named_search(evaluate, start, lower, upper, criterion, complex_more)
    strength = selected.penalties[0]
    at_boundary = bool(np.any((strength == lower) | (strength == upper)))
    return LogisticPenaltyOptimization(
        selected.best_penalty, float(selected.effective_df[0]), float(selected.likelihood_ratio[0]),
        criterion, float(getattr(selected, criterion)[0]), selected.best_fit, selected.adjusted_covariance,
        null_model, target_df, len(cache), at_boundary,
    )
