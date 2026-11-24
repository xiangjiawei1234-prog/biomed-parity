"""Grouped backward elimination using the Wald approximation in rms::fastbw."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2


@dataclass(frozen=True)
class BackwardStep:
    term: str
    chi_square: float
    df: int
    p_value: float
    residual_chi_square: float
    residual_df: int
    residual_p_value: float
    residual_aic: float
    r_squared: float | None


@dataclass(frozen=True)
class BackwardElimination:
    steps: tuple[BackwardStep, ...]
    kept_terms: tuple[str, ...]
    kept_indices: NDArray[np.intp]
    deleted_indices: NDArray[np.intp]
    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    coefficient_path: NDArray[np.float64]


def _term_indices(terms, size):
    grouped = {}
    assigned = set()
    for name, columns in terms.items():
        indices = tuple(columns)
        if not isinstance(name, str) or not name or not indices:
            raise ValueError("terms must have nonempty names and coefficient groups")
        for index in indices:
            if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)):
                raise ValueError("term columns must be integer coefficient indices")
            if not 0 <= index < size or index in assigned:
                raise ValueError("term column indices must be in range and unique")
            assigned.add(index)
        grouped[name] = np.asarray(indices, dtype=np.intp)
    return grouped


def _wald(beta, covariance):
    factor = cho_factor(covariance, check_finite=False)
    solution = cho_solve(factor, beta, check_finite=False)
    return float(beta @ solution), solution, factor


def fast_backward(
    coefficients: ArrayLike,
    covariance: ArrayLike,
    terms: Mapping[str, Sequence[int]],
    *,
    rule: str = "aic",
    type: str = "residual",
    sls: float = 0.05,
    aics: float = 0.0,
    k_aic: float = 2.0,
    force: Sequence[str] = (),
    full_r_squared: float | None = None,
    residual_df: float | None = None,
) -> BackwardElimination:
    """Screen whole predictor terms from a fitted model without refitting it.

    Each entry in ``terms`` gives the zero-based coefficient positions for a
    predictor. Unassigned positions stay in the model, including intercepts.
    Mapping order breaks ties. ``force`` retains named terms. For an unweighted
    OLS fit with an intercept, provide both the original R² and residual df to
    obtain approximate reduced-model R² along the path.
    """
    beta = np.asarray(coefficients, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if beta.ndim != 1 or beta.size == 0 or cov.shape != (beta.size, beta.size):
        raise ValueError("coefficient vector and covariance dimensions must agree")
    if not np.isfinite(beta).all() or not np.isfinite(cov).all():
        raise ValueError("coefficients and covariance must be finite")
    with np.errstate(over="ignore"):
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=0):
            raise ValueError("covariance must be symmetric")
    cov = cov + 0.5 * (cov.T - cov)
    try:
        cho_factor(cov, check_finite=False)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite") from error
    if rule not in ("aic", "p") or type not in ("residual", "individual", "total"):
        raise ValueError("invalid selection rule or stopping type")
    if not np.isfinite([sls, aics, k_aic]).all() or not 0 <= sls <= 1 or k_aic < 0:
        raise ValueError("sls must be in [0, 1] and AIC settings must be finite with k_aic >= 0")
    if (full_r_squared is None) != (residual_df is None):
        raise ValueError("supply full_r_squared and residual_df together")
    if full_r_squared is not None and (
        not np.isfinite([full_r_squared, residual_df]).all()
        or not 0 <= full_r_squared <= 1
        or residual_df <= 0
    ):
        raise ValueError("full_r_squared must be in [0, 1] and residual_df must be positive")
    groups = _term_indices(terms, beta.size)
    forced = {force} if isinstance(force, str) else set(force)
    if forced.difference(groups):
        raise ValueError("force must name terms in the model")

    surviving = dict(groups)
    kept = np.arange(beta.size)
    removed = np.empty(0, dtype=np.intp)
    current_beta, current_cov = beta.copy(), cov.copy()
    steps, path = [], []
    while candidates := surviving.keys() - forced:
        positions = np.searchsorted(kept, np.arange(beta.size))
        best = None
        for name, group in surviving.items():
            if name not in candidates:
                continue
            indexes = positions[group]
            statistic, _, _ = _wald(current_beta[indexes], current_cov[np.ix_(indexes, indexes)])
            df = len(indexes)
            p_value = float(chi2.sf(statistic, df))
            criterion = statistic - k_aic * df if rule == "aic" else -p_value
            if best is None or criterion < best[0]:
                best = criterion, name, statistic, df, p_value

        criterion, name, statistic, df, p_value = best
        proposed = np.concatenate((removed, surviving[name]))
        residual, solution, factor = _wald(beta[proposed], cov[np.ix_(proposed, proposed)])
        pooled_df = len(proposed)
        residual_p = float(chi2.sf(residual, pooled_df))
        residual_aic = residual - k_aic * pooled_df
        if type != "individual":
            criterion = residual_aic if rule == "aic" else -residual_p
        passes = criterion <= aics if rule == "aic" else criterion < -sls
        if not passes:
            break

        removed = proposed
        kept = np.setdiff1d(kept, surviving.pop(name), assume_unique=True)
        cross = cov[np.ix_(kept, removed)]
        current_beta = beta[kept] - cross @ solution
        current_cov = cov[np.ix_(kept, kept)] - cross @ cho_solve(factor, cross.T, check_finite=False)
        current_cov += 0.5 * (current_cov.T - current_cov)
        row = np.zeros(beta.size)
        row[kept] = current_beta
        path.append(row)
        reduced_r_squared = None
        if full_r_squared is not None:
            reduced_r_squared = full_r_squared - (1 - full_r_squared) * residual / residual_df
        steps.append(BackwardStep(name, statistic, df, p_value, residual, pooled_df,
                                  residual_p, residual_aic, reduced_r_squared))

    return BackwardElimination(tuple(steps), tuple(surviving), kept, removed, current_beta,
                               current_cov, np.asarray(path).reshape(-1, beta.size))
