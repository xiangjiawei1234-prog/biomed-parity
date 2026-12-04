"""Convergence summaries for recorded chained-imputation sweeps."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import rankdata

from .chained_imputation import ChainedImputations


@dataclass(frozen=True)
class ImputationConvergence:
    """Diagnostics indexed by iteration, then by input column."""

    iterations: NDArray[np.intp]
    autocorrelation: NDArray[np.float64] | None
    psrf: NDArray[np.float64] | None


def _lag_correlation(previous, current):
    complete = ~np.isnan(previous) & ~np.isnan(current)
    if complete.sum() < 2:
        return 0.0
    paired = np.stack((previous[complete], current[complete]))
    if not np.isfinite(paired).all():
        return 0.0
    scale = np.abs(paired).max(axis=1)
    if np.any(scale == 0):
        return 0.0
    paired /= scale[:, None]
    paired -= paired.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(paired, axis=1)
    if np.any(norms == 0):
        return 0.0
    return float(np.clip(paired[0].dot(paired[1]) / (norms[0] * norms[1]), -1, 1))


def _rank_split_rhat(traces):
    if len(traces) == 1:
        traces = traces.T
    half = len(traces) // 2
    if half == 1:
        # R drops the row dimension when a split chain contains one draw.
        split = np.column_stack((traces[0], traces[-1]))
    else:
        split = np.concatenate((traces[:half], traces[-half:]), axis=1)
    if len(split) < 2 or not np.isfinite(split).all() or np.ptp(split) == 0:
        return np.nan
    normalized = ndtri((rankdata(split).reshape(split.shape) - .5) / split.size)
    within = np.var(normalized - normalized[0], axis=0, ddof=1).mean()
    between = np.var(normalized.mean(axis=0), ddof=1)
    if within == 0:
        return np.inf if between > 0 else np.nan
    return float(np.sqrt((len(split) - 1) / len(split) + between / within))


def _potential_scale_reduction(traces):
    if not np.isfinite(traces).all():
        return np.nan
    bulk = _rank_split_rhat(traces)
    folded = _rank_split_rhat(np.abs(traces - np.median(traces)))
    return float(np.maximum(bulk, folded))


def imputation_convergence(
    result: ChainedImputations,
    *,
    diagnostic: Literal["all", "ac", "psrf", "gr"] = "all",
    parameter: Literal["mean", "sd"] = "mean",
) -> ImputationConvergence:
    """Summarize autocorrelation and rank-normalized split R-hat by sweep.

    Autocorrelation is the running mean of the Pearson correlations between
    adjacent sweeps across chains. PSRF is the maximum of the bulk and folded
    split R-hat computed on the trace prefix at each sweep, using RStan rank
    scores. Use chain means or within-imputation standard deviations.
    """
    if not isinstance(result, ChainedImputations):
        raise ValueError("result must be a ChainedImputations object")
    if diagnostic not in ("all", "ac", "psrf", "gr"):
        raise ValueError("diagnostic must be all, ac, psrf, or gr")
    if parameter not in ("mean", "sd"):
        raise ValueError("parameter must be mean or sd")
    trace = result.chain_mean if parameter == "mean" else np.sqrt(result.chain_variance)
    chains, count, columns = trace.shape
    if chains < 2 or count < 3:
        raise ValueError("convergence requires at least two chains and three iterations")
    iterations = np.arange(1, count + 1, dtype=np.intp)
    ac = np.full((count, columns), np.nan) if diagnostic in ("all", "ac") else None
    rhat = np.full((count, columns), np.nan) if diagnostic != "ac" else None
    for column, values in enumerate(trace.transpose(2, 1, 0)):
        if ac is not None:
            correlations = [_lag_correlation(first, second) for first, second in zip(values[:-1], values[1:], strict=True)]
            ac[1:, column] = np.cumsum(correlations) / iterations[:-1]
            ac[~np.isfinite(values[:, 0]), column] = np.nan
        if rhat is not None and np.any(np.isfinite(values)):
            for end in iterations:
                rhat[end - 1, column] = _potential_scale_reduction(values[:end])
    return ImputationConvergence(iterations, ac, rhat)
