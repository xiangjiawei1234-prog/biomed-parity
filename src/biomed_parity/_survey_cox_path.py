"""Design-based Cox predictions along covariate and baseline-stratum paths."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._survey_cox_predict import SurveyCoxPrediction, _profile_codes
from ._survival_inputs import _encode_labels, _numeric_vector


@dataclass(frozen=True)
class SurveyCoxPathPrediction(SurveyCoxPrediction):
    """A survival curve for each identified covariate history."""

    path_ids: tuple


@dataclass(frozen=True)
class _PathGrid:
    ids: tuple
    time: np.ndarray
    events: np.ndarray
    rows: np.ndarray
    covariates: np.ndarray
    model_codes: np.ndarray


def _path_grid(state, dimension, start, stop, covariates, path_ids, model_strata, times):
    start, stop = _numeric_vector(start, "start"), _numeric_vector(stop, "stop")
    if start.shape != stop.shape or np.any(start >= stop):
        raise ValueError("each path row requires start < stop")
    count = len(start)
    x = np.asarray(covariates)
    if x.ndim == 1:
        x = x[:, None] if dimension == 1 else x[None, :]
    if x.shape != (count, dimension):
        raise ValueError("covariates must contain one row per interval and one column per fitted coefficient")
    x = _numeric_vector(x.ravel(), "covariates").reshape(x.shape)
    baselines = _profile_codes(state.model_levels, model_strata, count, False)
    labels, codes = _encode_labels(np.arange(count) if path_ids is None else path_ids, None, count, "path_ids")
    events = np.unique(state.time[state.event])
    grid = events if times is None else _numeric_vector(times, "times")
    rows = np.full((len(events), len(labels)), -1, dtype=np.intp)
    for code in range(len(labels)):
        indices = np.flatnonzero(codes == code)
        indices = indices[np.argsort(stop[indices], kind="stable")]
        if np.any(start[indices[1:]] < stop[indices[:-1]]):
            raise ValueError("intervals within a prediction path must not overlap")
        position = np.searchsorted(stop[indices], events, side="left")
        valid = position < len(indices)
        valid_times = np.flatnonzero(valid)
        observed = indices[position[valid]]
        entered = start[observed] < events[valid]
        rows[valid_times[entered], code] = observed[entered]
    return _PathGrid(labels, grid, events, rows, x, baselines)


@dataclass(frozen=True)
class _PathBaseline:
    rows: np.ndarray
    events: dict[int, tuple[np.ndarray, float, float]]
    risk: np.ndarray
    fitted: np.ndarray
    center: np.ndarray
    shift: float


def _baseline_path(state, coefficients, group, events):
    rows = np.flatnonzero(state.model_codes == group)
    rows = rows[np.argsort(state.time[rows], kind="stable")]
    time = state.time[rows]
    weight = state.weights[rows]
    center = np.average(state.covariates[rows], axis=0, weights=weight)
    fitted = state.covariates[rows] - center
    log_risk = fitted @ coefficients
    shift = log_risk.max()
    risk = weight * np.exp(log_risk - shift)
    die = np.flatnonzero(state.event[rows])
    moments = np.searchsorted(events, time[die])
    distinct, first = np.unique(moments, return_index=True)
    tied = np.split(die, first[1:]) if die.size else ()
    unique_times = events[distinct]
    risk_suffix = np.cumsum(risk[::-1])[::-1]
    risk_totals = risk_suffix[np.searchsorted(time, unique_times, side="left")]
    if state.entry is not None:
        entry = state.entry[rows]
        order = np.argsort(entry, kind="stable")
        remaining = np.r_[np.cumsum(risk[order][::-1])[::-1], 0.]
        risk_totals -= remaining[np.searchsorted(entry[order], unique_times, side="left")]
    death_totals = np.add.reduceat(weight[die], first) if distinct.size else ()
    by_time = dict(zip(distinct, zip(tied, risk_totals, death_totals, strict=True), strict=True))
    return _PathBaseline(rows, by_time, risk, fitted, center, shift)


def _predict_paths(state, coefficients, plan, se):
    count = len(plan.ids)
    baselines = {code: _baseline_path(state, coefficients, code, plan.events)
                 for code in np.intersect1d(np.unique(plan.model_codes), np.unique(state.model_codes))}
    hazard = np.zeros((count, len(plan.time)))
    variance = np.zeros_like(hazard) if se else None
    total = np.zeros(count)
    if se:
        design_rows = np.flatnonzero(state.included)
        influence = np.zeros((len(state.included), count))
        slope_gradient = np.zeros((count, len(coefficients)))
    times = np.searchsorted(plan.events, plan.time, side="right") - 1
    columns_at_event = {}
    for column, index in enumerate(times):
        if index >= 0:
            columns_at_event.setdefault(index, []).append(column)
    last = max(columns_at_event, default=-1)
    for index, t in enumerate(plan.events[:last + 1]):
        encoded = plan.rows[index]
        active = np.flatnonzero(encoded >= 0)
        for code, baseline in baselines.items():
            if index not in baseline.events:
                continue
            paths = active[plan.model_codes[encoded[active]] == code]
            if not paths.size:
                continue
            profiles = plan.covariates[encoded[paths]] - baseline.center
            death_rows, denominator, event_weight = baseline.events[index]
            with np.errstate(over="ignore"):
                jumps = np.exp(profiles @ coefficients - baseline.shift + np.log(event_weight / denominator))
            total[paths] += jumps
            if se:
                rows = baseline.rows
                at_risk = state.time[rows] >= t
                if state.entry is not None:
                    at_risk &= state.entry[rows] < t
                eligible, risk = rows[at_risk], baseline.risk[at_risk]
                death = rows[death_rows]
                influence[np.ix_(design_rows[eligible], paths)] -= (risk / denominator)[:, None] * jumps
                influence[np.ix_(design_rows[death], paths)] += (state.weights[death] / event_weight)[:, None] * jumps
                mean = (risk @ baseline.fitted[at_risk]) / denominator
                slope_gradient[paths] += jumps[:, None] * (profiles - mean)
        if index in columns_at_event:
            columns = columns_at_event[index]
            hazard[:, columns] = total[:, None]
            if se:
                joint = influence + state.coefficient_influence @ slope_gradient.T
                variance[:, columns] = np.maximum(0, np.diag(state.variance(joint)))[:, None]
    survival = np.exp(-hazard)
    with np.errstate(invalid="ignore"):
        error = np.where(survival == 0, 0, survival * np.sqrt(variance)) if se else None
    return SurveyCoxPathPrediction(plan.time, survival, hazard, variance, error, plan.ids)


def _predict_survival_path(state, coefficients, start, stop, covariates, path_ids, model_strata, times, se):
    if not isinstance(se, (bool, np.bool_)):
        raise ValueError("se must be Boolean")
    plan = _path_grid(state, len(coefficients), start, stop, covariates, path_ids, model_strata, times)
    return _predict_paths(state, coefficients, plan, se)
