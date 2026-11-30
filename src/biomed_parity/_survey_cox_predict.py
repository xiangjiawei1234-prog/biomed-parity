"""Survival prediction and design-based uncertainty for survey Cox fits."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._survey_taylor import _recursive_variance
from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class SurveyCoxPrediction:
    time: NDArray[np.float64]
    survival: NDArray[np.float64]
    cumulative_hazard: NDArray[np.float64]
    variance_log_survival: NDArray[np.float64] | None
    standard_errors: NDArray[np.float64] | None


@dataclass(frozen=True)
class _CoxPredictionData:
    time: np.ndarray
    event: np.ndarray
    covariates: np.ndarray
    weights: np.ndarray
    model_levels: tuple | None
    model_codes: np.ndarray
    ties: str
    entry: np.ndarray | None


@dataclass(frozen=True)
class _SurveyCoxPredictionState(_CoxPredictionData):
    coefficient_influence: np.ndarray
    included: np.ndarray
    clusters: np.ndarray
    strata: np.ndarray
    fractions: np.ndarray
    ultimate_cluster: bool
    lonely_psu: str

    def variance(self, influence):
        return _recursive_variance(
            influence, self.included, self.clusters, self.strata, self.fractions,
            self.ultimate_cluster, self.lonely_psu,
        )


def _profile_codes(levels, labels, n, compatible):
    if compatible and levels is not None:
        raise ValueError("survey_4.5 curve prediction requires an unstratified Cox model")
    if levels is None:
        if labels is not None:
            raise ValueError("model_strata is only valid for a stratified Cox fit")
        return np.zeros(n, dtype=np.intp)
    if labels is None:
        raise ValueError("model_strata must identify the baseline stratum of each profile")
    labels = np.atleast_1d(np.asarray(labels, dtype=object))
    if labels.shape != (n,):
        raise ValueError("model_strata must identify the baseline stratum of each profile")
    lookup = {label: index for index, label in enumerate(levels)}
    try:
        return np.array([lookup[label] for label in labels], dtype=np.intp)
    except (KeyError, TypeError):
        raise ValueError("model_strata contains an unknown fitted baseline stratum") from None


def _project_stratum(state, coefficients, covariance, profiles, group, grid, se, compatible, event_grid):
    cases = np.flatnonzero(state.model_codes == group)
    cases = cases[np.argsort(state.time[cases], kind="stable")]
    times, weights = state.time[cases], state.weights[cases]
    local_events = np.flatnonzero(state.event[cases])
    hazard = np.zeros((len(profiles), len(grid)))
    varlog = np.zeros_like(hazard) if se else None
    if local_events.size == 0:
        return hazard, varlog
    fitted = state.covariates[cases]
    if compatible and state.entry is not None:
        # survival's counting-process fitter centers with record means.
        center = fitted.mean(axis=0)
    else:
        center = np.average(fitted, axis=0, weights=weights)
    if compatible:
        # survival::coxph does not center columns taking only these values.
        center[np.isin(fitted, (-1, 0, 1)).all(axis=0)] = 0
    fitted = fitted - center
    profiles = profiles - center
    log_risk = fitted @ coefficients
    shift = log_risk.max()
    risk = weights * np.exp(log_risk - shift)
    at_risk_sum = np.cumsum(risk[::-1])[::-1]
    entry = None
    if state.entry is not None:
        entry = state.entry[cases]
        entry_order = np.argsort(entry, kind="stable")
        entry_times = entry[entry_order]
        remaining_entry = np.r_[np.cumsum(risk[entry_order][::-1])[::-1], 0.]
    if se:
        weighted_fitted = risk[:, None] * fitted
        at_risk_first = np.cumsum(weighted_fitted[::-1], axis=0)[::-1]
        if entry is not None:
            remaining_first = np.vstack((
                np.cumsum(weighted_fitted[entry_order][::-1], axis=0)[::-1], np.zeros(len(coefficients)),
            ))
        sample_rows = np.flatnonzero(state.included)[cases]
        influence = np.column_stack((np.zeros(len(state.included)), state.coefficient_influence))
        gradient = np.zeros(len(coefficients))
        separate_slope_variance = 0.
    log_profile_risk = profiles @ coefficients - shift
    event_times = times[local_events]
    steps = np.arange(len(grid)) if event_grid else np.searchsorted(event_times, grid, side="right") - 1
    outputs = {}
    for column, step in enumerate(steps):
        if step >= 0:
            outputs.setdefault(step, []).append(column)
    if not outputs:
        return hazard, varlog
    ends = np.r_[0, np.flatnonzero(np.diff(event_times)) + 1, len(event_times)]
    total = 0.
    last_step = max(outputs)
    for left, right in zip(ends[:-1], ends[1:], strict=True):
        if left > last_step:
            break
        tied = local_events[left:right]
        time = event_times[left]
        first = np.searchsorted(times, time, side="left")
        denominator = at_risk_sum[first]
        strict_denominator = denominator
        if entry is not None:
            late = np.searchsorted(entry_times, time, side="left")
            strict_denominator = denominator - remaining_entry[late]
            if compatible and se:
                inclusive = np.searchsorted(entry_times, time, side="right")
                denominator -= remaining_entry[inclusive]
            else:
                denominator = strict_denominator
        if se:
            risk_first = at_risk_first[first]
            eligible = sample_rows[first:]
            eligible_risk = risk[first:]
            if entry is not None:
                risk_first = risk_first - remaining_first[late]
                # survey 4.5 uses an inclusive entry for the baseline total and the Cox risk set for its slope.
                entered = entry[first:] <= time if compatible else entry[first:] < time
                eligible, eligible_risk = eligible[entered], eligible_risk[entered]
            risk_mean = risk_first / strict_denominator
            if compatible and state.ties == "efron" and right - left > 1:
                fractions = np.arange(right - left) / (right - left)
                adjusted = risk_first - fractions[:, None] * weighted_fitted[tied].sum(axis=0)
                risk_mean = (adjusted / (strict_denominator - fractions * risk[tied].sum())[:, None]).mean(axis=0)
        if compatible and not se:
            if entry is None:
                end = np.searchsorted(times, time, side="right")
                censored = ~state.event[cases[first:end]]
                other_risk = risk[first:end][censored].sum()
                if end < len(times):
                    other_risk += at_risk_sum[end]
            else:
                other_risk = max(0., denominator - risk[tied].sum())
            denominators = other_risk + np.cumsum(risk[tied][::-1])[::-1]
        else:
            denominators = np.broadcast_to(denominator, tied.shape)
        for step, (row, risk_set) in enumerate(zip(tied, denominators, strict=True), start=left):
            jump = weights[row] / risk_set
            total += jump
            if se:
                influence[eligible, 0] -= (jump / denominator) * eligible_risk
                influence[sample_rows[row], 0] += weights[row] / denominator
                increment_gradient = jump * risk_mean
                if compatible:
                    separate_slope_variance += increment_gradient @ covariance @ increment_gradient
                else:
                    gradient += increment_gradient
            if step not in outputs:
                continue
            columns = outputs[step]
            with np.errstate(over="ignore"):
                hazard[:, columns] = np.exp(np.log(total) + log_profile_risk)[:, None]
            if not se:
                continue
            if compatible:
                baseline_variance = state.variance(influence[:, :1])[0, 0]
                profile_slope = total * profiles
                # survey 4.5 uses the current event's slope cross-term.
                variance = (baseline_variance + separate_slope_variance
                            + np.einsum("ij,jk,ik->i", profile_slope, covariance, profile_slope)
                            - 2 * (profile_slope @ covariance @ increment_gradient))
            else:
                joint_variance = state.variance(influence)
                profile_gradient = np.column_stack((np.ones(len(profiles)), total * profiles - gradient))
                variance = np.maximum(0, np.einsum("ij,jk,ik->i", profile_gradient, joint_variance, profile_gradient))
            with np.errstate(over="ignore", divide="ignore"):
                scaled_variance = np.copysign(np.exp(np.log(np.abs(variance)) + 2 * log_profile_risk), variance)
            varlog[:, columns] = scaled_variance[:, None]
    return hazard, varlog


def _predict_survival(state, coefficients, covariance, covariates, times, model_strata, se, convention):
    if convention not in ("linearization", "survey_4.5"):
        raise ValueError("convention must be 'linearization' or 'survey_4.5'")
    if not isinstance(se, (bool, np.bool_)):
        raise ValueError("se must be Boolean")
    compatible = convention == "survey_4.5"
    profiles = np.asarray(covariates)
    if profiles.ndim == 1:
        profiles = profiles[:, None] if len(coefficients) == 1 else profiles[None, :]
    if profiles.ndim != 2 or profiles.shape[1] != len(coefficients) or not profiles.size:
        raise ValueError("covariates must contain one column per fitted coefficient")
    profiles = _numeric_vector(profiles.ravel(), "covariates").reshape(profiles.shape)
    codes = _profile_codes(state.model_levels, model_strata, len(profiles), compatible)
    event_grid = times is None and compatible
    if times is None:
        events = state.time[state.event]
        grid = np.sort(events) if event_grid else np.unique(events)
    else:
        grid = _numeric_vector(times, "times")
        if state.entry is None and np.any(grid < 0):
            raise ValueError("prediction times must be nonnegative for right-censored fits")
    hazard = np.zeros((len(profiles), len(grid)))
    varlog = np.zeros_like(hazard) if se else None
    for group in np.unique(codes):
        mask = codes == group
        projected, variances = _project_stratum(
            state, coefficients, covariance, profiles[mask], group, grid, se, compatible, event_grid,
        )
        hazard[mask] = projected
        if se:
            varlog[mask] = variances
    survival = np.exp(-hazard)
    with np.errstate(invalid="ignore"):
        standard_errors = np.where(survival == 0, 0, survival * np.sqrt(varlog)) if se else None
    return SurveyCoxPrediction(grid, survival, hazard, varlog, standard_errors)
