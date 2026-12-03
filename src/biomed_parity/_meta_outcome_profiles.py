"""Likelihood-ratio intervals for outcome covariance parameters."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from ._meta_outcome_constraints import InfeasibleOutcomeCorrelation, constrain_outcome_structure, outcome_fixed_parameters
from .meta_multilevel import _variance_profile_interval


OutcomeParameter = tuple[Literal["variance", "correlation"], int]


@dataclass(frozen=True)
class MetaOutcomeInterval:
    """A parameter estimate and its profile-likelihood endpoints."""

    estimate: float
    lower: float
    upper: float


def outcome_parameter_estimates(model, covariance, correlation):
    variance = covariance.diagonal()[:model.scale_count]
    if model.structure == "UN":
        return variance, correlation[np.triu_indices(model.size, 1)]
    if not model.correlated:
        return variance, np.empty(0)
    available = np.triu(np.isfinite(correlation), 1)
    if model.autoregressive:
        available &= model.lags % 2 == 1
    elif model.structure == "CAR":
        available &= model.observed_lags
    rows, cols = np.nonzero(available)
    if not len(rows):
        return variance, np.array([np.nan])
    lags = model.lags[rows, cols]
    pair = lags.argmin()
    rho = correlation[rows[pair], cols[pair]]
    if model.autoregressive or model.structure == "CAR":
        rho = np.sign(rho) * abs(rho) ** (1 / lags[pair])
    return variance, np.array([rho])


def _select_profile_parameters(profile, fitted, fixed):
    if isinstance(profile, (bool, np.bool_)):
        return {
            name: [(kind, i) for kind, estimates in columns.items() for i, estimate in enumerate(estimates)
                   if np.isfinite(estimate) and np.isnan(fixed[name][kind][i])]
            for name, columns in fitted.items()
        } if profile else {}
    if not isinstance(profile, Mapping):
        raise ValueError("profile must be Boolean or a mapping of term names to parameter selectors")
    selected = {}
    for name, targets in profile.items():
        if name not in fitted:
            raise ValueError(f"unknown profile term {name!r}")
        selected[name] = []
        try:
            for kind, index in targets:
                if (kind not in fitted[name] or not isinstance(index, Integral) or isinstance(index, bool)
                        or not 0 <= index < len(fitted[name][kind])):
                    raise ValueError
                selected[name].append((kind, int(index)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid profile parameter selectors for {name!r}") from exc
        if len(set(selected[name])) != len(selected[name]):
            raise ValueError(f"profile selectors for {name!r} must be unique")
        for kind, i in selected[name]:
            if not np.isnan(fixed[name][kind][i]):
                raise ValueError(f"{name} {kind} {i} is fixed")
            if not np.isfinite(fitted[name][kind][i]):
                raise ValueError(f"{name} {kind} {i} is undefined at the fitted covariance")
    return selected


def _correlation_interval(difference, estimate, bounds):
    def endpoint(bound):
        inside = estimate
        if bound != estimate:
            for candidate in np.linspace(estimate, bound, 9)[1:]:
                if difference(candidate) > 0:
                    return float(brentq(difference, min(inside, candidate), max(inside, candidate), xtol=1e-10))
                inside = candidate
        return float(bound)

    return endpoint(bounds[0]), endpoint(bounds[1])


def outcome_profile_intervals(
    profile, terms, base_models, models, covariances, correlations, extra_names, extra_scales,
    extra_constraints, scale, best_value, confidence_level, optimize, *, extra_membership=None, variance_scales=None,
):
    """Invert likelihood-ratio tests using the same optimizer as the original fit."""
    fixed, fitted = {}, {}
    variance_scales = variance_scales or {}
    for i, (name, term) in enumerate(terms.items()):
        base = base_models[i]
        variance, correlation = outcome_fixed_parameters(
            base, term.variances, term.correlations, variance_groups=getattr(term, "variance_groups", None),
            correlation_groups=getattr(term, "correlation_groups", None),
            variance_scales=variance_scales.get(name),
        )
        fixed[name] = {"variance": variance / scale, "correlation": correlation}
        v, r = outcome_parameter_estimates(base, covariances[i], correlations[name])
        fitted[name] = {"variance": v, "correlation": r}
    indices = range(len(extra_names)) if extra_membership is None else extra_membership
    extra_index = dict(zip(extra_names, indices, strict=True))
    for name, i in extra_index.items():
        fixed[name] = {"variance": extra_constraints[i:i + 1]}
        fitted[name] = {"variance": extra_scales[i:i + 1]}
    selected = _select_profile_parameters(profile, fitted, fixed)
    cutoff_delta = chi2.isf(1 - confidence_level, 1) / 2
    cutoff = best_value + cutoff_delta
    intervals, extra_intervals = {}, {}
    shared_intervals = {}
    index = {name: i for i, name in enumerate(terms)}
    for name, targets in selected.items():
        for kind, position in targets:
            estimate = float(fitted[name][kind][position])
            is_extra = name in extra_index
            if is_extra and extra_index[name] in shared_intervals:
                extra_intervals[name] = shared_intervals[extra_index[name]]
                continue
            model_index = None if is_extra else index[name]
            trial_models = list(models)
            trial_extra = extra_constraints.copy()
            spec = {field: values.copy() for field, values in fixed[name].items()}

            @lru_cache(maxsize=None)
            def difference(value):
                if value == estimate:
                    return -cutoff_delta
                try:
                    if is_extra:
                        trial_extra[extra_index[name]] = value
                    else:
                        spec[kind][position] = value
                        trial_models[model_index] = constrain_outcome_structure(
                            base_models[model_index], spec["variance"], spec["correlation"], 1.0,
                            variance_groups=getattr(terms[name], "variance_groups", None),
                            correlation_groups=getattr(terms[name], "correlation_groups", None),
                            variance_scales=variance_scales.get(name),
                            car_at_normalized_lag=kind == "correlation",
                        )
                except InfeasibleOutcomeCorrelation:
                    return np.inf
                return optimize(trial_models, trial_extra) - cutoff

            if kind == "variance":
                lower, upper = _variance_profile_interval(difference, estimate, allow_unbounded=True)
                estimate, lower, upper = (float(value * scale) for value in (estimate, lower, upper))
            else:
                base = base_models[model_index]
                bounds = (-1., 1.) if base.structure == "UN" else base.bounds[-1]
                estimate = float(np.clip(estimate, *bounds))
                lower, upper = _correlation_interval(difference, estimate, bounds)
                if base.structure == "CAR":
                    with np.errstate(over="ignore", under="ignore", divide="ignore"):
                        estimate, lower, upper = np.exp(np.log([estimate, lower, upper]) / base.car_unit)
            if is_extra:
                extra_intervals[name] = shared_intervals[extra_index[name]] = (lower, upper)
            else:
                intervals.setdefault(name, {})[(kind, position)] = MetaOutcomeInterval(
                    float(estimate), float(lower), float(upper),
                )
    return intervals, extra_intervals
