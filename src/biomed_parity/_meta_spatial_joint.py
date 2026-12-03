"""Spatial kernels and derivatives for joint covariance optimization."""

from copy import copy
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.special import logit
from scipy.stats import chi2

from ._meta_outcome_profiles import MetaOutcomeInterval, _select_profile_parameters
from .meta_multilevel import _variance_profile_interval
from .meta_spatial import MetaSpatialParameters, MetaSpatialTerm, _prepare_spatial_term, _range_profile_interval


class _JointSpatial:
    def __init__(self, term, size, scale):
        if not isinstance(term, MetaSpatialTerm):
            raise ValueError("each spatial term must be a MetaSpatialTerm")
        self.geometry, self.term, self.location_keys, matrix = _prepare_spatial_term(term, size)
        self.scale = scale
        # Preserve the original geometry if a callable builds a full distance matrix.
        self.refit_term = self.term
        if callable(term.distance):
            self.refit_term = replace(self.term, coordinates=None, distance="euclidean", distance_matrix=matrix)
        self._configure(term.tau2, term.rho)

    def _configure(self, tau2, rho):
        self.free_variance = tau2 is None
        self.free_range = rho is None and tau2 != 0
        distances = self.geometry.log_distances
        if self.free_range and not len(distances):
            raise ValueError("rho is not identifiable without positive within-group distances")
        self.offset = float(np.median(distances)) if self.free_range else 0.0
        fixed_range = 0.0 if rho is None else rho
        self.fixed_log_range = np.log(fixed_range) if fixed_range else -np.inf
        self.bounds = ([(0., None)] if self.free_variance else []) + ([(0., 1.)] if self.free_range else [])
        if not self.free_range:
            self.fixed_correlation = self.geometry.correlation(self.fixed_log_range)
            self.geometry.require_psd(self.fixed_correlation)

    def with_constraint(self, kind, value):
        candidate = copy(self)
        candidate.term = replace(self.term, **{"tau2" if kind == "variance" else "rho": value})
        candidate._configure(candidate.term.tau2, candidate.term.rho)
        return candidate

    def subset(self, keep):
        term = self.refit_term
        matrix = term.distance_matrix
        if matrix is not None and term.location_ids is None:
            matrix = matrix[np.ix_(keep, keep)]
        return replace(
            term, groups=term.groups[keep], distance_matrix=matrix,
            coordinates=None if term.coordinates is None else term.coordinates[keep],
            location_ids=None if term.location_ids is None else term.location_ids[keep],
        )

    def start(self, variance, range_position):
        return ([variance] if self.free_variance else []) + ([range_position] if self.free_range else [])

    def parameter_values(self, position):
        variance = position[0] if self.free_variance else self.term.tau2 / self.scale
        log_range = self.offset + logit(position[-1]) if self.free_range else self.fixed_log_range
        return variance, log_range

    def evaluate(self, position, *, gradient):
        variance, log_range = self.parameter_values(position)
        geometry = self.geometry
        if not self.free_range:
            jacobian = [self.fixed_correlation] if gradient and self.free_variance else []
            return variance * self.fixed_correlation, jacobian
        if gradient and np.isfinite(log_range):
            values, derivative = geometry._correlation_entries(log_range, gradient=True)
            correlation = geometry.coincident.copy()
            correlation[geometry.rows, geometry.cols] = correlation[geometry.cols, geometry.rows] = values
            derivative /= position[-1] * (1 - position[-1])
        else:
            correlation = geometry.correlation(log_range)
            derivative = np.zeros_like(geometry.log_distances)
            if gradient and log_range == np.inf:
                slope = {"SPEXP": 1, "SPLIN": 1, "SPSPH": 1.5}.get(geometry.structure, 0)
                if slope:
                    with np.errstate(over="ignore"):
                        derivative = slope * np.exp(geometry.log_distances - self.offset)
                    derivative = np.minimum(derivative, np.finfo(float).max / 1024)
        covariance = variance * correlation
        jacobian = []
        if gradient and self.free_variance:
            jacobian.append(correlation)
        if gradient:
            range_gradient = np.zeros_like(correlation)
            range_gradient[geometry.rows, geometry.cols] = range_gradient[geometry.cols, geometry.rows] = (
                variance * derivative
            )
            jacobian.append(range_gradient)
        return covariance, jacobian

    @property
    def needs_psd(self):
        return self.free_range and bool(self.geometry.psd_blocks)

    def psd_values(self, position):
        _, log_range = self.parameter_values(position)
        correlation = self.geometry.correlation(log_range)
        return np.array([np.linalg.eigvalsh(correlation[block])[0] for block in self.geometry.psd_blocks])

    def summarize(self, position):
        variance, log_range = self.parameter_values(position)
        tau2 = float(variance * self.scale) if self.free_variance else float(self.term.tau2)
        if self.term.rho is not None:
            return MetaSpatialParameters(tau2, float(self.term.rho))
        if tau2 == 0:
            return MetaSpatialParameters(tau2, np.nan)
        with np.errstate(over="ignore", under="ignore"):
            return MetaSpatialParameters(tau2, float(np.exp(log_range)))


def joint_spatial_intervals(profile, spatial, positions, fitted, best_value, level, optimize):
    estimates, constraints = {}, {}
    for name, component in spatial.items():
        parameters = fitted[name]
        estimates[name] = {
            "variance": [parameters.tau2],
            "range": [positions[name][-1] if component.free_range and parameters.tau2 > 0 else np.nan],
        }
        constraints[name] = {
            "variance": [np.nan if component.free_variance else 0.0],
            "range": [np.nan if component.free_range else 0.0],
        }
    selected = _select_profile_parameters(profile, estimates, constraints)
    delta = chi2.isf(1 - level, 1) / 2
    cutoff = best_value + delta
    intervals = {}
    for index, (name, component) in enumerate(spatial.items()):
        for kind, _ in selected.get(name, ()):
            variance, log_range = component.parameter_values(positions[name])
            optimum = variance if kind == "variance" else log_range

            @lru_cache(maxsize=None)
            def difference(value):
                if value == optimum:
                    return -delta
                with np.errstate(under="ignore", over="ignore"):
                    fixed = value * component.scale if kind == "variance" else np.exp(value)
                try:
                    trial = component.with_constraint(kind, fixed)
                except ValueError:
                    return np.inf
                models = list(spatial.values())
                models[index] = trial
                return optimize(models) - cutoff

            if kind == "variance":
                bounds = _variance_profile_interval(difference, optimum, allow_unbounded=True)
                lower, upper = (bound * component.scale for bound in bounds)
                estimate = fitted[name].tau2
            else:
                lower, upper = _range_profile_interval(component.geometry, optimum, difference)
                estimate = fitted[name].rho
            intervals.setdefault(name, {})[(kind, 0)] = MetaOutcomeInterval(estimate, float(lower), float(upper))
    return intervals
