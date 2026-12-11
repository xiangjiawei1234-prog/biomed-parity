"""Importance sampling diagnostics for integrated mixed Cox likelihoods."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln


@dataclass(frozen=True)
class CoxLaplaceRefinement:
    """Monte Carlo correction to the fitted log partial marginal likelihood."""

    correction: float
    standard_error: float
    integrated_log_likelihood: float
    effective_sample_size: float
    samples: int
    method: str


def _check_refinement(samples, method, df):
    if not isinstance(samples, Integral) or isinstance(samples, (bool, np.bool_)) or samples < 0 or samples == 1:
        raise ValueError("refine_samples must be zero or an integer of at least two")
    if method not in ("direct", "control"):
        raise ValueError("refine_method must be direct or control")
    if method == "control" and (
        not isinstance(df, Real) or isinstance(df, (bool, np.bool_)) or not np.isfinite(df) or df <= 0
    ):
        raise ValueError("refine_df must be positive and finite")


def _refine_laplace(risk_sets, beta, dimension, prior_root, posterior_root, integrated, ties, samples, method, df, seed):
    rng = np.random.default_rng(seed)
    count = len(beta) - dimension
    gaussian_constant = .5 * count * np.log(2 * np.pi)
    prior_log_density = -np.log(prior_root.diagonal()).sum() - gaussian_constant
    posterior_log_root = np.log(posterior_root.diagonal()).sum()
    log_weights = np.empty(samples)
    log_control = np.empty(samples) if method == "control" else None
    for begin in range(0, samples, 128):
        end = min(samples, begin + 128)
        draw = rng.standard_normal((count, end - begin))
        if method == "control":
            scale = np.sqrt(rng.chisquare(df, end - begin) / df)
            if (scale == 0).any():
                raise ArithmeticError("the Student-t proposal generated an unrepresentable scale")
            draw /= scale
            chi2 = np.einsum("is,is->s", draw, draw)
            effects = beta[dimension:, None] + solve_triangular(posterior_root.T, draw, lower=False)
        else:
            effects = np.einsum("ij,js->is", np.tril(prior_root), draw)
        parameters = np.column_stack((np.broadcast_to(beta[:dimension], (end - begin, dimension)), effects.T))
        likelihood = sum(risk.log_likelihood_many(parameters, ties) for risk in risk_sets)
        log_weights[begin:end] = likelihood - integrated
        if method == "control":
            whitened = solve_triangular(prior_root, effects, lower=True)
            penalty = .5 * np.einsum("is,is->s", whitened, whitened)
            proposal = (gammaln((count + df) / 2) - gammaln(df / 2)
                        + posterior_log_root - .5 * count * np.log(np.pi * df)
                        - .5 * (count + df) * np.log1p(chi2 / df))
            log_weights[begin:end] += prior_log_density - penalty - proposal
            log_control[begin:end] = posterior_log_root - gaussian_constant - .5 * chi2 - proposal

    largest = np.max(log_weights)
    weights = np.exp(log_weights - largest)
    effective = np.clip(weights.sum()**2 / np.square(weights).sum(), 1., samples)
    if log_control is None:
        shift = largest
        estimate = weights.mean()
        variation = weights.std(ddof=1)
    else:
        # The matched Gaussian integrates to one in Laplace-normalized units.
        shift = max(0., largest, np.max(log_control))
        differences = np.exp(log_weights - shift) - np.exp(log_control - shift)
        estimate = np.exp(-shift) + differences.mean()
        variation = differences.std(ddof=1)
    if not np.isfinite(estimate) or estimate <= 0:
        raise ArithmeticError("Laplace refinement did not estimate a positive marginal likelihood")
    correction = float(shift + np.log(estimate))
    return CoxLaplaceRefinement(correction, float(variation / (np.sqrt(samples) * estimate)),
                               float(integrated + correction), float(effective), int(samples), method)
