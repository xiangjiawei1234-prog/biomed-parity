"""Adaptive quadrature for a cumulative-probability random-intercept model."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, roots_hermitenorm

from .rms_ordinal import _interval_terms


def _nonzero_product(ratio, derivative):
    return np.multiply(ratio, derivative, out=np.zeros_like(ratio), where=ratio != 0)


@dataclass(frozen=True)
class _ClusteredOrdinalLikelihood:
    x: np.ndarray
    offset: np.ndarray
    weight: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    has_lower: np.ndarray
    has_upper: np.ndarray
    groups: np.ndarray
    starts: np.ndarray
    n_thresholds: int
    family: str
    penalty: np.ndarray
    mixture: np.ndarray | None
    order: int

    def grouped(self, values):
        return np.add.reduceat(values, self.starts, axis=-1)

    def terms(self, alpha, eta):
        return _interval_terms(eta, alpha, self.lower, self.upper, self.has_lower, self.has_upper, self.family)

    def unpack(self, parameters):
        k = self.n_thresholds
        p = self.x.shape[1]
        with np.errstate(over="ignore"):
            gaps = np.exp(parameters[1:k])
            alpha = parameters[0] - np.r_[0., np.cumsum(gaps)]
            beta = parameters[k:k + p]
            sigma = np.exp(parameters[k + p])
        if self.mixture is None:
            loading = np.full(len(self.weight), sigma)
            loading_gradient = loading[:, None]
        else:
            sigma1 = sigma * (1 - self.mixture)
            loading = sigma1 + parameters[-1] * self.mixture
            loading_gradient = np.column_stack((sigma1, self.mixture))
        return alpha, beta, gaps, loading, loading_gradient

    def mode(self, alpha, linear, loading):
        locations = np.zeros(len(self.starts))
        if self.family == "cauchit":
            # Its heavy tails can give several local optima. Start from the
            # highest posterior value on a short grid of normal coordinates.
            grid = np.arange(-4., 5.)
            constants = grid[:, None] * loading
            values = self.grouped(self.weight * self.terms(alpha, linear + constants)[0]) - grid[:, None]**2 / 2
            locations = grid[np.argmax(values, axis=0)]
        for _ in range(80):
            eta = linear + loading * locations[self.groups]
            log_p, lo, hi, d_lo, d_hi = self.terms(alpha, eta)
            score = lo + hi
            second = _nonzero_product(lo, d_lo) + _nonzero_product(hi, d_hi) - score**2
            gradient = self.grouped(self.weight * loading * score) - locations
            precision = 1 - self.grouped(self.weight * loading**2 * second)
            if (np.abs(gradient) <= 5e-10 * (1 + np.abs(locations))).all():
                if np.any(precision <= 0):
                    raise ArithmeticError("conditional mode has nonpositive curvature")
                return locations, precision, eta, lo, hi, d_lo, d_hi, score, second
            log_density = self.grouped(self.weight * log_p) - locations**2 / 2
            step = np.clip(gradient / np.maximum(precision, 1e-6), -3., 3.)
            for _ in range(26):
                candidate = locations + step
                new_eta = linear + loading * candidate[self.groups]
                updated = self.grouped(self.weight * self.terms(alpha, new_eta)[0]) - candidate**2 / 2
                accept = updated >= log_density - 1e-14 * (1 + abs(log_density))
                if accept.all():
                    locations = candidate
                    break
                step[~accept] *= .5
            else:
                raise ArithmeticError("conditional mode line search failed")
        raise ArithmeticError("conditional modes did not converge")

    def _density_curvature(self, eta, derivative):
        if self.family == "logistic":
            return -.5 * (1 - derivative**2)
        if self.family == "probit":
            return -1.
        if self.family == "cloglog":
            return derivative - 1
        if self.family == "loglog":
            return -1 - derivative
        inverse_radius = 1 / np.hypot(1, eta)
        return 2 * inverse_radius**2 * (1 - 2 * inverse_radius**2)

    def objective(self, parameters):
        alpha, beta, gaps, loading, loading_gradient = self.unpack(parameters)
        if not np.isfinite(alpha).all() or np.any(np.diff(alpha) >= 0):
            return np.inf, np.zeros_like(parameters)
        linear = np.einsum("ij,j->i", self.x, beta) + self.offset
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                return self._integrate(alpha, beta, gaps, loading, loading_gradient, linear)
        except ArithmeticError:
            return np.inf, np.zeros_like(parameters)

    def _integrate(self, alpha, beta, gaps, loading, loading_gradient, linear):
        mode, precision, eta, lo, hi, d_lo, d_hi, score, second = self.mode(alpha, linear, loading)
        nodes, weights = roots_hermitenorm(self.order)
        width = 1 / np.sqrt(precision)
        z = mode + nodes[:, None] * width
        log_p, quad_lo, quad_hi, _, _ = self.terms(alpha, linear + loading * z[:, self.groups])
        log_kernel = (self.grouped(self.weight * log_p) - .5 * z**2 + .5 * nodes[:, None]**2
                      + np.log(weights[:, None] / np.sqrt(2 * np.pi)))
        normalizer = logsumexp(log_kernel, axis=0)
        posterior = np.exp(log_kernel - normalizer)
        value = np.sum(normalizer + np.log(width)) - .5 * beta @ self.penalty @ beta

        quad_score = quad_lo + quad_hi
        row_weight = self.weight * posterior[:, self.groups]
        slope_score = np.sum(row_weight * quad_score, axis=0)
        lower_score = np.sum(row_weight * quad_lo, axis=0)
        upper_score = np.sum(row_weight * quad_hi, axis=0)
        variance_score = np.sum(row_weight * quad_score * z[:, self.groups], axis=0)

        # The mode and its curvature move with the parameters. Accounting
        # for both derivatives makes the gradient valid even for one node.
        node_derivative = self.grouped(self.weight * loading * quad_score) - z
        width_score = np.sum(posterior * node_derivative * nodes[:, None], axis=0) + 1 / width
        factor = .5 * width_score * width / precision
        dd_lo = d_lo**2 + self._density_curvature(alpha[self.lower] + eta, d_lo)
        dd_hi = d_hi**2 + self._density_curvature(alpha[self.upper] + eta, d_hi)
        second_ratio = second + score**2
        third = (_nonzero_product(lo, dd_lo) + _nonzero_product(hi, dd_hi)
                 - 3 * score * second_ratio + 2 * score**3)
        total_third = self.grouped(self.weight * loading**3 * third)
        mode_score = (np.sum(posterior * node_derivative, axis=0) + factor * total_third) / precision
        move = self.weight * loading * mode_score[self.groups]
        reshape = self.weight * loading**2 * factor[self.groups]

        def adjust(score_at_nodes, ratio, derivative, curvature):
            s = derivative - score
            h = curvature - second_ratio - 2 * score * s
            return score_at_nodes + _nonzero_product(ratio, move * s + reshape * h)

        lo_score = adjust(lower_score, lo, d_lo, dd_lo)
        hi_score = adjust(upper_score, hi, d_hi, dd_hi)
        threshold = (np.bincount(self.lower, lo_score, minlength=self.n_thresholds)
                     + np.bincount(self.upper, hi_score, minlength=self.n_thresholds))
        slope_score += move * second + reshape * third
        slope = np.einsum("ij,i->j", self.x, slope_score) - self.penalty @ beta
        # This product rule stays finite when the mixed random loading is zero.
        dz = mode[self.groups]
        variance_score += self.weight * (
            mode_score[self.groups] * (score + loading * dz * second)
            + factor[self.groups] * (2 * loading * second + loading**2 * dz * third)
        )
        scale = np.einsum("ij,i->j", loading_gradient, variance_score)
        gradient = np.r_[threshold.sum(), -gaps * np.cumsum(threshold[:0:-1])[::-1], slope, scale]
        total = self.weight.sum()
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ArithmeticError("ordinal likelihood or score is nonfinite")
        return -float(value / total), -gradient / total
