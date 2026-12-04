"""Laplace ordinal probit initialization for substantive mixed imputation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri

from .rms_ordinal import _interval_terms


@dataclass(frozen=True)
class _OrdinalProbitPrior:
    fixed: np.ndarray
    random: np.ndarray
    response: np.ndarray
    group: np.ndarray
    starts: np.ndarray
    n_thresholds: int

    def grouped(self, values):
        return np.add.reduceat(values, self.starts, axis=0)

    def objective(self, parameters):
        width = self.random.shape[1]
        k, p = self.n_thresholds, self.fixed.shape[1]
        factor = np.zeros((width, width))
        factor[np.tril_indices(width)] = parameters[k + p:]
        alpha = parameters[0] - np.r_[0., np.cumsum(np.exp(parameters[1:k]))]
        linear = np.einsum("ni,i->n", self.fixed, parameters[k:k + p])
        random = np.einsum("ni,ij->nj", self.random, factor)
        lower = np.maximum(self.response - 1, 0)
        upper = np.minimum(self.response, k - 1)
        has_lower, has_upper = self.response > 0, self.response < k

        def terms(location):
            eta = linear + np.einsum("ni,ni->n", random, location[self.group])
            return _interval_terms(eta, alpha, lower, upper, has_lower, has_upper, "probit")

        modes = np.zeros((len(self.starts), width))
        outer = random[:, :, None] * random[:, None, :]
        identity = np.eye(width)
        for _ in range(70):
            log_p, r1, r2, slope1, slope2 = terms(modes)
            score = r1 + r2
            curvature = np.maximum(score ** 2 - r1 * slope1 - r2 * slope2, 0.)
            gradient = self.grouped(score[:, None] * random) - modes
            precision = identity + self.grouped(curvature[:, None, None] * outer)
            loss = np.sum(modes ** 2, axis=1) / 2 - self.grouped(log_p)
            if (np.abs(gradient) < 5e-9 * (1 + np.abs(modes))).all():
                return loss.sum() + .5 * np.linalg.slogdet(precision)[1].sum()
            step = np.linalg.solve(precision, gradient[..., None])[..., 0]
            for _ in range(28):
                proposed = modes + step
                new_loss = np.sum(proposed ** 2, axis=1) / 2 - self.grouped(terms(proposed)[0])
                improved = new_loss <= loss + 1e-14 * (1 + loss)
                if improved.all():
                    modes = proposed
                    break
                step[~improved] *= .5
            else:
                raise ArithmeticError("ordinal mixed-model conditional line search failed")
        raise ArithmeticError("ordinal mixed-model conditional modes did not converge")


def _complete_case_ordinal(y, fixed, random, group, count):
    if not np.array_equal(np.unique(y), np.arange(count)):
        raise ValueError("complete cases must contain all substantive ordinal outcome levels")
    if np.linalg.matrix_rank(np.column_stack((fixed, np.ones(len(y))))) < fixed.shape[1] + 1:
        raise ValueError("the complete-case ordinal design needs full rank and must omit the intercept")
    thresholds = ndtri(np.cumsum(np.bincount(y.astype(int)))[:-1] / len(y))
    initial = np.r_[-thresholds[0], np.log(np.diff(thresholds)), np.zeros(fixed.shape[1])]
    _, group = np.unique(group, return_inverse=True)
    order = np.argsort(group, kind="stable")
    ordered = group[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    k = count - 1
    model = _OrdinalProbitPrior(fixed[order], random[order], y[order].astype(int), ordered, starts, k)
    triangle = np.tril_indices(random.shape[1])
    diagonal = triangle[0] == triangle[1]
    bounds = [(None, None)] + [(-10., 5.)] * (k - 1) + [(None, None)] * fixed.shape[1]
    bounds += [(0., None) if entry else (None, None) for entry in diagonal]
    best = None
    for scale in (.5, 1.5):
        try:
            candidate = minimize(model.objective, np.r_[initial, scale * diagonal], method="L-BFGS-B", bounds=bounds,
                                 jac="3-point", options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400})
        except ArithmeticError:
            continue
        if candidate.success and (best is None or candidate.fun < best.fun):
            best = candidate
    if best is None:
        raise ValueError("the complete-case ordinal probit mixed model needs a stable finite fit")
    coefficients = best.x[k:len(initial)]
    thresholds = -best.x[0] + np.r_[0., np.cumsum(np.exp(best.x[1:k]))]
    factor = np.zeros((random.shape[1], random.shape[1]))
    factor[triangle] = best.x[len(initial):]
    return coefficients, thresholds, factor @ factor.T
