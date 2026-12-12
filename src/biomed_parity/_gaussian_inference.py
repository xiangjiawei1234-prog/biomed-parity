"""Satterthwaite inference for fixed-effect contrasts."""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.special import fdtrc, stdtr, stdtrit


@dataclass(frozen=True)
class GaussianContrast:
    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    df: NDArray[np.float64]
    statistic: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


@dataclass(frozen=True)
class GaussianJointTest:
    statistic: float
    numerator_df: int
    denominator_df: float
    pvalue: float


@dataclass(frozen=True)
class SatterthwaiteInference:
    log_scale_covariance: NDArray[np.float64]
    covariance_derivatives: NDArray[np.float64]

    @staticmethod
    def _hypothesis(fit, contrasts, null):
        matrix = np.atleast_2d(np.asarray(contrasts, dtype=float))
        if (matrix.ndim != 2 or not len(matrix) or matrix.shape[1] != len(fit.coefficients)
                or not np.isfinite(matrix).all() or np.any(~np.any(matrix, axis=1))):
            raise ValueError("each contrast must be finite, nonzero and match the fixed coefficients")
        null = np.asarray(null, dtype=float)
        if null.shape not in ((), (len(matrix),)) or not np.isfinite(null).all():
            raise ValueError("null must be a finite scalar or one value per contrast")
        return matrix, np.broadcast_to(null, (len(matrix),))

    def joint_test(self, fit, contrasts, null):
        matrix, null = self._hypothesis(fit, contrasts, null)
        covariance = np.einsum("ni,ij,mj->nm", matrix, fit.covariance, matrix)
        values, vectors = np.linalg.eigh(covariance)
        keep = values > np.sqrt(np.finfo(float).eps) * values[-1]
        rank = int(keep.sum())
        if not rank:
            raise ValueError("the contrast must have positive rank")
        if not keep.all() and not np.allclose(np.einsum("ij,i->j", vectors[:, ~keep], null), 0., atol=1e-10):
            raise ValueError("the null values are inconsistent with dependent contrast rows")
        basis = vectors[:, keep].T
        rotated = np.einsum("ij,jk->ik", basis, matrix)
        target = np.einsum("ij,j->i", basis, null)
        tests = self.contrasts(fit, rotated, target, .95)
        statistic = float(np.mean(tests.statistic**2))
        if np.ptp(tests.df) < 1e-8:
            denominator = float(tests.df.mean())
        elif np.any(tests.df <= 2):
            denominator = 2.
        else:
            denominator = 2 + rank / float(np.sum(1 / (tests.df - 2)))
        return GaussianJointTest(statistic, rank, denominator, float(fdtrc(rank, denominator, statistic)))

    def contrasts(self, fit, contrasts, null, confidence_level):
        matrix, null = self._hypothesis(fit, contrasts, null)
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one")
        estimate = np.einsum("ij,j->i", matrix, fit.coefficients)
        variance = np.einsum("ni,ij,nj->n", matrix, fit.covariance, matrix)
        gradient = np.einsum("ni,kij,nj->nk", matrix, self.covariance_derivatives, matrix)
        uncertainty = np.einsum("ni,ij,nj->n", gradient, self.log_scale_covariance, gradient)
        if np.any(variance <= 0) or np.any(uncertainty <= 0):
            raise ArithmeticError("contrast variance and its estimated uncertainty must be positive")
        df = 2 * variance**2 / uncertainty
        se = np.sqrt(variance)
        if fit.known_ratio_df is not None:
            df.fill(fit.known_ratio_df)
            if fit.method == "ML":
                se *= np.sqrt(len(fit.marginal_mean) / fit.known_ratio_df)
        statistic = (estimate - null) / se
        radius = -stdtrit(df, (1 - confidence_level) / 2) * se
        return GaussianContrast(estimate, se, df, statistic, 2 * stdtr(df, -np.abs(statistic)),
                                estimate - radius, estimate + radius)


def satterthwaite(profile, parameters, divisor, residual, fixed_covariance):
    """Observed curvature in log ratios and log residual variance."""
    if np.any(parameters <= 0):
        raise ValueError("Satterthwaite inference requires interior variance estimates")
    count = len(parameters)
    information = np.empty((count + 1, count + 1))
    information[-1, -1] = divisor / 2
    derivatives = np.empty((count + 1, *fixed_covariance.shape))
    derivatives[-1] = fixed_covariance
    step = .001
    directions = np.eye(count) * step
    # At a given ratio the residual variance has a closed-form optimum.
    # Recover the unprofiled likelihood with residual variance held fixed.
    def evaluate(change):
        value, scale, inverse = profile(parameters * np.exp(change), inference=True)
        difference = np.log(scale / residual)
        return value + divisor / 2 * (np.expm1(difference) - difference), scale, inverse

    if count:
        center = evaluate(np.zeros(count))[0]
    for i, direction in enumerate(directions):
        plus, upper, inverse_upper = evaluate(direction)
        minus, lower, inverse_lower = evaluate(-direction)
        derivatives[i] = residual * (inverse_upper - inverse_lower) / (2 * step)
        information[i, i] = (plus - 2 * center + minus) / step**2
        information[i, -1] = information[-1, i] = -divisor * (upper - lower) / (4 * step * residual)
        for j in range(i):
            other = directions[j]
            mixed = (evaluate(direction + other)[0] - evaluate(direction - other)[0]
                     - evaluate(-direction + other)[0] + evaluate(-direction - other)[0])
            information[i, j] = information[j, i] = mixed / (4 * step**2)
    try:
        covariance = cho_solve(cho_factor(information), np.eye(count + 1))
    except np.linalg.LinAlgError as error:
        raise ArithmeticError("variance-component information must be positive definite") from error
    return SatterthwaiteInference(covariance, derivatives)
