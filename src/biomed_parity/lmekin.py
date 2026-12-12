"""Gaussian linear mixed models with specified covariance kernels."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.optimize import minimize
from scipy.special import ndtri, stdtrit

from ._covariance_kernels import _kernel_components
from ._gaussian_inference import GaussianContrast, GaussianJointTest, SatterthwaiteInference, satterthwaite
from ._lmekin_sparse import SparsePredictionError, fit_sparse
from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class GaussianPrediction:
    """Point estimates and pointwise Gaussian intervals."""

    estimate: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


@dataclass(frozen=True)
class GaussianKernelFit:
    """GLS, variance components and conditional means from a Gaussian mixed fit."""

    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    kernel_ratios: NDArray[np.float64]
    kernel_scales: NDArray[np.float64]
    residual_variance: float
    random_effects: NDArray[np.float64]
    random_covariance: NDArray[np.float64] | sparse.spmatrix
    marginal_mean: NDArray[np.float64]
    conditional_mean: NDArray[np.float64]
    log_likelihood: float
    method: str
    prediction_error_covariance: NDArray[np.float64] | SparsePredictionError | None = None
    known_ratio_df: int | None = None
    inference: SatterthwaiteInference | None = None

    def contrast(self, contrasts: ArrayLike, *, null: ArrayLike = 0., confidence_level: float = .95) -> GaussianContrast:
        """Return separate Satterthwaite t tests for rows of a fixed contrast matrix."""
        if self.inference is None:
            raise ValueError("fit with small_sample=True for Satterthwaite contrasts")
        return self.inference.contrasts(self, contrasts, null, confidence_level)

    def joint_test(self, contrasts: ArrayLike, *, null: ArrayLike = 0.) -> GaussianJointTest:
        """Test a joint linear hypothesis with a Satterthwaite denominator df."""
        if self.inference is None:
            raise ValueError("fit with small_sample=True for a Satterthwaite joint test")
        return self.inference.joint_test(self, contrasts, null)

    def predict(self, covariates: ArrayLike, random_design: ArrayLike | None = None, *,
                offset: ArrayLike = 0., observation_precision: ArrayLike | None = None,
                confidence_level: float = .95, interval: Literal["normal", "t"] = "normal") -> GaussianPrediction:
        """Predict fixed contrasts or latent means at the fitted variance components.

        Supply a random design for BLUPs and observation_precision for future
        independent measurement noise relative to the fitted residual variance.
        Exact t intervals require all kernel ratios to be supplied at fitting.
        """
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one")
        fixed = np.atleast_2d(np.asarray(covariates))
        if (fixed.ndim != 2 or not len(fixed) or fixed.shape[1] != len(self.coefficients)
                or fixed.dtype.kind not in "buif" or not np.isfinite(fixed).all()):
            raise ValueError("covariates must have one finite column per fixed effect")
        design, coefficients, covariance = fixed, self.coefficients, self.covariance
        if random_design is not None:
            random = sparse.csr_matrix(random_design) if sparse.issparse(random_design) else np.atleast_2d(random_design)
            values = random.data if sparse.issparse(random) else random
            if (random.shape != (len(fixed), len(self.random_effects)) or random.dtype.kind not in "buif"
                    or not np.isfinite(values).all()):
                raise ValueError("random_design must match the prediction rows and fitted random effects")
            if self.prediction_error_covariance is None:
                raise ValueError("the model lacks joint prediction error covariance")
            design = (sparse.hstack((fixed, random), format="csr") if sparse.issparse(random)
                      else np.column_stack((fixed, random)))
            coefficients = np.r_[self.coefficients, self.random_effects]
            covariance = self.prediction_error_covariance
        shift = _numeric_vector(np.atleast_1d(offset), "offset")
        if shift.size not in (1, len(fixed)):
            raise ValueError("offset must be scalar or aligned to the prediction rows")
        if isinstance(covariance, SparsePredictionError):
            estimate = shift + (design @ coefficients if sparse.issparse(design)
                                else np.einsum("ij,j->i", design, coefficients))
            variance = covariance.row_variances(design)
        elif sparse.issparse(design):
            estimate = shift + design @ coefficients
            variance = np.asarray(design.multiply(design @ covariance).sum(axis=1)).ravel()
        else:
            estimate = shift + np.einsum("ij,j->i", design, coefficients)
            variance = np.einsum("ni,ij,nj->n", design, covariance, design)
        if observation_precision is not None:
            precision = _numeric_vector(np.atleast_1d(observation_precision), "observation_precision")
            if precision.size not in (1, len(fixed)) or np.any(precision <= 0):
                raise ValueError("observation_precision must be positive and scalar or aligned to the rows")
            variance += self.residual_variance / precision
        se = np.sqrt(np.maximum(0., variance))
        tail = (1 - confidence_level) / 2
        if interval == "t":
            if self.known_ratio_df is None:
                raise ValueError("t intervals require all kernel ratios to be fixed")
            if self.method == "ML":
                se *= np.sqrt(len(self.marginal_mean) / self.known_ratio_df)
            radius = -stdtrit(self.known_ratio_df, tail) * se
        elif interval == "normal":
            radius = -ndtri(tail) * se
        else:
            raise ValueError("interval must be normal or t")
        return GaussianPrediction(estimate, se, estimate - radius, estimate + radius)


def lmekin(
    response: ArrayLike,
    covariates: ArrayLike,
    random_design: ArrayLike,
    covariance_kernels: ArrayLike,
    *,
    kernel_ratios: Sequence[float | None] | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    method: Literal["ML", "REML"] = "ML",
    small_sample: bool = False,
) -> GaussianKernelFit:
    """Fit a Gaussian mixed model by profiling the residual variance.

    ``covariates`` is the fixed design, including an intercept if needed.
    ``random_design`` maps coefficients to rows, and each kernel is in its
    column order. A fixed ``kernel_ratios`` entry specifies that kernel's
    scale relative to the residual variance, as with ``lmekin(vfixed=...)``.
    ``None`` entries are estimated. Positive weights multiply residual
    precision, and offsets enter the mean with coefficient one.
    """
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    response = _numeric_vector(response, "response")
    n = len(response)
    fixed = np.asarray(covariates)
    random = sparse.csr_matrix(random_design) if sparse.issparse(random_design) else np.asarray(random_design)
    for matrix, name in ((fixed, "covariates"), (random, "random_design")):
        values = matrix.data if sparse.issparse(matrix) else matrix
        if (matrix.ndim != 2 or matrix.shape[0] != n or matrix.dtype.kind not in "buif"
                or not np.isfinite(values).all()):
            raise ValueError(f"{name} must be a finite numeric matrix with one row per response")
    if not random.shape[1]:
        raise ValueError("random_design must contain at least one column")
    width = fixed.shape[1]
    if width >= n or (width and np.linalg.matrix_rank(fixed) != width):
        raise ValueError("the fixed design must have full column rank and residual degrees of freedom")
    weights = np.ones(n) if weights is None else _numeric_vector(weights, "weights")
    if weights.shape != response.shape or np.any(weights <= 0):
        raise ValueError("weights must have one positive value per response")
    offset = np.zeros(n) if offset is None else _numeric_vector(offset, "offset")
    if offset.shape != response.shape:
        raise ValueError("offset must have one value per response")
    fixed = fixed.astype(float)
    random = random.astype(float)
    response = response - offset
    if (sparse.issparse(random) or sparse.issparse(covariance_kernels)
            or (isinstance(covariance_kernels, Sequence) and any(sparse.issparse(k) for k in covariance_kernels))):
        return fit_sparse(response, fixed, sparse.csr_matrix(random), covariance_kernels,
                          kernel_ratios, weights, offset, method, small_sample)
    kernels, ratios, estimate = _kernel_components(covariance_kernels, random.shape[1], kernel_ratios,
                                                  scale_name="kernel_ratios")
    observed = np.einsum("ni,kij->knj", random, kernels)
    observed = np.einsum("kni,mi->knm", observed, random)
    noise = np.diag(1 / weights)
    divisor = n - width if method == "REML" else n
    active = observed[estimate].diagonal(axis1=1, axis2=2).mean(axis=1)
    if np.any(active <= 0):
        raise ValueError("each estimated kernel must contribute variance in the random design")
    variable = observed[estimate] / active[:, None, None]
    fixed_covariance = noise + np.einsum("k,kij->ij", ratios[~estimate], observed[~estimate])
    if len(active):
        components = np.concatenate((fixed_covariance[None], variable))
        components /= np.linalg.norm(components.reshape(len(components), -1), axis=1)[:, None, None]
        if method == "REML" and width:
            contrasts = qr(fixed, mode="full")[0][:, width:]
            components = np.einsum("kni,nj->kji", components, contrasts)
            components = np.einsum("kjn,ni->kji", components, contrasts)
        if np.linalg.matrix_rank(components.reshape(len(components), -1)) != len(components):
            raise ValueError("the residual and estimated covariance components are not separately identifiable")
    identity = np.eye(n)

    def profile(parameters, *, return_fit=False, inference=False):
        covariance = fixed_covariance + np.einsum("k,kij->ij", parameters, variable)
        factor = cho_factor(covariance, lower=True)
        weighted_fixed = cho_solve(factor, fixed)
        fixed_information = np.einsum("ni,nj->ij", fixed, weighted_fixed)
        fixed_root = cho_factor(fixed_information, lower=True)
        fixed_inverse = cho_solve(fixed_root, np.eye(width))
        coefficients = np.einsum("ij,nj,n->i", fixed_inverse, weighted_fixed, response)
        residual = response - np.einsum("ni,i->n", fixed, coefficients)
        solved_residual = cho_solve(factor, residual)
        residual_variance = float(np.dot(residual, solved_residual) / divisor)
        if residual_variance <= np.finfo(float).tiny:
            raise ValueError("the response must have variation after the fixed effects")
        determinant = 2 * np.log(factor[0].diagonal()).sum()
        if method == "REML":
            determinant += 2 * np.log(fixed_root[0].diagonal()).sum()
        objective = .5 * (divisor * (np.log(2 * np.pi * residual_variance) + 1) + determinant)
        if inference:
            return objective, residual_variance, fixed_inverse

        if return_fit:
            selected = ratios.copy()
            selected[estimate] = parameters / active
            prior = np.einsum("k,kij->ij", selected, kernels)
            effect = np.einsum("ij,nj,n->i", prior, random, solved_residual)
            mean = offset + np.einsum("ni,i->n", fixed, coefficients)
            conditional = mean + np.einsum("ni,i->n", random, effect)
            # Block inverse of the mixed-model equations in observation space.
            # This form also handles singular kernels and zero components.
            cross = np.einsum("ni,ij->nj", random, prior)
            adjustment = np.einsum("ni,nj->ij", weighted_fixed, cross)
            fixed_random = -np.einsum("ij,jk->ik", fixed_inverse, adjustment)
            random_error = prior - np.einsum("ni,nj->ij", cross, cho_solve(factor, cross))
            random_error -= np.einsum("ki,kj->ij", adjustment, fixed_random)
            joint = np.block([[fixed_inverse, fixed_random], [fixed_random.T, random_error]])
            correction = (satterthwaite(profile, parameters, divisor, residual_variance, residual_variance * fixed_inverse)
                          if small_sample else None)
            return GaussianKernelFit(coefficients, residual_variance * fixed_inverse, selected,
                                     residual_variance * selected, residual_variance, effect,
                                     residual_variance * prior, mean, conditional, -float(objective), method,
                                     residual_variance * joint, None if len(active) else n - width, correction)

        precision = cho_solve(factor, identity)
        if method == "REML":
            projection = np.einsum("ni,ij->nj", weighted_fixed, fixed_inverse)
            precision -= np.einsum("ni,mi->nm", projection, weighted_fixed)
        trace = np.einsum("ij,kji->k", precision, variable)
        quadratic = np.einsum("i,kij,j->k", solved_residual, variable, solved_residual)
        return objective, .5 * (trace - quadratic / residual_variance)

    parameters = np.ones(len(active))
    if len(parameters):
        fit = minimize(profile, parameters, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(parameters),
                       options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 300})
        if not fit.success:
            raise ArithmeticError("the Gaussian covariance components did not converge")
        parameters = fit.x
    return profile(parameters, return_fit=True)
