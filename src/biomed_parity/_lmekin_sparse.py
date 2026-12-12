"""Gaussian kernel fitting in random-effect space, with sparse factorization."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from ._covariance_kernels import _kernel_scales
from ._gaussian_inference import satterthwaite


def _sparse_kernels(kernels, size):
    if sparse.issparse(kernels) or isinstance(kernels, np.ndarray) and kernels.ndim == 2:
        kernels = [kernels]
    elif not any(sparse.issparse(item) for item in kernels) and np.ndim(kernels) == 2:
        kernels = [kernels]
    result = []
    for raw in kernels:
        kernel = sparse.csc_matrix(raw)
        if kernel.shape != (size, size) or kernel.dtype.kind not in "buif" or not np.isfinite(kernel.data).all():
            raise ValueError("covariance_kernels must contain finite square matrices in random-effect order")
        kernel = kernel.astype(float, copy=False)
        if abs(kernel - kernel.T).max() > 1e-12 * (1 + abs(kernel).max()):
            raise ValueError("each covariance kernel must be symmetric")
        kernel = (kernel + kernel.T) * .5
        norm = np.linalg.norm(kernel.data)
        diagonal = kernel.diagonal()
        if not norm or np.min(diagonal) < -1e-11 * norm:
            raise ValueError("each covariance kernel must be nonzero and positive semidefinite")
        if size > 1 and np.any(2 * diagonal < abs(kernel).sum(axis=1).A1):
            minimum = eigsh(kernel, k=1, which="SA", return_eigenvectors=False,
                            v0=np.random.default_rng(0).normal(size=size))[0]
            if minimum < -1e-11 * norm:
                raise ValueError("each covariance kernel must be positive semidefinite")
        result.append(kernel)
    if not result:
        raise ValueError("at least one covariance kernel is required")
    return result


def _check_components(kernels, ratios, estimate, gram, projected, dimension):
    # In whitened coordinates, P removes the fixed design for REML.
    # tr(P Z K_i Z' P Z K_j Z') uses only Z'Z and Z'Q, where P = I - QQ'.
    products = [kernel @ gram for kernel in kernels]
    projected_kernels = [kernel @ projected for kernel in kernels]
    compressed = [np.einsum("ki,kj->ij", projected, value) for value in projected_kernels]
    inner = np.empty((len(kernels) + 1, len(kernels) + 1))
    inner[0, 0] = dimension
    for i, product in enumerate(products):
        trace = product.diagonal().sum()
        remaining = trace - np.trace(compressed[i])
        if estimate[i] and remaining <= 1e-12 * trace:
            raise ValueError("the residual and estimated covariance components are not separately identifiable")
        inner[0, i + 1] = inner[i + 1, 0] = remaining
        for j in range(i + 1):
            value = product.multiply(products[j].T).sum()
            value -= 2 * np.sum(projected_kernels[i] * (gram @ projected_kernels[j]))
            value += np.sum(compressed[i] * compressed[j])
            inner[i + 1, j + 1] = inner[j + 1, i + 1] = value
    mix = np.eye(len(kernels) + 1)[:, np.r_[True, estimate]]
    mix[1:, 0] = np.where(estimate, 0., ratios)
    components = np.einsum("ki,kl,lj->ij", mix, inner, mix)
    norms = np.sqrt(np.maximum(0., components.diagonal()))
    if np.any(norms == 0) or np.linalg.matrix_rank(components / np.outer(norms, norms)) < len(norms):
        raise ValueError("the residual and estimated covariance components are not separately identifiable")


class SparsePredictionError(LinearOperator):
    """Joint error covariance with a diagonal shortcut for independent effects."""

    def __init__(self, inverse, adjustment, factor, prior, variance, diagonal):
        self.inverse = inverse
        self.adjustment = adjustment
        self.factor = factor
        self.prior = prior
        self.variance = variance
        self.diagonal_error = diagonal
        size = len(inverse) + prior.shape[0]
        super().__init__(dtype=np.dtype(float), shape=(size, size))

    def _matvec(self, values):
        width = len(self.inverse)
        random = values[width:]
        contrast = values[:width] - np.einsum("ij,j...->i...", self.adjustment.T, random)
        fixed_part = np.einsum("ij,j...->i...", self.inverse, contrast)
        random_part = self.factor.solve(self.prior @ random) - np.einsum("ij,j...->i...", self.adjustment, fixed_part)
        return self.variance * np.concatenate((fixed_part, random_part))

    _matmat = _matvec
    _rmatvec = _matvec

    def row_variances(self, design):
        if self.diagonal_error is not None and sparse.issparse(design):
            width = len(self.inverse)
            random = design[:, width:]
            contrast = design[:, :width].toarray() - random @ self.adjustment
            fixed = np.einsum("ni,ij,nj->n", contrast, self.inverse, contrast)
            return self.variance * (fixed + random.power(2) @ self.diagonal_error)
        variance = np.empty(design.shape[0])
        block = max(1, min(64, 500000 // self.shape[0]))
        for start in range(0, len(variance), block):
            rows = design[start:start + block]
            if sparse.issparse(rows):
                rows = rows.toarray()
            variance[start:start + block] = np.einsum("ij,ji->i", rows, self @ rows.T)
        return variance


def fit_sparse(response, fixed, random, kernels, ratios, weights, offset, method, small_sample):
    from .lmekin import GaussianKernelFit

    n, width = fixed.shape
    size = random.shape[1]
    kernels = _sparse_kernels(kernels, size)
    ratios, estimate = _kernel_scales(len(kernels), ratios, "kernel_ratios")
    root = np.sqrt(weights)
    design = random.multiply(root[:, None]).tocsc()
    x = fixed * root[:, None]
    y = response * root
    gram = (design.T @ design).tocsc()
    gram.eliminate_zeros()
    divisor = n - width if method == "REML" else n
    scales = np.array([kernel.multiply(gram).sum() / n for kernel, free in zip(kernels, estimate) if free])
    if estimate.any():
        if np.any(scales <= 0):
            raise ValueError("each estimated kernel must contribute variance in the random design")
        projected = design.T @ np.linalg.qr(x)[0] if method == "REML" else np.empty((size, 0))
        _check_components(kernels, ratios, estimate, gram, projected, divisor)
    identity = sparse.eye(size, format="csc")
    cross = design.T @ np.column_stack((x, y))
    log_noise = -np.log(weights).sum()

    def profile(parameters, return_fit=False, inference=False):
        selected = ratios.copy()
        selected[estimate] = parameters / scales
        prior = sum(kernel * ratio for kernel, ratio in zip(kernels, selected, strict=True))
        prior.eliminate_zeros()
        factor = splu((identity + prior @ gram).tocsc())
        solution = factor.solve(prior @ cross)
        adjustment = solution[:, :width]
        weighted_x = x - design @ adjustment
        info = np.einsum("ni,nj->ij", x, weighted_x)
        fixed_root = cho_factor(info, lower=True)
        inverse = cho_solve(fixed_root, np.eye(width))
        beta = np.einsum("ij,nj,n->i", inverse, weighted_x, y)
        residual = y - np.einsum("ij,j->i", x, beta)
        effect = solution[:, -1] - np.einsum("ij,j->i", adjustment, beta)
        variance = np.dot(residual, residual - design @ effect) / divisor
        if variance <= np.finfo(float).tiny:
            raise ValueError("the response must have variation after the fixed effects")
        determinant = log_noise + np.log(np.abs(factor.U.diagonal())).sum()
        if method == "REML":
            determinant += 2 * np.log(fixed_root[0].diagonal()).sum()
        objective = .5 * (divisor * (np.log(2 * np.pi * variance) + 1) + determinant)
        if inference:
            return objective, variance, inverse
        if not return_fit:
            return objective
        mean = offset + np.einsum("ij,j->i", fixed, beta)
        diagonal = None
        if prior.nnz == np.count_nonzero(prior.diagonal()) and gram.nnz == np.count_nonzero(gram.diagonal()):
            diagonal = prior.diagonal() / (1 + prior.diagonal() * gram.diagonal())
        joint = SparsePredictionError(inverse, adjustment, factor, prior, variance, diagonal)
        correction = (satterthwaite(profile, parameters, divisor, variance, variance * inverse)
                      if small_sample else None)
        return GaussianKernelFit(beta, variance * inverse, selected, variance * selected, float(variance),
                                 effect, variance * prior, mean, mean + random @ effect, -float(objective),
                                 method, joint, None if estimate.any() else n - width, correction)

    parameters = np.ones(len(scales))
    if len(parameters):
        fit = minimize(profile, parameters, jac="3-point", method="L-BFGS-B", bounds=[(0, None)] * len(parameters),
                       options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 300})
        if not fit.success:
            raise ArithmeticError("the sparse Gaussian covariance components did not converge")
        parameters = fit.x
    return profile(parameters, return_fit=True)
