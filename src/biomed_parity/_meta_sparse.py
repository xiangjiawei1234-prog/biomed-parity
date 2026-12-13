"""Sparse likelihood and covariance validation for Gaussian meta-regression."""

from copy import copy

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.sparse import csc_matrix, diags, eye, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .meta_multilevel import _VarianceOptimizer, _real_array


def _sparse_factor(matrix):
    try:
        factor = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
                      options={"SymmetricMode": True, "Equil": False})
    except RuntimeError as error:
        raise np.linalg.LinAlgError("covariance must be positive definite") from error
    pivots = factor.U.diagonal()
    if not np.array_equal(factor.perm_r, factor.perm_c) or np.any(pivots <= 0) or not np.isfinite(pivots).all():
        raise np.linalg.LinAlgError("covariance must be positive definite")
    return factor, float(np.log(pivots).sum())


def sparse_covariance(value, size, name, *, vector=False):
    if issparse(value):
        if value.shape != (size, size) or np.iscomplexobj(value):
            raise ValueError(f"{name} must be a real square matrix with one row per effect")
        result = csc_matrix(value, dtype=float, copy=True)
        if not np.isfinite(result.data).all():
            raise ValueError(f"{name} must contain finite values")
    else:
        matrix = _real_array(value, name)
        if vector and matrix.shape == (size,):
            if np.any(matrix < 0):
                raise ValueError(f"{name} variances must be nonnegative")
            return diags(matrix, format="csc")
        if matrix.shape != (size, size):
            raise ValueError(f"{name} must be square with one row per effect")
        result = csc_matrix(matrix)
    result.sum_duplicates()
    if not np.isfinite(result.data).all():
        raise ValueError(f"{name} must contain finite values")
    scale = max(float(np.max(np.abs(result.data), initial=0)), np.finfo(float).tiny)
    difference = result - result.T
    if np.max(np.abs(difference.data), initial=0) > 1e-10 * scale:
        raise ValueError(f"{name} must be symmetric")
    result = result * .5 + result.T * .5
    result.eliminate_zeros()
    try:
        _sparse_factor(result / scale + 1.00001e-10 * eye(size, format="csc"))
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive semidefinite") from error
    return result.tocsc()


def sparse_group_kernel(codes):
    indicators = csc_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)))
    return (indicators @ indicators.T).tocsc()


def sparse_gls(factor, effects, design):
    solved = factor.solve(np.column_stack((effects, design)))
    weighted_design = solved[:, 1:]
    info = design.T.dot(weighted_design)
    information = cho_factor((info + info.T) * .5, lower=True, check_finite=False)
    beta = cho_solve(information, design.T.dot(solved[:, 0]), check_finite=False)
    residual = effects - design.dot(beta)
    weighted_residual = solved[:, 0] - weighted_design.dot(beta)
    return beta, information, residual, weighted_residual, weighted_design


def _trace_indices(sampling, components):
    pattern = sampling.copy()
    pattern.data.fill(1)
    for component in components:
        present = component.copy()
        present.data.fill(1)
        pattern = pattern + present
    _, labels = connected_components(pattern, directed=False)
    order = np.argsort(labels, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(labels[order])) + 1, len(labels)]
    colors = np.empty(len(labels), dtype=np.intp)
    colors[order] = np.arange(len(labels)) - np.repeat(boundaries[:-1], np.diff(boundaries))
    positions = []
    for component in components:
        cells = component.tocoo()
        column_colors = colors[cells.col]
        indices = np.argsort(column_colors, kind="stable")
        positions.append((column_colors[indices], cells.row[indices], cells.data[indices]))
    return colors, positions


class SparseVarianceObjective(_VarianceOptimizer):
    def __init__(self, effects, sampling, components, design, method):
        basis, upper = qr(design, mode="economic", check_finite=False)
        self.basis = basis if method == "REML" else None
        orthogonal = effects - basis.dot(basis.T.dot(effects))
        scale = max(float(np.max(sampling.diagonal())), float(orthogonal.dot(orthogonal) / (len(effects) - design.shape[1])))
        if not np.isfinite(scale) or not scale > 0:
            raise ValueError("effects or sampling covariance exceed the supported numerical range")
        self.y = effects / np.sqrt(scale)
        self.sampling = sampling / scale
        self.scale = scale
        self.components = components
        self.design = design
        self.log_design_scale = float(np.log(np.abs(upper.diagonal())).sum())
        self.colors, self.positions = _trace_indices(sampling, components)

    def with_components(self, components):
        candidate = copy(self)
        candidate.components = components
        candidate.colors, candidate.positions = _trace_indices(self.sampling, components)
        return candidate

    def component_scales(self):
        return np.array([component.diagonal().mean() for component in self.components])

    def require_estimable(self, fixed):
        kernels = [kernel for kernel, variance in zip(self.components, fixed, strict=True) if np.isnan(variance)]
        self.require_estimable_kernels(kernels)

    def require_estimable_kernels(self, kernels):
        compact = [] if self.basis is None else [kernel.dot(self.basis) for kernel in kernels]
        gram = np.empty((len(kernels), len(kernels)))
        norms = np.array([np.linalg.norm(kernel.data) for kernel in kernels])
        for i, left in enumerate(kernels):
            for j, right in enumerate(kernels[:i + 1]):
                value = float(left.multiply(right).sum())
                if compact:
                    left_compact, right_compact = compact[i], compact[j]
                    value -= 2 * np.einsum("ij,ij->", left_compact, right_compact)
                    value += np.einsum("ij,ij->", self.basis.T.dot(left_compact), self.basis.T.dot(right_compact))
                gram[i, j] = gram[j, i] = value
        if len(kernels) and (np.any(norms == 0) or np.linalg.eigvalsh(gram / norms / norms[:, None])[0] <= 1e-11):
            raise ValueError("estimated variance components are not identifiable under this design")

    def covariance(self, variances):
        result = self.sampling.copy()
        for value, component in zip(variances, self.components, strict=True):
            if value:
                result = result + value * component
        return result.tocsc()

    def _traces(self, factor):
        traces = np.zeros(len(self.components))
        color_count = int(self.colors.max()) + 1
        for start in range(0, color_count, 32):
            stop = min(start + 32, color_count)
            rows = np.flatnonzero((self.colors >= start) & (self.colors < stop))
            rhs = np.zeros((len(self.y), stop - start))
            rhs[rows, self.colors[rows] - start] = 1
            selected = factor.solve(rhs)
            for i, (colors, kernels_rows, data) in enumerate(self.positions):
                span = slice(*np.searchsorted(colors, [start, stop]))
                traces[i] += data[span].dot(selected[kernels_rows[span], colors[span] - start])
        return traces

    def evaluate(self, variances, *, gradient):
        try:
            factor, determinant = _sparse_factor(self.covariance(variances))
            _, information, residual, weighted_residual, weighted_design = sparse_gls(factor, self.y, self.design)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(variances)
        nll = .5 * (determinant + max(float(residual.dot(weighted_residual)), 0.0))
        if self.basis is not None:
            nll += np.log(information[0].diagonal()).sum() - self.log_design_scale
        if not gradient or not len(variances):
            return float(nll), np.zeros_like(variances)
        score = self._traces(factor)
        for i, kernel in enumerate(self.components):
            score[i] -= weighted_residual.dot(kernel.dot(weighted_residual))
            if self.basis is not None:
                gram = weighted_design.T.dot(kernel.dot(weighted_design))
                score[i] -= np.trace(cho_solve(information, gram, check_finite=False))
        return float(nll), score * .5
