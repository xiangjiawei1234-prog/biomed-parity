"""Validation for additive random-effect covariance kernels."""

from numbers import Real

import numpy as np


def _kernel_components(covariance_kernels, random_count, scales, *, scale_name="kernel_scales"):
    kernels = np.asarray(covariance_kernels)
    if kernels.ndim == 2:
        kernels = kernels[None, :, :]
    if (kernels.ndim != 3 or not len(kernels) or kernels.shape[1:] != (random_count, random_count)
            or kernels.dtype.kind not in "buif" or not np.isfinite(kernels).all()):
        raise ValueError("covariance_kernels must contain finite square matrices in random-effect order")
    if not np.allclose(kernels, kernels.swapaxes(1, 2), atol=1e-12, rtol=1e-12):
        raise ValueError("each covariance kernel must be symmetric")
    kernels = (kernels.astype(float) + kernels.swapaxes(1, 2)) / 2
    norms = np.linalg.norm(kernels.reshape(len(kernels), -1), axis=1)
    if np.any(norms == 0.) or np.any(np.linalg.eigvalsh(kernels)[:, 0] < -1e-11 * norms):
        raise ValueError("each covariance kernel must be nonzero and positive semidefinite")
    values, estimate = _kernel_scales(len(kernels), scales, scale_name)
    if estimate.any():
        normalized = kernels[estimate] / norms[estimate, None, None]
        if np.linalg.matrix_rank(normalized.reshape(estimate.sum(), -1)) != estimate.sum():
            raise ValueError("the estimated covariance kernels must be linearly independent")
    return kernels, values, estimate


def _kernel_scales(count, scales, scale_name):
    scales = [None] * count if scales is None else list(scales)
    if len(scales) != count:
        raise ValueError(f"{scale_name} must give one value or None per kernel")
    if any(value is not None and (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                                  or not np.isfinite(value) or value < 0) for value in scales):
        raise ValueError("fixed kernel scales must be finite nonnegative numbers")
    estimate = np.array([value is None for value in scales])
    values = np.asarray([1. if value is None else value for value in scales], dtype=float)
    return values, estimate
