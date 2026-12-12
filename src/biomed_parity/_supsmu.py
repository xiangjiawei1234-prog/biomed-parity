"""Nonperiodic Friedman's super smoother on ordered, equally weighted points."""

import numpy as np


def _supsmu(x, y, bass=8):
    n = len(x)
    if n < 5:
        raise ValueError("super smoother requires at least five windows")
    spans = np.array([.05, .2, .5])
    q = n // 4
    scale = x[3*q - 1] - x[q - 1]
    while scale == 0 and q > 1:
        q -= 1
        scale = x[min(n - 1, 4 * (n // 4) - q - 1)] - x[q - 1]
    # Each row is a local linear prediction. Reuse the same weights for
    # the absolute leave-one-out errors and the smoothed span estimates.
    index = np.arange(n)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)

    def operator(span):
        radius = max(2, int(.5 * n * span + .5))
        width = min(n, 2 * radius + 1)
        start = np.clip(index - radius, 0, n - width)
        columns = start[:, None] + np.arange(width)
        centered = x[columns]
        centered -= centered.mean(axis=1, keepdims=True)
        ss = np.einsum("ij,ij->i", centered, centered)
        distance = centered[index, index - start]
        slope = np.divide(distance, ss, out=np.zeros(n), where=ss > (1e-3 * scale)**2)
        weights = 1 / width + slope[:, None] * centered
        leverage = weights[index, index - start]

        def predict(values, *, cross_validate=False):
            fitted = np.einsum("ij,ij->i", weights, values[columns])
            if cross_validate:
                denom = 1 - leverage
                errors = np.divide(abs(values - fitted), denom, out=np.zeros(n), where=denom > 0)
                last = np.maximum.accumulate(np.where(denom > 0, index, 0))
                errors = errors[last]
            if len(counts) < n:
                fitted = (np.bincount(inverse, weights=fitted) / counts)[inverse]
            return (fitted, errors) if cross_validate else fitted

        return predict

    narrow, medium, wide = map(operator, spans)
    fits, errors = zip(*(smooth(y, cross_validate=True) for smooth in (narrow, medium, wide)))
    loss = np.array([medium(error) for error in errors])
    best = loss.argmin(axis=0)
    chosen = spans[best]
    minimum = loss[best, index]
    if bass > 0:
        active = (minimum > 0) & (minimum < loss[2])
        ratio = np.maximum(1e-7, minimum[active] / loss[2, active])
        chosen[active] += (.5 - chosen[active]) * ratio ** (10 - bass)
    span = np.clip(medium(chosen), .05, .5)
    combined = (fits[1] + np.maximum(0, .2 - span) / .15 * (fits[0] - fits[1])
                + np.maximum(0, span - .2) / .3 * (fits[2] - fits[1]))
    return narrow(combined)
