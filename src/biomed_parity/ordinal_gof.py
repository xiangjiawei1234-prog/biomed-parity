"""Threshold-specific squared-error diagnostics for exact ordinal outcomes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import lstsq
from scipy.special import ndtr

from .rms_ordinal import OrdinalRegressionFit, _finite_array, _link
from .rms_ordinal_mixed import ClusteredOrdinalFit


@dataclass(frozen=True)
class OrdinalGoodnessOfFit:
    thresholds: tuple
    squared_error: NDArray[np.float64]
    expected: NDArray[np.float64]
    standard_deviation: NDArray[np.float64]
    z: NDArray[np.float64]
    pvalue: NDArray[np.float64]


def ordinal_gof(fit: OrdinalRegressionFit | ClusteredOrdinalFit, x: ArrayLike, y: ArrayLike) -> OrdinalGoodnessOfFit:
    """Reproduce rms residuals(type="gof") on the original exact-outcome design.

    The rms diagnostic uses the fixed slopes and threshold intercepts.
    It omits offsets and does not adjust for within-cluster correlation.
    """
    design = _finite_array(x, "x")
    outcome = np.asarray(y)
    if design.ndim != 2 or design.shape[1] != len(fit.coefficients) or not design.shape[1]:
        raise ValueError("x must have one column per fitted slope and at least one predictor")
    if outcome.shape != (len(design),) or not len(outcome):
        raise ValueError("provide one exact ordinal outcome per design row")
    codes = {label: i for i, label in enumerate(fit.levels)}
    try:
        ranks = np.array([codes[label] for label in outcome])
    except KeyError as error:
        raise ValueError("outcome contains a level absent from the fit") from error
    linear = np.einsum("ni,i->n", design, fit.coefficients)
    augmented = np.column_stack((np.ones(len(outcome)), design))
    result = np.empty((3, len(fit.intercepts)))
    for column, cut in enumerate(fit.intercepts):
        probability = np.exp(_link(linear + cut, fit.family)[0])
        residual = (ranks > column) - probability
        weight = probability * (1 - probability)
        # Project the derivative of p(1-p) with respect to p onto the
        # intercept and slopes in the Bernoulli variance metric.
        root = np.sqrt(weight)
        matrix = augmented * root[:, None]
        target = (1 - 2 * probability) * root
        coefficient = lstsq(matrix, target, cond=1e-7, lapack_driver="gelsy")[0]
        remainder = target - np.einsum("ni,i->n", matrix, coefficient)
        result[:, column] = np.dot(residual, residual), weight.sum(), np.linalg.norm(remainder)
    error, expected, deviation = result
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (error - expected) / deviation
    return OrdinalGoodnessOfFit(tuple(fit.levels[1:]), error, expected, deviation, z, 2 * ndtr(-np.abs(z)))
