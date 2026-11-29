"""Survey-weighted Cox regression with multistage Taylor linearization."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ._cox import _RiskSets, _fit_likelihood
from ._survey_taylor import _design_codes, _design_df, _recursive_variance
from ._survival_inputs import _encode_labels, _event_vector, _fix_near_ties, _numeric_vector


@dataclass(frozen=True)
class SurveyCoxResult:
    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    naive_covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    hazard_ratios: NDArray[np.float64]
    lower_hazard_ratios: NDArray[np.float64]
    upper_hazard_ratios: NDArray[np.float64]
    pvalues: NDArray[np.float64]
    log_likelihood: float
    null_log_likelihood: float
    design_df: int
    residual_df: int

def svycoxph(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    weights: ArrayLike,
    *,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    ultimate_cluster: bool = False,
    lonely_psu: str = "fail",
    ties: str = "efron",
    confidence_level: float = 0.95,
) -> SurveyCoxResult:
    """Fit a right-censored weighted Cox model with recursive design covariance.

    Use one row per observation and strictly positive sampling weights. Supply
    sampling unit IDs, stratum IDs and FPC fractions in vectors or matrices
    with successive stages in columns. Baseline-hazard model strata are
    specified separately. A Boolean domain mask selects the model rows while
    retaining the original unit counts in contributing sampling strata.

    By default the Taylor variance uses all supplied stages and rejects
    original noncertainty singleton strata. Set `ultimate_cluster=True`
    for first-stage variance, or select a different `lonely_psu` policy.
    """
    weight = _numeric_vector(weights, "weights")
    count = len(weight)
    if np.any(weight <= 0):
        raise ValueError("sampling weights must be strictly positive")
    if not isinstance(ultimate_cluster, (bool, np.bool_)):
        raise ValueError("ultimate_cluster must be Boolean")
    if lonely_psu not in ("fail", "remove", "certainty", "adjust", "average"):
        raise ValueError("lonely_psu must be fail, remove, certainty, adjust, or average")
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    selected = np.ones(count, dtype=bool) if subset is None else np.asarray(subset)
    if selected.shape != (count,) or selected.dtype.kind != "b":
        raise ValueError("subset must be a Boolean mask with one row per design observation")
    if not selected.any():
        raise ValueError("subset must select at least one observation")
    time, status = np.asarray(time), np.asarray(status)
    if time.shape != (count,) or status.shape != (count,):
        raise ValueError("time, status and weights must all have the same length")
    times = _numeric_vector(time[selected], "time")
    event = _event_vector(status[selected])
    if np.any(times < 0) or not event.any():
        raise ValueError("nonnegative follow-up and at least one event are required")
    weight = weight[selected]
    x = np.asarray(covariates)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != count or x.shape[1] == 0:
        raise ValueError("covariates must contain finite numeric columns aligned with time")
    x = x[selected]
    x = _numeric_vector(x.ravel(), "covariates").reshape(x.shape)
    model_codes = np.zeros(len(times), dtype=int)
    if model_strata is not None:
        model_strata = np.asarray(model_strata, dtype=object)
        if model_strata.shape != (count,):
            raise ValueError("model_strata must be one-dimensional and match time")
        model_codes = _encode_labels(model_strata[selected], None, len(times), "model_strata")[1]
    clusters, groups, fractions = _design_codes(psu, strata, fpc, count)

    # Center and scale columns to keep Newton steps comparable across units.
    scales = x.std(axis=0)
    if np.any(scales == 0):
        raise ValueError("the Cox model requires nonconstant covariates and no intercept column")
    scaled = (x - x.mean(axis=0)) / scales
    if np.linalg.matrix_rank(scaled) < scaled.shape[1]:
        raise ValueError("covariates must form a full-rank design")
    weight = weight / weight.mean()
    times = _fix_near_ties(times)
    sets = [
        _RiskSets.build(times, event, scaled, weight, np.flatnonzero(model_codes == group))
        for group in np.unique(model_codes)
    ]
    dimension = x.shape[1]
    beta, likelihood, null, naive = _fit_likelihood(sets, dimension, ties)
    scores = np.zeros_like(scaled)
    for subset in sets:
        scores[subset.order] = subset.evaluate(beta, ties, linearize=True)
    coefficients = beta / scales
    linearized = np.zeros((count, dimension))
    linearized[selected] = (scores @ naive) / scales
    covariance = _recursive_variance(linearized, selected, clusters, groups, fractions, ultimate_cluster, lonely_psu)
    design_df = _design_df(clusters, groups, selected)
    standard_errors = np.sqrt(np.diag(covariance))
    critical = norm.isf((1 - confidence_level) / 2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pvalues = 2 * norm.sf(np.abs(coefficients / standard_errors))
        hazard_ratios = np.exp(coefficients)
        lower = np.exp(coefficients - critical * standard_errors)
        upper = np.exp(coefficients + critical * standard_errors)
    return SurveyCoxResult(
        coefficients, covariance, naive / np.outer(scales, scales), standard_errors,
        hazard_ratios, lower, upper, pvalues, float(likelihood), float(null),
        design_df, design_df - dimension + 1,
    )
