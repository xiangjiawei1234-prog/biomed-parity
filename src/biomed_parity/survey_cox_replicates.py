"""Survey-weighted Cox regression with prespecified replicate weights."""

from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._cox import _fit_likelihood
from .survey_cox import SurveyCoxResult, _check_cox_options, _cox_result, _cox_rows, _domain
from .survey_replicates import SurveyReplicateDesign, _replicate_covariance


@dataclass(frozen=True)
class SurveyReplicateCoxResult(SurveyCoxResult):
    """Full-sample Cox estimates and the individual replicate refits."""

    design_df: float
    residual_df: float
    replicate_estimates: NDArray[np.float64]
    variance_center: NDArray[np.float64]
    included: NDArray[np.bool_]


def svycoxph_replicates(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    design: SurveyReplicateDesign,
    *,
    start: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    ties: str = "efron",
    confidence_level: float = 0.95,
    convention: str = "positive_weights",
) -> SurveyReplicateCoxResult:
    """Refit a Cox model for each column of a replicate-weight survey design.

    Full-sample weights must be positive. Each Efron or Breslow refit uses
    the same model terms and near-tie correction as the full sample. The
    default risk set omits records with zero replicate analysis weight.
    The ``survey_4.5`` convention instead uses the package's weight scaling
    and adds 1e-10, retaining those records in the risk sets and tie counts.
    Invalid fits have NaN estimates and are excluded from variance estimation.
    """
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    if convention not in ("positive_weights", "survey_4.5"):
        raise ValueError("convention must be 'positive_weights' or 'survey_4.5'")
    _check_cox_options(ties, confidence_level)
    selected = _domain(subset, design.sampling_weights.size)
    rows = _cox_rows(time, status, covariates, start, model_strata, selected)
    if subset is not None:
        design = design.subset(selected)
    sampling = design.sampling_weights
    if np.any(sampling <= 0):
        raise ValueError("sampling weights must be strictly positive in the model domain")
    with np.errstate(over="ignore"):
        replicate_weights = design.analysis_weights
    if not np.isfinite(replicate_weights).all() or np.any(replicate_weights < 0):
        raise ValueError("replicate analysis weights must be finite and nonnegative in the model domain")

    if convention == "survey_4.5":
        divisor = replicate_weights[:, 0].mean() if design.combined_weights else sampling.mean()
        if divisor <= 0 or not np.isfinite(divisor):
            raise ValueError("survey_4.5 requires a positive finite replicate weight normalization")
        with np.errstate(over="ignore"):
            replicate_weights = replicate_weights / divisor + 1e-10
        if not np.isfinite(replicate_weights).all():
            raise ValueError("survey_4.5 replicate weights overflow its normalization")
    weight = sampling / sampling.mean()
    dimension = rows.scales.size
    beta, likelihood, null, naive = _fit_likelihood(rows.risk_sets(weight), dimension, ties)
    coefficients = beta / rows.scales
    replicates = np.full((replicate_weights.shape[1], dimension), np.nan)
    for index, weights in enumerate(replicate_weights.T):
        maximum = weights.max()
        if maximum <= 0:
            continue
        if convention == "positive_weights":
            weights = weights / maximum
        try:
            beta, _, _, _ = _fit_likelihood(rows.risk_sets(weights), dimension, ties)
        except ValueError:
            continue
        replicates[index] = beta / rows.scales
    valid = np.isfinite(replicates).all(axis=1)
    if not valid.any():
        raise ValueError("no replicate produced a finite full-rank Cox fit")
    if not valid.all():
        warnings.warn(f"{np.count_nonzero(~valid)} invalid Cox replicate fits were discarded",
                      RuntimeWarning, stacklevel=2)
    covariance, center = _replicate_covariance(
        replicates[valid], coefficients, design.scale, design.rscales[valid], design.mse,
    )
    summary = _cox_result(coefficients, covariance, naive / np.outer(rows.scales, rows.scales),
                          likelihood, null, design.design_df, confidence_level)
    return SurveyReplicateCoxResult(**vars(summary), replicate_estimates=replicates,
                                    variance_center=center, included=selected)
