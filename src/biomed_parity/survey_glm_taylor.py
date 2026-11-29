"""Survey-weighted generalized linear models with Taylor variance."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from scipy.stats import t as student_t

from .survey_calibration_stages import _stage_groups, _variance_codes
from .survey_cox import _survey_covariance
from .survey_glm import (
    _gamma_nonlog_mean,
    _linear_predictor,
    _log_mean,
    _model_inputs,
    _model_link,
    _model_start,
    _numeric,
    _weighted_fit,
)


@dataclass(frozen=True)
class SurveyTaylorGLMPrediction:
    """Design-based uncertainty for estimated means at new covariate rows."""

    estimate: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    covariance: NDArray[np.float64] | None


@dataclass(frozen=True)
class SurveyTaylorGLMResult:
    """Coefficient inference, fitted means, and sampled-row influences."""

    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    naive_covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    t_statistics: NDArray[np.float64]
    pvalues: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    design_df: int
    residual_df: int
    inference_df: float
    deviance: float
    dispersion: float
    fitted_values: NDArray[np.float64]
    influence: NDArray[np.float64]
    included: NDArray[np.bool_]
    family: str
    intercept: bool
    link: str | None = None

    def predict(
        self,
        covariates: ArrayLike | None = None,
        *,
        offset: ArrayLike | None = None,
        total: float | None = None,
        type: str = "link",
        vcov: bool = False,
        confidence_level: float = 0.95,
    ) -> SurveyTaylorGLMPrediction:
        """Predict fitted means on the link or response scale.

        For population-total predictions, supply covariate totals and
        the population size. Offset values are added on the link scale.
        """
        if type not in ("link", "response"):
            raise ValueError("type must be 'link' or 'response'")
        if not isinstance(vcov, (bool, np.bool_)):
            raise ValueError("vcov must be Boolean")
        if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if total is not None and (not isinstance(total, Real) or not np.isfinite(total) or total < 0):
            raise ValueError("total must be a finite nonnegative population size")
        slopes = len(self.coefficients) - self.intercept
        shifts = np.asarray(0.) if offset is None else _numeric(offset, "offset")
        if covariates is None:
            matrix = np.empty((max(1, shifts.size), 0))
        else:
            matrix = _numeric(covariates, "covariates")
            if matrix.ndim == 1:
                matrix = matrix[:, None] if slopes == 1 else matrix[None, :]
        if matrix.ndim != 2 or matrix.shape[1] != slopes or not np.isfinite(matrix).all():
            raise ValueError("covariates must have one finite column per fitted slope")
        count = len(matrix)
        if shifts.shape not in ((), (count,)) or not np.isfinite(shifts).all():
            raise ValueError("offset must be finite and scalar or have one value per row")
        if self.intercept:
            first = 1. if total is None else float(total)
            matrix = np.column_stack((np.full(count, first), matrix))

        prediction = _linear_predictor(matrix, self.coefficients, shifts)
        inverse_derivative = None
        if type == "response" and self.family == "quasibinomial":
            derivative = expit(prediction) * expit(-prediction)
            matrix = matrix * derivative[:, None]
            prediction = expit(prediction)
        elif type == "response" and self.link == "inverse":
            prediction = _gamma_nonlog_mean(prediction, self.link)
            with np.errstate(over="ignore"):
                inverse_derivative = -prediction**2
        elif type == "response" and self.family != "gaussian" and self.link != "identity":
            prediction = _log_mean(prediction)
            matrix = matrix * prediction[:, None]
        covariance = None
        if vcov:
            covariance = np.einsum("ij,jk,lk->il", matrix, self.covariance, matrix)
            if inverse_derivative is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    covariance *= inverse_derivative[:, None] * inverse_derivative
            variance = np.diag(covariance)
        else:
            variance = np.einsum("ij,jk,ik->i", matrix, self.covariance, matrix)
            if inverse_derivative is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    variance *= inverse_derivative**2
        errors = np.sqrt(np.maximum(0, variance))
        with np.errstate(invalid="ignore"):
            margin = student_t.isf((1 - confidence_level) / 2, self.inference_df) * errors
            return SurveyTaylorGLMPrediction(prediction, errors, prediction - margin, prediction + margin, covariance)


def _design_codes(psu, strata, fpc, n):
    labels = np.arange(n)[:, None] if psu is None else _stage_groups(psu, n)
    clusters = _variance_codes(labels, n)
    groups = np.zeros_like(clusters)
    fractions = np.zeros(clusters.shape)
    if strata is not None:
        stage_labels = _stage_groups(strata, n)
        if stage_labels.shape[1] > clusters.shape[1]:
            raise ValueError("strata cannot specify more stages than psu")
        groups[:, :stage_labels.shape[1]] = _variance_codes(stage_labels, n)
    if fpc is not None:
        supplied = _numeric(fpc, "fpc")
        if supplied.ndim == 1:
            supplied = supplied[:, None]
        if (supplied.ndim != 2 or len(supplied) != n or not 1 <= supplied.shape[1] <= clusters.shape[1]
                or not np.isfinite(supplied).all() or np.any((supplied < 0) | (supplied > 1))):
            raise ValueError("fpc must contain row-by-stage sampling fractions in [0, 1]")
        fractions[:, :supplied.shape[1]] = supplied
    return clusters, groups, fractions


def _group_rows(rows, labels):
    ordered = rows[np.argsort(labels[rows], kind="stable")]
    edges = np.flatnonzero(np.diff(labels[ordered])) + 1
    return np.split(ordered, edges)


def _recursive_variance(influence, included, clusters, strata, fractions, ultimate_cluster, lonely_psu):
    dimension = influence.shape[1]

    def stage_variance(rows, stage):
        covariance = np.zeros((dimension, dimension))
        cells = [group for group in _group_rows(rows, strata[:, stage]) if included[group].any()]
        sampled = [_group_rows(group, clusters[:, stage]) for group in cells]
        n_strata = len(cells)
        counted = n_strata
        if lonely_psu == "adjust" and n_strata:
            center = influence[rows].sum(axis=0) / sum(map(len, sampled))
        for group, units in zip(cells, sampled, strict=True):
            fraction = fractions[group[0], stage]
            if np.any(fractions[group, stage] != fraction):
                raise ValueError("fpc must be constant within each stratum and parent sampling unit")
            if 1 - fraction >= 1e-7:
                if len(units) > 1 or lonely_psu == "fail":
                    component, _ = _survey_covariance(
                        influence[group], strata[group, stage], clusters[group, stage], fractions[group, stage],
                    )
                    covariance += component
                elif lonely_psu == "adjust":
                    residual = influence[group].sum(axis=0) - center
                    covariance += (1 - fraction) * np.outer(residual, residual)
                elif lonely_psu == "average":
                    counted -= 1
        if counted < n_strata:
            covariance = covariance * (n_strata / counted) if counted else np.full_like(covariance, np.nan)

        if not ultimate_cluster and stage + 1 < clusters.shape[1]:
            for group, units in zip(cells, sampled, strict=True):
                fraction = fractions[group[0], stage]
                if fraction > 0:
                    for unit in units:
                        if included[unit].any():
                            covariance += fraction * stage_variance(unit, stage + 1)
        return covariance

    return stage_variance(np.arange(len(included)), 0)


def _response_and_trials(y, family):
    if y.ndim == 2:
        with np.errstate(over="ignore"):
            trials = y.sum(axis=1)
        if np.any(y < 0) or not np.isfinite(trials).all():
            raise ValueError("grouped quasibinomial counts must be nonnegative with finite trial totals")
        proportions = np.divide(y[:, 0], trials, out=np.zeros_like(trials), where=trials > 0)
        return proportions, trials
    if family == "quasibinomial" and not np.isin(y, (0, 1)).all():
        raise ValueError("quasibinomial values must be binary (0 or 1)")
    if family in ("poisson", "quasipoisson") and np.any(y < 0):
        raise ValueError("Poisson responses must be nonnegative")
    if family == "gamma" and np.any(y <= 0):
        raise ValueError("Gamma responses must be strictly positive")
    return y, None


def _score_and_pearson(y, fitted, weights, family, working_score):
    residual = y - fitted
    if family == "gamma":
        pearson = residual / fitted
        score = weights * pearson if working_score is None else working_score
    elif family == "gaussian":
        score = weights * residual
        pearson = residual
    else:
        score = weights * residual
        variance = fitted * (1 - fitted) if family == "quasibinomial" else fitted
        pearson = np.divide(residual, np.sqrt(variance), where=variance > 0, out=np.zeros_like(residual))
    return score, pearson


def _pearson_dispersion(pearson, prior, sampling):
    positive = sampling > 0
    count = np.count_nonzero(positive)
    if count < 2:
        return np.nan
    weights = sampling[positive]
    scaled = weights / weights.max()
    probabilities = scaled / scaled.sum()
    factor = prior[positive] / weights * (weights.max() * np.mean(sampling / weights.max()))
    residuals = pearson[positive] * np.sqrt(factor)
    mean = np.dot(probabilities, residuals)
    return float(np.dot(probabilities, (residuals - mean) ** 2) * (count / (count - 1)))


def svyglm_taylor(
    values: ArrayLike,
    covariates: ArrayLike | None,
    weights: ArrayLike,
    *,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    case_weights: ArrayLike | None = None,
    family: str = "gaussian",
    intercept: bool = True,
    offset: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    na_rm: bool = True,
    rescale: bool = True,
    ultimate_cluster: bool = False,
    lonely_psu: str = "fail",
    df_resid: float | None = None,
    confidence_level: float = 0.95,
    epsilon: float = 1e-8,
    maxit: int = 25,
    link: str | None = None,
    start: ArrayLike | None = None,
) -> SurveyTaylorGLMResult:
    """Fit a weighted GLM with stratified, possibly multistage Taylor inference.

    Sampling weights, model variables, and the optional extra case weights
    use the original row order. Matrices of PSU and stratum labels have one
    column per successive stage. Labels can repeat within distinct parent
    units or strata. FPC entries are sampling fractions by row and stage.
    Columns omitted from strata or fpc default to unstratified or
    with-replacement sampling, respectively. A domain or a missing outcome
    gives zero influence for excluded rows while retaining the original
    sampled PSU counts in contributing strata.
    Gamma models default to the log link. Use ``link="identity"`` or
    ``link="inverse"`` for alternative links. ``start`` may provide an
    initial coefficient vector for the iterative fit.
    """
    link = _model_link(family, link)
    if lonely_psu not in ("fail", "remove", "certainty", "adjust", "average"):
        raise ValueError("lonely_psu must be fail, remove, certainty, adjust, or average")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (intercept, na_rm, rescale, ultimate_cluster)):
        raise ValueError("intercept, na_rm, rescale and ultimate_cluster must be Boolean")
    if not isinstance(maxit, Integral) or isinstance(maxit, (bool, np.bool_)) or maxit < 1:
        raise ValueError("maxit must be a positive integer")
    if not isinstance(epsilon, Real) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and strictly positive")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if df_resid is not None and (not isinstance(df_resid, Real) or np.isnan(df_resid) or df_resid <= 0):
        raise ValueError("df_resid must be positive or infinity")

    weights = _numeric(weights, "weights")
    if (weights.ndim != 1 or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights > 0)):
        raise ValueError("weights must be finite nonnegative sampling weights with a positive entry")
    n = len(weights)
    case = np.ones(n) if case_weights is None else _numeric(case_weights, "case_weights")
    if case.shape != (n,):
        raise ValueError("case_weights must have one row per design observation")
    if offset is not None and np.ndim(offset) == 0:
        offset = np.broadcast_to(offset, (n,))
    y, x, off = _model_inputs(values, covariates, offset, n, intercept, family)
    start = _model_start(start, x.shape[1])
    clusters, groups, fractions = _design_codes(psu, strata, fpc, n)
    selected = np.ones(n, dtype=bool) if subset is None else np.asarray(subset)
    if selected.shape != (n,) or selected.dtype.kind != "b":
        raise ValueError("subset must be a Boolean mask with one row per design observation")
    if any(np.isinf(array[selected]).any() for array in (y, x, off, case)):
        raise ValueError("model inputs must not contain infinities")
    missing_y = np.isnan(y) if y.ndim == 1 else np.isnan(y).any(axis=1)
    complete = ~(missing_y | np.isnan(x).any(axis=1) | np.isnan(off) | np.isnan(case))
    if np.any(selected & ~complete) and not na_rm:
        raise ValueError("model inputs contain missing values; use na_rm=True to remove incomplete rows")
    included = selected & complete
    if not included.any():
        raise ValueError("no complete rows remain for the model")
    y, trials = _response_and_trials(y[included], family)
    matrix, offsets, case = x[included], off[included], case[included]
    if np.any(case < 0):
        raise ValueError("case_weights must be nonnegative")
    sampling = weights[included]
    if not np.any(sampling > 0):
        raise ValueError("the model requires positive sampling weight on complete rows")
    if rescale:
        selected_weights = weights[selected] / weights[selected].max()
        prior = selected_weights[complete[selected]] / selected_weights.mean()
    else:
        prior = sampling
    with np.errstate(over="ignore"):
        prior = prior * case
        if trials is not None:
            prior *= trials
    estimate, naive, fitted, deviance, _, working_score = _weighted_fit(
        matrix, y, prior, offsets, family, epsilon, maxit, start=start, initial_trials=trials, link=link,
    )

    scores, pearson = _score_and_pearson(y, fitted, prior, family, working_score)
    influence = np.zeros((n, matrix.shape[1]))
    influence[included] = np.einsum("ij,jk,i->ik", matrix, naive, scores)
    covariance = _recursive_variance(
        influence, included, clusters, groups, fractions, ultimate_cluster, lonely_psu,
    )
    positive = included & (weights > 0)
    first_stage = np.column_stack((groups[positive, 0], clusters[positive, 0]))
    design_df = len(np.unique(first_stage, axis=0)) - len(np.unique(first_stage[:, 0]))
    residual_df = design_df + 1 - len(estimate)
    inference_df = float(residual_df if df_resid is None else df_resid)
    errors = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        statistics = estimate / errors
    pvalues = 2 * student_t.sf(np.abs(statistics), inference_df)
    margin = student_t.isf((1 - confidence_level) / 2, inference_df) * errors
    return SurveyTaylorGLMResult(
        estimate, covariance, naive, errors, statistics, pvalues, estimate - margin, estimate + margin,
        design_df, residual_df, inference_df, float(deviance), _pearson_dispersion(pearson, prior, sampling),
        fitted, influence, included, family, intercept, link,
    )
