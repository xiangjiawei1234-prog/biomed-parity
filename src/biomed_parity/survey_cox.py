"""Survey-weighted Cox regression with multistage Taylor linearization."""

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ._cox import _RiskSets, _fit_likelihood
from ._survey_cox_path import SurveyCoxPathPrediction, _predict_survival_path
from ._survey_cox_predict import SurveyCoxPrediction, _SurveyCoxPredictionState, _predict_survival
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


@dataclass(frozen=True)
class SurveyCoxModel(SurveyCoxResult):
    """A survey Cox fit retaining the data needed for survival prediction."""

    _prediction_state: _SurveyCoxPredictionState = field(repr=False, compare=False)

    def predict_survival(
        self,
        covariates: ArrayLike,
        *,
        times: ArrayLike | None = None,
        model_strata: ArrayLike | None = None,
        se: bool = True,
        convention: str = "linearization",
    ) -> SurveyCoxPrediction:
        """Predict survival curves with optional Taylor standard errors.

        Return arrays with one row per covariate profile and one column per
        time. Default times are the fitted event times. Supply the expected
        baseline-hazard stratum of each profile for stratified fits.

        The `linearization` convention uses Breslow baseline increments and
        includes baseline and slope cross-covariance. The `survey_4.5`
        convention matches `predict.svycoxph` for unstratified models,
        including its separate tie handling for se=False.
        """
        return _predict_survival(
            self._prediction_state, self.coefficients, self.covariance, covariates, times, model_strata, se, convention,
        )

    def predict_survival_path(
        self, start: ArrayLike, stop: ArrayLike, covariates: ArrayLike, *,
        path_ids: ArrayLike | None = None, model_strata: ArrayLike | None = None,
        times: ArrayLike | None = None, se: bool = True,
    ) -> SurveyCoxPathPrediction:
        """Predict along nonoverlapping covariate intervals with joint Taylor standard errors."""
        return _predict_survival_path(
            self._prediction_state, self.coefficients, start, stop, covariates, path_ids, model_strata, times, se,
        )


@dataclass(frozen=True)
class _CoxRows:
    time: np.ndarray
    event: np.ndarray
    covariates: np.ndarray
    scaled: np.ndarray
    scales: np.ndarray
    entry: np.ndarray | None
    levels: tuple | None
    model_codes: np.ndarray

    def risk_sets(self, weights):
        active = weights > 0
        if not np.any(active & self.event):
            raise ValueError("a Cox fit needs an event with positive weight")
        return [
            _RiskSets.build(self.time, self.event, self.scaled, weights,
                            np.flatnonzero(active & (self.model_codes == group)), entry=self.entry)
            for group in np.unique(self.model_codes[active])
        ]

    def coefficient_influence(self, sets, beta, information_inverse, ties):
        scores = np.zeros_like(self.scaled)
        for risk_set in sets:
            scores[risk_set.order] = risk_set.evaluate(beta, ties, linearize=True)
        return (scores @ information_inverse) / self.scales


def _domain(subset, count):
    selected = np.ones(count, dtype=bool) if subset is None else np.asarray(subset)
    if selected.shape != (count,) or selected.dtype.kind != "b":
        raise ValueError("subset must be a Boolean mask with one row per design observation")
    if not selected.any():
        raise ValueError("subset must select at least one observation")
    return selected


def _check_cox_options(ties, confidence_level):
    if ties not in ("efron", "breslow"):
        raise ValueError("ties must be 'efron' or 'breslow'")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")


def _cox_rows(time, status, covariates, start, model_strata, selected):
    count = selected.size
    time, status = np.asarray(time), np.asarray(status)
    if time.shape != (count,) or status.shape != (count,):
        raise ValueError("time, status and weights must all have the same length")
    times = _numeric_vector(time[selected], "time")
    event = _event_vector(status[selected])
    if not event.any():
        raise ValueError("at least one event is required")
    entry = None
    if start is None:
        if np.any(times < 0):
            raise ValueError("right-censored follow-up must be nonnegative")
    else:
        start = np.asarray(start)
        if start.shape != (count,):
            raise ValueError("start must match time")
        entry = _numeric_vector(start[selected], "start")
        if np.any(entry >= times):
            raise ValueError("counting-process rows require start < time")
    x = np.asarray(covariates)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != count or x.shape[1] == 0:
        raise ValueError("covariates must contain finite numeric columns aligned with time")
    x = x[selected]
    x = _numeric_vector(x.ravel(), "covariates").reshape(x.shape)
    model_codes = np.zeros(len(times), dtype=int)
    levels = None
    if model_strata is not None:
        model_strata = np.asarray(model_strata, dtype=object)
        if model_strata.shape != (count,):
            raise ValueError("model_strata must be one-dimensional and match time")
        levels, model_codes = _encode_labels(model_strata[selected], None, len(times), "model_strata")

    # Center and scale columns to keep Newton steps comparable across units.
    scales = x.std(axis=0)
    if np.any(scales == 0):
        raise ValueError("the Cox model requires nonconstant covariates and no intercept column")
    scaled = (x - x.mean(axis=0)) / scales
    if np.linalg.matrix_rank(scaled) < scaled.shape[1]:
        raise ValueError("covariates must form a full-rank design")
    if entry is None:
        times = _fix_near_ties(times)
    else:
        entry, times = np.split(_fix_near_ties(np.r_[entry, times]), 2)
        if np.any(entry >= times):
            raise ValueError("near-tie correction collapses a counting-process risk interval")
    return _CoxRows(times, event, x, scaled, scales, entry, levels, model_codes)


def _cox_result(coefficients, covariance, naive_covariance, likelihood, null, design_df, confidence_level):
    standard_errors = np.sqrt(np.diag(covariance))
    critical = norm.isf((1 - confidence_level) / 2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pvalues = 2 * norm.sf(np.abs(coefficients / standard_errors))
        hazard_ratios = np.exp(coefficients)
        lower = np.exp(coefficients - critical * standard_errors)
        upper = np.exp(coefficients + critical * standard_errors)
    return SurveyCoxResult(
        coefficients, covariance, naive_covariance, standard_errors,
        hazard_ratios, lower, upper, pvalues, float(likelihood), float(null),
        design_df, design_df - coefficients.size + 1,
    )


def svycoxph(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    weights: ArrayLike,
    *,
    start: ArrayLike | None = None,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    ultimate_cluster: bool = False,
    lonely_psu: str = "fail",
    ties: str = "efron",
    confidence_level: float = 0.95,
    keep_model: bool = False,
) -> SurveyCoxResult:
    """Fit a weighted Cox model with recursive design covariance.

    Use one row per observation and strictly positive sampling weights. Supply
    `start` for counting-process records whose risk windows are (start, time].
    Use consistent sampling unit IDs across records from the same unit. Supply
    sampling unit IDs, stratum IDs and FPC fractions in vectors or matrices
    with successive stages in columns. Baseline-hazard model strata are
    specified separately. A Boolean domain mask selects the model rows while
    retaining the original unit counts in contributing sampling strata.

    By default the Taylor variance uses all supplied stages and rejects
    original noncertainty singleton strata. Set `ultimate_cluster=True`
    for first-stage variance, or select a different `lonely_psu` policy.
    Set `keep_model=True` to retain the data needed for survival prediction.
    """
    weight = _numeric_vector(weights, "weights")
    count = len(weight)
    if np.any(weight <= 0):
        raise ValueError("sampling weights must be strictly positive")
    if not isinstance(ultimate_cluster, (bool, np.bool_)):
        raise ValueError("ultimate_cluster must be Boolean")
    if not isinstance(keep_model, (bool, np.bool_)):
        raise ValueError("keep_model must be Boolean")
    if lonely_psu not in ("fail", "remove", "certainty", "adjust", "average"):
        raise ValueError("lonely_psu must be fail, remove, certainty, adjust, or average")
    _check_cox_options(ties, confidence_level)
    selected = _domain(subset, count)
    rows = _cox_rows(time, status, covariates, start, model_strata, selected)
    clusters, groups, fractions = _design_codes(psu, strata, fpc, count)
    weight = weight[selected]
    weight = weight / weight.mean()
    sets = rows.risk_sets(weight)
    dimension = rows.scales.size
    beta, likelihood, null, naive = _fit_likelihood(sets, dimension, ties)
    linearized = np.zeros((count, dimension))
    linearized[selected] = rows.coefficient_influence(sets, beta, naive, ties)
    covariance = _recursive_variance(linearized, selected, clusters, groups, fractions, ultimate_cluster, lonely_psu)
    design_df = _design_df(clusters, groups, selected)
    result = _cox_result(beta / rows.scales, covariance, naive / np.outer(rows.scales, rows.scales),
                         likelihood, null, design_df, confidence_level)
    if not keep_model:
        return result
    state = _SurveyCoxPredictionState(
        rows.time, rows.event, rows.covariates, weight, rows.levels, rows.model_codes, ties, rows.entry,
        linearized, selected, clusters, groups, fractions, ultimate_cluster, lonely_psu,
    )
    return SurveyCoxModel(**vars(result), _prediction_state=state)
