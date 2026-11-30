"""Survey-weighted Cox regression with prespecified replicate weights."""

from dataclasses import dataclass, field
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._cox import _fit_likelihood
from ._survey_cox_path import _path_grid, _predict_paths
from ._survey_cox_predict import SurveyCoxPrediction, _CoxPredictionData, _predict_survival, _profile_codes
from .survey_cox import SurveyCoxResult, _check_cox_options, _cox_result, _cox_rows, _domain
from .survey_replicates import SurveyReplicateDesign, _replicate_covariance, _replicate_deviations


@dataclass(frozen=True)
class SurveyReplicateCoxResult(SurveyCoxResult):
    """Full-sample Cox estimates and the individual replicate refits."""

    design_df: float
    residual_df: float
    replicate_estimates: NDArray[np.float64]
    variance_center: NDArray[np.float64]
    included: NDArray[np.bool_]


@dataclass(frozen=True)
class SurveyReplicateCoxPrediction(SurveyCoxPrediction):
    """Replicate-based uncertainty for fixed-profile survival curves."""

    covariance_log_survival: NDArray[np.float64] | None
    replicate_cumulative_hazard: NDArray[np.float64] | None
    variance_center: NDArray[np.float64] | None
    valid_replicates: NDArray[np.bool_] | None


@dataclass(frozen=True)
class SurveyReplicateCoxPathPrediction(SurveyReplicateCoxPrediction):
    """Survival histories and their design covariance over Cox replicate fits."""

    path_ids: tuple


@dataclass(frozen=True)
class _ReplicatePredictionState:
    full: _CoxPredictionData
    weights: np.ndarray
    scale: float
    rscales: np.ndarray
    mse: bool


@dataclass(frozen=True)
class SurveyReplicateCoxModel(SurveyReplicateCoxResult):
    """Replicate Cox fit retaining the training records for curve prediction."""

    _prediction_state: _ReplicatePredictionState = field(repr=False, compare=False)

    def predict_survival(
        self,
        covariates: ArrayLike,
        *,
        times: ArrayLike | None = None,
        model_strata: ArrayLike | None = None,
        se: bool = True,
        full_covariance: bool = False,
        return_replicates: bool = False,
    ) -> SurveyReplicateCoxPrediction:
        """Predict using Breslow baseline hazards and replicate uncertainty.

        Variance is on the log-survival scale. Standard errors on the survival
        scale use the delta method. A full covariance matrix orders all times
        for the first profile before those for the second, and so on.
        """
        self._check_prediction_options(se, full_covariance, return_replicates)
        state = self._prediction_state

        def point_curve(data, coefficients, grid):
            return _predict_survival(data, coefficients, None, covariates, grid, model_strata, False, "linearization")

        point = point_curve(state.full, self.coefficients, times)
        requested = _profile_codes(state.full.model_levels, model_strata, point.survival.shape[0], False)
        return self._replicate_curves(point, point_curve, requested, se, full_covariance, return_replicates)

    def predict_survival_path(
        self, start: ArrayLike, stop: ArrayLike, covariates: ArrayLike, *,
        path_ids: ArrayLike | None = None, model_strata: ArrayLike | None = None,
        times: ArrayLike | None = None, se: bool = True, full_covariance: bool = False,
        return_replicates: bool = False,
    ) -> SurveyReplicateCoxPathPrediction:
        """Predict along nonoverlapping covariate intervals on each replicate."""
        self._check_prediction_options(se, full_covariance, return_replicates)
        state = self._prediction_state
        plan = _path_grid(state.full, self.coefficients.size, start, stop, covariates, path_ids, model_strata, times)

        def path_curve(data, coefficients, _):
            return _predict_paths(data, coefficients, plan, False)

        point = _predict_paths(state.full, self.coefficients, plan, False)
        estimate = self._replicate_curves(point, path_curve, np.unique(plan.model_codes),
                                          se, full_covariance, return_replicates)
        return SurveyReplicateCoxPathPrediction(**vars(estimate), path_ids=plan.ids)

    @staticmethod
    def _check_prediction_options(se, full_covariance, return_replicates):
        if not all(isinstance(value, (bool, np.bool_)) for value in (se, full_covariance, return_replicates)):
            raise ValueError("se, full_covariance and return_replicates must be Boolean")
        if full_covariance and not se:
            raise ValueError("full_covariance requires se=True")

    def _replicate_curves(self, point, evaluate, requested, se, full_covariance, return_replicates):
        state = self._prediction_state
        covariance = error = variance = center = replicates = valid = None
        if se or return_replicates:
            replicates = np.full((len(self.replicate_estimates), *point.survival.shape), np.nan)
            for index, beta in enumerate(self.replicate_estimates):
                if np.isfinite(beta).all():
                    replicate = _replicate_prediction(state, index, requested)
                    if replicate is not None:
                        curve = evaluate(replicate, beta, point.time)
                        replicates[index] = curve.cumulative_hazard
            valid = np.isfinite(replicates).all(axis=(1, 2))
        if se:
            if not np.isfinite(point.cumulative_hazard).all() or not valid.any():
                raise ValueError("curve variance requires finite full-sample and replicate hazards")
            differences, center = _replicate_deviations(
                replicates[valid].reshape(np.count_nonzero(valid), -1), point.cumulative_hazard.ravel(),
                state.rscales[valid], state.mse,
            )
            variance = (state.scale * np.einsum("ij,ij->j", differences, differences)).reshape(point.survival.shape)
            center = center.reshape(point.survival.shape)
            error = point.survival * np.sqrt(variance)
            if full_covariance:
                covariance = state.scale * (differences.T @ differences)
        return SurveyReplicateCoxPrediction(
            point.time, point.survival, point.cumulative_hazard, variance, error, covariance,
            replicates if return_replicates else None, center, valid,
        )


def _replicate_prediction(state, index, requested):
    full = state.full
    weights = state.weights[:, index]
    active = weights > 0
    groups = full.model_codes[active]
    if not np.isin(requested, groups).all():
        return None
    active_weights = weights[active]
    return _CoxPredictionData(
        full.time[active], full.event[active], full.covariates[active], active_weights / active_weights.max(),
        full.model_levels, groups, full.ties, None if full.entry is None else full.entry[active],
    )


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
    keep_model: bool = False,
) -> SurveyReplicateCoxResult:
    """Refit a Cox model for each column of a replicate-weight survey design.

    Full-sample weights must be positive. Each Efron or Breslow refit uses
    the same model terms and near-tie correction as the full sample. The
    default risk set omits records with zero replicate analysis weight.
    The ``survey_4.5`` convention instead uses the package's weight scaling
    and adds 1e-10, retaining those records in the risk sets and tie counts.
    Invalid fits have NaN estimates and are excluded from variance estimation.
    Set keep_model=True to predict with full-sample and replicate hazards.
    """
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    if convention not in ("positive_weights", "survey_4.5"):
        raise ValueError("convention must be 'positive_weights' or 'survey_4.5'")
    if not isinstance(keep_model, (bool, np.bool_)):
        raise ValueError("keep_model must be Boolean")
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
    result = SurveyReplicateCoxResult(**vars(summary), replicate_estimates=replicates,
                                     variance_center=center, included=selected)
    if not keep_model:
        return result
    full = _CoxPredictionData(rows.time, rows.event, rows.covariates, weight, rows.levels, rows.model_codes,
                              ties, rows.entry)
    return SurveyReplicateCoxModel(**vars(result), _prediction_state=_ReplicatePredictionState(
        full, replicate_weights, design.scale, design.rscales, design.mse,
    ))
