"""Cox regression for nested two-phase simple random sampling designs."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Hashable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._cox import _fit_likelihood
from ._survey_cox_path import SurveyCoxPathPrediction, _predict_survival_path
from ._survey_cox_predict import SurveyCoxPrediction, _CoxPredictionData, _predict_survival
from ._survey_taylor import _design_codes, _design_df
from .survey_cox import SurveyCoxResult, _check_cox_options, _cox_result, _cox_rows, _domain
from .survey_twophase import _TwoPhaseSample, _two_phase_mask, _two_phase_sample


@dataclass(frozen=True)
class SurveyTwoPhaseCoxResult(SurveyCoxResult):
    phase1_covariance: NDArray[np.float64]
    phase2_covariance: NDArray[np.float64]
    included: NDArray[np.bool_]
    record_included: NDArray[np.bool_]


@dataclass(frozen=True)
class _TwoPhasePredictionState(_CoxPredictionData):
    coefficient_influence: np.ndarray
    included: np.ndarray
    sample: _TwoPhaseSample
    units: np.ndarray | None

    def variance(self, influence):
        first, second = self.sample.covariances(influence, units=self.units)
        return first + second


@dataclass(frozen=True)
class SurveyTwoPhaseCoxModel(SurveyTwoPhaseCoxResult):
    """A two-phase Cox fit retaining the data for fixed-profile curves."""

    _prediction_state: _TwoPhasePredictionState = field(repr=False, compare=False)

    def predict_survival(
        self,
        covariates: ArrayLike,
        *,
        times: ArrayLike | None = None,
        model_strata: ArrayLike | None = None,
        se: bool = True,
        convention: str = "linearization",
    ) -> SurveyCoxPrediction:
        """Return fixed-profile survival with two-phase design uncertainty."""
        return _predict_survival(
            self._prediction_state, self.coefficients, self.covariance, covariates, times, model_strata, se, convention,
        )

    def predict_survival_path(
        self, start: ArrayLike, stop: ArrayLike, covariates: ArrayLike, *,
        path_ids: ArrayLike | None = None, model_strata: ArrayLike | None = None,
        times: ArrayLike | None = None, se: bool = True,
    ) -> SurveyCoxPathPrediction:
        """Predict along covariate intervals with joint two-phase design uncertainty."""
        return _predict_survival_path(
            self._prediction_state, self.coefficients, start, stop, covariates, path_ids, model_strata, times, se,
        )


def _missing_rows(values):
    if values.dtype.kind == "O":
        missing = np.fromiter((v is None or v != v for v in values.flat), bool, count=values.size)
        return missing.reshape(len(values), -1).any(axis=1)
    if values.dtype.kind == "f":
        return np.isnan(values).reshape(len(values), -1).any(axis=1)
    return np.zeros(len(values), dtype=bool)


def _phase2_cox_rows(phase2, subset, unit_index, time, *model_inputs, missing="raise"):
    if missing not in ("raise", "omit"):
        raise ValueError("missing must be raise or omit")
    n_phase2 = int(phase2.sum())
    if subset is not None and np.shape(subset) == (n_phase2,):
        domain = _domain(subset, n_phase2)
    else:
        domain = _domain(subset, phase2.size)[phase2]
    if not domain.any():
        raise ValueError("subset must select at least one phase-two unit")

    units = None
    observed = phase2
    if unit_index is not None:
        index = np.asarray(unit_index)
        if (index.shape != np.shape(time) or index.ndim != 1 or index.dtype.kind not in "iu"
                or np.any(index < 0) or np.any(index >= phase2.size)):
            raise ValueError("unit_index must map every record to a zero-based phase-one row")
        observed = phase2[index]
        units = (np.cumsum(phase2) - 1)[index[observed]]
    records = domain if units is None else domain[units]
    if not records.any():
        raise ValueError("the domain contains no phase-two records")

    def phase2_values(values):
        if values is None:
            return None
        if np.ma.isMaskedArray(values):
            values = values.astype(object).filled(np.nan)
        elif np.asarray(values).dtype.kind in "US":
            values = np.asarray(values, dtype=object)
        else:
            values = np.asarray(values)
        if units is not None and (not values.ndim or len(values) != observed.size):
            raise ValueError("model inputs must have one row per record when supplying unit_index")
        return values[observed] if values.ndim and len(values) == observed.size else values

    inputs = tuple(phase2_values(values) for values in (time, *model_inputs))
    if missing == "omit":
        records = records.copy()
        for values in inputs:
            if values is not None:
                if not values.ndim or len(values) != len(records):
                    raise ValueError("model inputs must align with phase-two records")
                records &= ~_missing_rows(values)
        if not records.any():
            raise ValueError("no complete phase-two records in the domain")
    included = phase2.copy()
    included[phase2] = records if units is None else np.bincount(units[records], minlength=n_phase2) > 0
    return inputs, records, units, included


def svycoxph_twophase(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    phase2: ArrayLike,
    *,
    phase1_population: int | Mapping[Hashable, int] | None = None,
    phase1_strata: ArrayLike | None = None,
    phase2_strata: ArrayLike | None = None,
    phase2_psu: ArrayLike | None = None,
    start: ArrayLike | None = None,
    unit_index: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    ties: str = "efron",
    confidence_level: float = 0.95,
    keep_model: bool = False,
    missing: str = "raise",
) -> SurveyTwoPhaseCoxResult:
    """Fit a Cox model with full two-phase sampling covariance.

    Design columns describe the full phase-one frame. Each model input may
    describe either the full frame or just phase-two units in mask order.
    A Boolean subset selects a model domain within phase two. Off-domain
    influence is zero within the original two-phase sampling design.
    Supply unit_index for record-level inputs when a phase-one unit has
    several records. It maps each record to a zero-based phase-one row.
    missing="omit" excludes incomplete model records within the design.
    record_included follows phase-two records before model exclusions.
    """
    _check_cox_options(ties, confidence_level)
    if not isinstance(keep_model, (bool, np.bool_)):
        raise ValueError("keep_model must be Boolean")
    phase2 = _two_phase_mask(phase2)
    sample = _two_phase_sample(phase2, phase1_population, phase1_strata, phase2_strata, phase2_psu)
    model_inputs, records, units, included = _phase2_cox_rows(phase2, subset, unit_index, time, status, covariates,
                                                              start, model_strata, missing=missing)
    rows = _cox_rows(*model_inputs, selected=records)
    weights = sample.weights
    if units is not None:
        weights = weights[units]
    weights = weights[records]
    weights = weights / (weights.sum() / records.size)
    sets = rows.risk_sets(weights)
    dimension = rows.scales.size
    beta, likelihood, null, naive = _fit_likelihood(sets, dimension, ties)
    influence = np.zeros((records.size, dimension))
    influence[records] = rows.coefficient_influence(sets, beta, naive, ties)
    covariance1, covariance2 = sample.covariances(influence, units=units)
    clusters, groups, _ = _design_codes(phase2_psu, phase2_strata, None, phase2.size)
    design_df = _design_df(clusters, groups, included)
    summary = _cox_result(beta / rows.scales, covariance1 + covariance2, naive / np.outer(rows.scales, rows.scales),
                          likelihood, null, design_df, confidence_level)
    result = SurveyTwoPhaseCoxResult(**vars(summary), phase1_covariance=covariance1, phase2_covariance=covariance2,
                                     included=included, record_included=records)
    if not keep_model:
        return result
    state = _TwoPhasePredictionState(rows.time, rows.event, rows.covariates, weights, rows.levels, rows.model_codes,
                                     ties, rows.entry, influence, records, sample, units)
    return SurveyTwoPhaseCoxModel(**vars(result), _prediction_state=state)
