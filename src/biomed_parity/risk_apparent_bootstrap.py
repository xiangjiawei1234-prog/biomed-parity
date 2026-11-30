"""Joint refit-and-evaluation bootstrap for a single competing-risk cohort."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .risk_bootstrap import BootstrapRiskSummary, _bootstrap_summary, _resamples
from .risk_cross_validation import RiskRefit, _validation_inputs, _validation_risks
from .risk_scores import CompetingRiskScores, _fit_censoring, _resampled_scores, score_competing_risks


@dataclass(frozen=True)
class ApparentRiskMetric:
    """Apparent, original-cohort and paired optimism distributions for one score."""

    apparent: BootstrapRiskSummary
    original: BootstrapRiskSummary
    optimism: BootstrapRiskSummary
    optimism_corrected: NDArray[np.float64]

    def covariance(
        self, component: Literal["apparent", "original", "optimism"] = "apparent",
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return joint sample covariance and the mask of complete bootstrap draws.

        Columns are flattened in model-then-horizon order. At least two
        complete draws are required for a finite covariance estimate.
        """
        if component not in ("apparent", "original", "optimism"):
            raise ValueError("component must be 'apparent', 'original', or 'optimism'")
        values = getattr(self, component).replicates
        flat = values.reshape(len(values), -1)
        valid = np.isfinite(flat).all(axis=1)
        usable = flat[valid]
        if len(usable) < 2:
            return np.full((flat.shape[1], flat.shape[1]), np.nan), valid
        centered = usable - usable.mean(axis=0)
        return (centered.T @ centered) / (len(usable) - 1), valid


@dataclass(frozen=True)
class ApparentRiskContrast:
    model: int
    reference: int
    auc: ApparentRiskMetric
    brier: ApparentRiskMetric
    integrated_brier: ApparentRiskMetric


@dataclass(frozen=True)
class ApparentRiskBootstrap:
    """Same-cohort bootstrap estimates and paired optimism correction."""

    model_names: tuple[str, ...]
    train_indices: NDArray[np.intp]
    point: CompetingRiskScores
    auc: ApparentRiskMetric
    brier: ApparentRiskMetric
    integrated_brier: ApparentRiskMetric
    contrasts: tuple[ApparentRiskContrast, ...]


def _bootstrap_metric(apparent, original, point, confidence_level):
    optimism = _bootstrap_summary(apparent - original, confidence_level)
    return ApparentRiskMetric(_bootstrap_summary(apparent, confidence_level),
                              _bootstrap_summary(original, confidence_level), optimism, point - optimism.estimate)


def bootstrap_apparent_competing_risks(
    time: ArrayLike,
    status: ArrayLike,
    horizons: ArrayLike,
    refit_models: Mapping[str, RiskRefit],
    *,
    train_indices: ArrayLike | None = None,
    n_resamples: int = 200,
    seed: int | np.random.Generator | None = None,
    cause: int = 1,
    confidence_level: float = .95,
    censoring_covariates: ArrayLike | None = None,
    censoring_strata: ArrayLike | None = None,
) -> ApparentRiskBootstrap:
    """Refit and score each resample of a single competing-risk cohort.

    The callback predicts all original subjects from each bootstrap training
    draw. The apparent score uses those predictions on the same resampled
    subjects, with multiplicity and refitted censoring weights. The original
    cohort score uses the same fit and censoring weights estimated on the
    original cohort. Their paired difference estimates optimism. The
    optimism-corrected point is the full-data score minus mean optimism.
    """
    if not isinstance(cause, Integral) or isinstance(cause, (bool, np.bool_)) or cause < 1:
        raise ValueError("cause must be a positive integer")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    times, events, evaluation, models = _validation_inputs(time, status, horizons, refit_models)
    if len(times) < 2:
        raise ValueError("same-cohort validation requires at least two subjects")
    train = _resamples(train_indices, len(times), None, n_resamples, True, seed)
    complete = np.arange(len(times))
    train.flags.writeable = complete.flags.writeable = False
    covariates = None if censoring_covariates is None else np.asarray(censoring_covariates)
    strata = None if censoring_strata is None else np.asarray(censoring_strata)
    point_risks = np.stack([_validation_risks(refit, complete, complete, evaluation, f"model {name!r}")
                            for name, refit in models])
    point = score_competing_risks(times, events, evaluation, point_risks, cause=cause,
                                  confidence_level=confidence_level, censoring_covariates=covariates,
                                  censoring_strata=strata)
    censoring = _fit_censoring(times, events, covariates, strata)
    shape = (3, len(train), len(models), len(evaluation))
    apparent = np.full(shape, np.nan)
    original = np.full(shape, np.nan)
    for index, draw in enumerate(train):
        risks = np.stack([_validation_risks(refit, draw, complete, evaluation, f"model {name!r}, resample {index}")
                          for name, refit in models])
        original[:, index] = _resampled_scores(times, events, evaluation, risks, cause, censoring)
        sample_times, sample_events = times[draw], events[draw]
        supported = np.searchsorted(evaluation, sample_times.max(), side="right")
        if supported:
            sample_censoring = _fit_censoring(sample_times, sample_events,
                                              None if covariates is None else covariates[draw],
                                              None if strata is None else strata[draw])
            apparent[:, index, :, :supported] = _resampled_scores(
                sample_times, sample_events, evaluation[:supported], risks[:, draw, :supported], cause, sample_censoring,
            )
    point_values = (point.auc.estimate, point.brier.estimate, point.integrated_brier)
    metrics = zip(apparent, original, point_values, strict=True)
    summaries = tuple(_bootstrap_metric(a, b, p, confidence_level) for a, b, p in metrics)
    contrasts = tuple(
        ApparentRiskContrast(model, reference, *(
            _bootstrap_metric(a[:, model] - a[:, reference], b[:, model] - b[:, reference],
                              p[model] - p[reference], confidence_level)
            for a, b, p in zip(apparent, original, point_values, strict=True)
        ))
        for reference, model in combinations(range(len(models)), 2)
    )
    return ApparentRiskBootstrap(tuple(name for name, _ in models), train, point, *summaries, contrasts)
