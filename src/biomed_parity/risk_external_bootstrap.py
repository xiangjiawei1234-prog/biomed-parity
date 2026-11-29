"""Two-sample bootstrap inference for external competing-risk validation."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .risk_bootstrap import BootstrapRiskContrast, BootstrapRiskSummary, _bootstrap_summary, _resamples
from .risk_cross_validation import RiskRefit, _validation_inputs, _validation_risks
from .risk_scores import CompetingRiskScores, _fit_censoring, _integrate_brier, _weighted_auc, score_competing_risks


@dataclass(frozen=True)
class ExternalRiskContrast(BootstrapRiskContrast):
    integrated_brier: BootstrapRiskSummary


@dataclass(frozen=True)
class ExternalRiskBootstrap:
    """Original external scores and a paired two-sample bootstrap distribution."""

    model_names: tuple[str, ...]
    training_indices: NDArray[np.intp]
    validation_indices: NDArray[np.intp]
    point: CompetingRiskScores
    auc: BootstrapRiskSummary
    brier: BootstrapRiskSummary
    integrated_brier: BootstrapRiskSummary
    contrasts: tuple[ExternalRiskContrast, ...]


def _external_draws(training_size, validation_size, training, validation, n_resamples, resample, seed):
    if resample not in ("both", "training", "validation"):
        raise ValueError("resample must be 'both', 'training', or 'validation'")
    if n_resamples is not None and (not isinstance(n_resamples, Integral) or
                                   isinstance(n_resamples, (bool, np.bool_)) or n_resamples < 1):
        raise ValueError("n_resamples must be a positive integer")
    options = (("training", training_size, training), ("validation", validation_size, validation))
    fixed = []
    counts = set() if n_resamples is None else {n_resamples}
    for name, size, rows in options:
        if rows is None:
            fixed.append(None)
        else:
            if resample not in ("both", name):
                raise ValueError(f"{name}_indices require resampling {name}")
            checked = _resamples(rows, size, None, None, True, None)
            fixed.append(checked)
            counts.add(len(checked))
    if len(counts) > 1:
        raise ValueError("training and validation resamples must have the same number of draws")
    count = next(iter(counts), 200)
    generates = any(rows is None and resample in ("both", name)
                    for (name, _, _), rows in zip(options, fixed, strict=True))
    child_seeds = np.random.default_rng(seed).integers(0, 2**63 - 1, 2) if generates else (None, None)
    sources = []
    for (name, size, _), rows, child_seed in zip(options, fixed, child_seeds, strict=True):
        if rows is None:
            if resample in ("both", name):
                rows = _resamples(None, size, None, count, True, child_seed)
            else:
                rows = np.broadcast_to(np.arange(size), (count, size))
        rows.flags.writeable = False
        sources.append(rows)
    return sources


def _resampled_scores(times, events, horizons, risks, cause, censoring):
    auc = np.empty((len(risks), len(horizons)))
    brier = np.empty_like(auc)
    for j, h in enumerate(horizons):
        cases = (times <= h) & (events == cause)
        weights, _ = censoring.weights_at((times <= h) & (events > 0), times > h, h)
        predicted = risks[:, :, j]
        brier[:, j] = np.mean(weights * (predicted - cases)**2, axis=1)
        for i, model_risks in enumerate(predicted):
            auc[i, j] = _weighted_auc(model_risks, weights * cases, weights * ~cases)[0]
    return auc, brier, _integrate_brier(horizons, brier)


def bootstrap_external_competing_risks(
    time: ArrayLike,
    status: ArrayLike,
    horizons: ArrayLike,
    refit_models: Mapping[str, RiskRefit],
    *,
    training_size: int,
    training_indices: ArrayLike | None = None,
    validation_indices: ArrayLike | None = None,
    n_resamples: int | None = None,
    resample: Literal["both", "training", "validation"] = "both",
    seed: int | np.random.Generator | None = None,
    cause: int = 1,
    confidence_level: float = .95,
    censoring_covariates: ArrayLike | None = None,
    censoring_strata: ArrayLike | None = None,
) -> ExternalRiskBootstrap:
    """Resample independent development and external-validation cohorts.

    Each model callback receives indices into its development cohort, indices
    into the external cohort, and horizons. Duplicate indices represent
    repeated subjects. Validation arrays refer only to the external cohort.
    The censoring model is refitted on each resampled validation set.
    """
    if not isinstance(training_size, Integral) or isinstance(training_size, (bool, np.bool_)) or training_size < 2:
        raise ValueError("training_size must be an integer of at least two")
    if not isinstance(cause, Integral) or isinstance(cause, (bool, np.bool_)) or cause < 1:
        raise ValueError("cause must be a positive integer")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    times, events, evaluation, models = _validation_inputs(time, status, horizons, refit_models)
    if len(times) < 2:
        raise ValueError("external validation requires at least two subjects")
    training, validation = _external_draws(training_size, len(times), training_indices, validation_indices,
                                           n_resamples, resample, seed)
    all_training = np.arange(training_size)
    all_validation = np.arange(len(times))
    all_training.flags.writeable = all_validation.flags.writeable = False
    point_risks = np.stack([_validation_risks(model, all_training, all_validation, evaluation, f"model {name!r}")
                            for name, model in models])
    point = score_competing_risks(times, events, evaluation, point_risks, cause=cause,
                                  confidence_level=confidence_level, censoring_covariates=censoring_covariates,
                                  censoring_strata=censoring_strata)
    covariates = None if censoring_covariates is None else np.asarray(censoring_covariates)
    strata = None if censoring_strata is None else np.asarray(censoring_strata)
    fixed_censoring = _fit_censoring(times, events, covariates, strata) if resample == "training" else None
    auc, brier, integrated = np.full((3, len(training), len(models), len(evaluation)), np.nan)
    for i, (train, visit) in enumerate(zip(training, validation, strict=True)):
        supported = np.searchsorted(evaluation, times[visit].max(), side="right")
        if supported == 0:
            continue
        horizon = evaluation[:supported]
        if resample == "validation":
            risks = point_risks[:, visit, :supported]
        else:
            risks = np.stack([_validation_risks(model, train, visit, horizon, f"model {name!r}, resample {i}")
                              for name, model in models])
        censoring = fixed_censoring if fixed_censoring is not None else _fit_censoring(
            times[visit], events[visit], None if covariates is None else covariates[visit],
            None if strata is None else strata[visit],
        )
        a, b, ibs = _resampled_scores(times[visit], events[visit], horizon, risks, cause, censoring)
        auc[i, :, :supported], brier[i, :, :supported], integrated[i, :, :supported] = a, b, ibs

    contrasts = tuple(
        ExternalRiskContrast(model, reference, *(_bootstrap_summary(values[:, model] - values[:, reference],
                                                                  confidence_level)
                                                 for values in (auc, brier, integrated)))
        for reference, model in combinations(range(len(models)), 2)
    )
    return ExternalRiskBootstrap(tuple(name for name, _ in models), training, validation, point,
                                 *(_bootstrap_summary(values, confidence_level) for values in (auc, brier, integrated)),
                                 contrasts)
