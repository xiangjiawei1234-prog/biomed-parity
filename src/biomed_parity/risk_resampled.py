"""Subject- and pair-averaged risk scores for shared validation resamples."""

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from .risk_scores import CompetingRiskScores, ScoreContrast, _fit_censoring, _integrate_brier, _pvalues, _summary
from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class ResampledRiskScores:
    """Leave-one-out Brier and leave-pair-out time-dependent AUC estimates."""

    horizons: NDArray[np.float64]
    auc: NDArray[np.float64]
    brier: NDArray[np.float64]
    integrated_brier: NDArray[np.float64]
    subject_validation_counts: NDArray[np.intp]
    unobserved_pairs: NDArray[np.intp]
    inference: CompetingRiskScores | None = None


def _pairwise_auc(risks, valid, cases, controls, weights, *, influence):
    n_models, n_subjects = risks.shape[1:]
    sensitivity = np.zeros((n_models, n_subjects)) if influence else None
    if not len(cases) or not len(controls):
        if sensitivity is not None:
            sensitivity.fill(np.nan)
        return np.full(n_models, np.nan), 0, sensitivity

    test_control = valid[:, controls].astype(np.int64)
    control_risks = risks[:, :, controls]
    control_weights = weights[controls]
    case_mass, control_mass = weights[cases].sum(), control_weights.sum()
    denominator = case_mass * control_mass
    numerator = np.zeros(n_models)
    missing = 0
    # Process a block of case-control comparisons at a time.
    block_size = max(1, 1_000_000 // (len(valid) * len(controls)))
    for offset in range(0, len(cases), block_size):
        block = cases[offset:offset + block_size]
        count = valid[:, block].astype(np.int64).T @ test_control
        missing += int((count == 0).sum())
        pair_weights = np.divide(
            weights[block, None] * control_weights, count, where=count != 0,
            out=np.zeros(count.shape),
        )
        for model in range(n_models):
            case = risks[:, model, block, None]
            control = control_risks[:, model, None, :]
            wins = np.count_nonzero(case > control, axis=0)
            ties = np.count_nonzero(case == control, axis=0)
            contribution = (wins + ties / 2) * pair_weights
            numerator[model] += contribution.sum()
            if sensitivity is not None:
                sensitivity[model, block] = contribution.sum(axis=1)
                sensitivity[model, controls] += contribution.sum(axis=0)
    estimate = np.clip(numerator / denominator, 0, 1)
    if sensitivity is not None:
        sensitivity /= denominator
        sensitivity[:, cases] -= estimate[:, None] * weights[cases] / case_mass
        sensitivity[:, controls] -= estimate[:, None] * control_weights / control_mass
    return estimate, missing, sensitivity


def score_resampled_competing_risks(
    time: ArrayLike,
    status: ArrayLike,
    horizons: ArrayLike,
    risks: ArrayLike,
    *,
    cause: int = 1,
    auc_method: Literal["cause", "riskregression"] = "cause",
    confidence_level: float | None = None,
    conservative: bool = False,
    censoring_covariates: ArrayLike | None = None,
    censoring_strata: ArrayLike | None = None,
) -> ResampledRiskScores:
    """Score shared resampled risks using the leave-one-/pair-out estimands.

    risks has shape resamples × models × subjects × horizons, or may omit
    the model axis for a single model. For each subject and resample give
    either complete probabilities or NaN everywhere. A subject's Brier
    residual is averaged over its validation draws. Case-control orderings
    are averaged over draws in which both subjects were held out together.
    Pass confidence_level to return influence-function intervals and paired
    model contrasts. Conservative inference conditions on the IPCW weights.
    """
    times = _numeric_vector(time, "time")
    events = _numeric_vector(status, "status")
    evaluation = _numeric_vector(horizons, "horizons")
    if times.shape != events.shape or np.any(times < 0):
        raise ValueError("time and status must be aligned with nonnegative follow-up")
    if np.any((events < 0) | (events != np.floor(events))):
        raise ValueError("status must contain nonnegative integer codes")
    if evaluation[0] < 0 or evaluation[-1] > times.max() or np.any(np.diff(evaluation) <= 0):
        raise ValueError("horizons must increase strictly within [0, maximum follow-up]")
    if not isinstance(cause, Integral) or isinstance(cause, bool) or cause < 1:
        raise ValueError("cause must be a positive integer")
    if auc_method not in ("cause", "riskregression"):
        raise ValueError("auc_method must be 'cause' or 'riskregression'")
    if confidence_level is not None and (
        not isinstance(confidence_level, Real) or not 0 < confidence_level < 1
    ):
        raise ValueError("confidence_level must be between 0 and 1")
    if not isinstance(conservative, (bool, np.bool_)):
        raise ValueError("conservative must be boolean")

    risks = np.asarray(risks)
    if risks.ndim == 3:
        risks = risks[:, None, :, :]
    if (
        risks.ndim != 4 or not all(risks.shape[:2]) or risks.shape[2:] != (len(times), len(evaluation))
        or risks.dtype.kind not in "buif" or np.any((risks < 0) | (risks > 1))
    ):
        raise ValueError("risks must contain probabilities or NaN by resample, model, subject and horizon")
    valid = np.isfinite(risks).all(axis=(1, 3))
    if not np.all(valid | np.isnan(risks).all(axis=(1, 3))) or not np.any(valid):
        raise ValueError("risks must use shared validation rows for all models and horizons")
    risks = risks.astype(float, copy=False)
    counts = valid.sum(axis=0)
    ever_valid = counts > 0
    censoring = _fit_censoring(times, events, censoring_covariates, censoring_strata)
    competing = (events > 0) & (events != cause)
    if auc_method == "riskregression":
        causes = np.unique(events[events > 0])
        if len(causes) > 1:
            competing = events == (causes[0] if cause == causes[1] else causes[1])
        # This reference keeps each subject's first prediction-horizon Wt
        # when reducing the response table to one row per subject.
        reference_weights, _ = censoring.weights_at(
            np.zeros(len(times), dtype=bool), times > evaluation[0], evaluation[0],
        )
    auc = np.empty((risks.shape[1], len(evaluation)))
    brier = np.empty_like(auc)
    infer = confidence_level is not None
    if infer:
        auc_if = np.empty((*auc.shape, len(times)))
        brier_if = np.empty_like(auc_if)
    estimate_censoring = not conservative and np.all(ever_valid)
    auc_censoring = estimate_censoring
    unobserved = np.zeros(len(evaluation), dtype=np.intp)
    for index, horizon in enumerate(evaluation):
        after = times > horizon
        observed = ~after & (events != 0)
        cases = observed & (events == cause)
        controls = after | (observed & competing)
        weights, included = censoring.weights_at(observed, after, horizon)
        errors = np.nansum((risks[..., index] - cases)**2, axis=0)
        errors = np.divide(errors, counts, where=ever_valid, out=np.zeros_like(errors))
        residuals = errors * weights
        brier[:, index] = residuals.mean(axis=1)
        auc_weights = np.where(after, reference_weights, weights) if auc_method == "riskregression" else weights
        auc[:, index], unobserved[index], auc_sensitivity = _pairwise_auc(
            risks[..., index], valid, np.flatnonzero(ever_valid & cases),
            np.flatnonzero(ever_valid & controls), auc_weights, influence=infer,
        )
        if infer:
            brier_if[:, index] = residuals - residuals[:, ever_valid].mean(axis=1, keepdims=True)
            auc_if[:, index] = len(times) * auc_sensitivity
            if auc_method == "riskregression" and unobserved[index]:
                auc_censoring = False
            for model in range(risks.shape[1]):
                if estimate_censoring:
                    brier_if[model, index] += censoring.sampling_influence(residuals[model], included)
                if auc_censoring and np.isfinite(auc[model, index]):
                    # The compatibility path uses horizon-specific censoring
                    # influence even when the point AUC reuses earlier weights.
                    auc_if[model, index] += censoring.sampling_influence(auc_if[model, index], included)
    integrated = _integrate_brier(evaluation, brier)
    inference = None
    if infer:
        auc_if[..., ~ever_valid] = np.nan
        brier_if[..., ~ever_valid] = np.nan
        critical = norm.isf((1 - confidence_level) / 2)
        contrasts = []
        for reference, model in combinations(range(risks.shape[1]), 2):
            d_auc = _summary(auc[model] - auc[reference], auc_if[model] - auc_if[reference],
                             critical, clipped=False, evaluated=ever_valid)
            d_brier = _summary(brier[model] - brier[reference], brier_if[model] - brier_if[reference],
                               critical, clipped=False, evaluated=ever_valid)
            contrasts.append(ScoreContrast(model, reference, d_auc, d_brier, _pvalues(d_auc), _pvalues(d_brier)))
        inference = CompetingRiskScores(
            evaluation, _summary(auc, auc_if, critical, clipped=True, evaluated=ever_valid),
            _summary(brier, brier_if, critical, clipped=True, evaluated=ever_valid),
            tuple(contrasts), integrated,
        )
    return ResampledRiskScores(
        evaluation, auc, brier, integrated, counts, unobserved, inference,
    )
