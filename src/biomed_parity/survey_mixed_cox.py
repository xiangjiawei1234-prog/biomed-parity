"""Mixed-effects Cox regression with Taylor and replicate survey covariance."""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
import warnings
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from ._cox import _RiskSets
from ._survey_mixed_curves import (
    _TaylorCurves, _approximate_pps, _multistage_variance, _pps_variance, _two_phase_variance,
)
from ._survey_taylor import _design_codes, _design_df, _recursive_variance
from ._survival_inputs import _encode_labels, _event_vector, _numeric_vector
from .coxme_covariance import CoxCovarianceFit, coxme_covariance, coxme_covariance_design
from .survey_cox import _domain
from .survey_cox_twophase import _missing_rows, _phase2_cox_rows
from .survey_replicates import SurveyReplicateDesign, _replicate_covariance, _replicate_deviations
from .survey_twophase import _two_phase_mask, _two_phase_sample


@dataclass(frozen=True)
class SurveyMixedCoxFit:
    """Weighted mixed Cox fit and sampling-design covariance for its fixed effects."""

    fit: CoxCovarianceFit
    covariance: NDArray[np.float64]
    design_df: float
    residual_df: float
    included: NDArray[np.bool_]
    linearized: NDArray[np.float64] | None = None
    replicate_estimates: NDArray[np.float64] | None = None
    variance_center: NDArray[np.float64] | None = None

    _taylor_curves: _TaylorCurves | None = field(default=None, repr=False, kw_only=True)
    _prediction_replicates: tuple[tuple[CoxCovarianceFit, ...], float, NDArray[np.float64], bool] | None = field(
        default=None, repr=False, kw_only=True,
    )

    @property
    def coefficients(self):
        return self.fit.coefficients

    def predict_survival(self, times, covariates, *, confidence_level=.95, **profiles):
        """Conditional survival with pointwise design uncertainty."""
        return self._predict("predict_survival", times, covariates, confidence_level, profiles)

    def predict_marginal_survival(self, times, covariates, *, confidence_level=.95, **profiles):
        """Population survival with pointwise design uncertainty."""
        return self._predict("predict_marginal_survival", times, covariates, confidence_level, profiles)

    def _predict(self, method, times, covariates, level, profiles):
        if level is None:
            return getattr(self.fit, method)(times, covariates, **profiles)
        if not 0 < level < 1:
            raise ValueError("confidence_level must be between zero and one")
        if self._taylor_curves is not None:
            return self._taylor_curves.predict(self.fit, method, times, covariates, level, **profiles)
        if self._prediction_replicates is None:
            raise ValueError("use keep_prediction_data=True or svycoxme_replicates with keep_fits=True")
        full = getattr(self.fit, method)(times, covariates, **profiles)
        fits, scale, rscales, mse = self._prediction_replicates
        predictions = []
        for fit in fits:
            if profiles.get("random_design") is not None and fit.cluster_ids != self.fit.cluster_ids:
                raise ValueError("random_design requires identical random-effect columns in every replicate")
            predictions.append(getattr(fit, method)(times, covariates, **profiles))

        def standard_error(name):
            estimates = np.stack([getattr(p, name).ravel() for p in predictions])
            point = getattr(full, name)
            if not np.isfinite(estimates).all() or not np.isfinite(point).all():
                raise ArithmeticError("survey survival estimates must be finite for replicate intervals")
            deviations, _ = _replicate_deviations(estimates, point.ravel(), rscales, mse)
            return np.sqrt(scale * np.einsum("ij,ij->j", deviations, deviations)).reshape(point.shape)

        se = standard_error("cumulative_hazard")
        hazard = full.cumulative_hazard
        if np.any((hazard == 0) & (se > 0)):
            raise ArithmeticError("zero cumulative hazard with nonzero replicate uncertainty")
        with np.errstate(divide="ignore", over="ignore"):
            radius = -ndtri((1 - level) / 2) * np.divide(se, hazard, out=np.zeros_like(se), where=hazard > 0)
            lower = np.exp(-np.exp(np.log(hazard) + radius))
            upper = np.exp(-np.exp(np.log(hazard) - radius))
        return replace(full, cumulative_hazard_se=se, survival_se=standard_error("survival"),
                       lower=lower, upper=upper)


@dataclass(frozen=True, kw_only=True)
class SurveyTwoPhaseMixedCoxFit(SurveyMixedCoxFit):
    """Mixed Cox fit with the two sampling phases' covariance contributions."""

    phase1_covariance: NDArray[np.float64]
    phase2_covariance: NDArray[np.float64]
    record_included: NDArray[np.bool_]


class _SurveyMixedCoxData:
    def __init__(self, time, status, covariates, cluster, covariance_kernels, kernel_scales,
                 cluster_order, start, model_strata, ties, count, offset, random_design, random_effect_ids):
        self.time, self.event = _numeric_vector(time, "time"), _event_vector(status)
        self.covariates = np.asarray(covariates)
        if (self.time.shape != (count,) or self.event.shape != (count,) or self.covariates.ndim != 2
                or len(self.covariates) != count or self.covariates.shape[1] == 0):
            raise ValueError("time, status and fixed covariates must match the survey design")
        self.random_design = None
        if random_design is None:
            if random_effect_ids is not None:
                raise ValueError("random_effect_ids requires a random_design")
            self.labels, self.group = _encode_labels(cluster, cluster_order, count, "cluster")
        else:
            if cluster is not None or cluster_order is not None:
                raise ValueError("set cluster and cluster_order to None when supplying a random_design")
            self.random_design = np.asarray(random_design)
            if (self.random_design.ndim != 2 or len(self.random_design) != count or not self.random_design.shape[1]
                    or self.random_design.dtype.kind not in "buif"):
                raise ValueError("random_design must be a numeric matrix matching the survey rows")
            width = self.random_design.shape[1]
            labels = tuple(range(width)) if random_effect_ids is None else tuple(random_effect_ids)
            self.labels, _ = _encode_labels(labels, labels, width, "random_effect_ids")
        size = len(self.labels)
        kernels = np.eye(size) if covariance_kernels is None else np.asarray(covariance_kernels)
        if kernels.ndim == 2:
            kernels = kernels[None, :, :]
        if kernels.ndim != 3 or kernels.shape[1:] != (size, size):
            raise ValueError("each covariance kernel must use the full random-effect order")
        if ties not in ("breslow", "efron"):
            raise ValueError("ties must be breslow or efron")
        self.kernels, self.kernel_scales, self.ties = kernels, kernel_scales, ties
        self.start = None if start is None else _numeric_vector(start, "start")
        if self.start is not None and self.start.shape != (count,):
            raise ValueError("start must match the survey design")
        self.offset = None if offset is None else _numeric_vector(offset, "offset")
        if self.offset is not None and self.offset.shape != (count,):
            raise ValueError("offset must match the survey design")
        self.model_strata = None
        if model_strata is not None:
            _encode_labels(model_strata, None, count, "model_strata")
            self.model_strata = np.asarray(model_strata, dtype=object)

    def fit(self, rows, weights):
        start = None if self.start is None else self.start[rows]
        strata = None if self.model_strata is None else self.model_strata[rows]
        offset = None if self.offset is None else self.offset[rows]
        if self.random_design is not None:
            result = coxme_covariance_design(
                self.time[rows], self.event[rows], self.covariates[rows], self.random_design[rows], self.kernels,
                random_effect_ids=self.labels, kernel_scales=self.kernel_scales,
                start=start, strata=strata, weights=weights, offset=offset, ties=self.ties,
            )
            return result, None
        active, group = np.unique(self.group[rows], return_inverse=True)
        kernel = self.kernels[:, active[:, None], active]
        result = coxme_covariance(
            self.time[rows], self.event[rows], self.covariates[rows], group, kernel,
            cluster_order=tuple(range(len(active))), kernel_scales=self.kernel_scales,
            start=start, strata=strata, weights=weights, offset=offset, ties=self.ties,
        )
        labels = tuple(self.labels[index] for index in active)
        return replace(result, cluster_ids=labels), group

    def influence(self, rows, weights, result, group, *, covariance=None, normalization=None):
        fixed = self.covariates[rows]
        random = (np.eye(len(result.cluster_ids))[group] if self.random_design is None else self.random_design[rows])
        design = np.column_stack((fixed, random))
        coefficient = np.r_[result.coefficients, result.random_effects]
        strata = np.zeros(len(design), dtype=int) if self.model_strata is None else self.model_strata[rows]
        start = None if self.start is None else self.start[rows]
        offset = None if self.offset is None else self.offset[rows]
        time, event = self.time[rows], self.event[rows]
        linearized = np.empty_like(fixed, dtype=float)
        width = fixed.shape[1]
        if covariance is not None:
            scores = np.empty_like(design, dtype=float)
            risks = []
        for stratum in np.unique(strata):
            risk_set = _RiskSets.build(time, event, design, weights, np.flatnonzero(strata == stratum),
                                       entry=start, offset=offset)
            score = risk_set.evaluate(coefficient, self.ties, linearize=True)
            if covariance is not None:
                risks.append(risk_set)
                scores[risk_set.order] = score
            linearized[risk_set.order] = np.einsum("ni,ij->nj", score[:, :width], result.covariance)
        if covariance is not None:
            if normalization is not None:
                # The domain mean sampling weight changes with each perturbation.
                scores -= (normalization / normalization.sum())[:, None] * scores.sum(axis=0)
            joint = np.einsum("ni,ij->nj", scores, result.joint_covariance)
            return linearized, _TaylorCurves(tuple(risks), self.ties, joint, covariance)
        return linearized, None


def svycoxme(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike | None,
    weights: ArrayLike,
    *,
    covariance_kernels: ArrayLike | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    cluster_order: Sequence | None = None,
    random_design: ArrayLike | None = None,
    random_effect_ids: Sequence | None = None,
    case_weights: ArrayLike | None = None,
    start: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    psu: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    pps: Literal["brewer"] | None = None,
    subset: ArrayLike | None = None,
    rescale: bool = True,
    keep_prediction_data: bool = False,
    ultimate_cluster: bool = False,
    lonely_psu: str = "fail",
    ties: str = "efron",
) -> SurveyMixedCoxFit:
    """Fit a Gaussian mixed Cox model and recursive Taylor survey variance.

    Optional case weights multiply the sampling weights after the survey
    weight normalization. Offsets and sampling design metadata use the
    original rows. Set ``cluster=None`` to supply an explicit random design
    whose columns determine the order of the covariance kernels.
    ``pps="brewer"`` uses per-unit sampling fractions in ``fpc`` for
    the Brewer approximation to PPS variance. Set keep_prediction_data=True
    for Taylor survival intervals conditional on the fitted kernel scales.
    """
    weights = _numeric_vector(weights, "weights")
    if np.any(weights < 0):
        raise ValueError("sampling weights must be nonnegative")
    if not isinstance(rescale, (bool, np.bool_)) or not isinstance(ultimate_cluster, (bool, np.bool_)):
        raise ValueError("rescale and ultimate_cluster must be Boolean")
    if lonely_psu not in ("fail", "remove", "certainty", "adjust", "average"):
        raise ValueError("lonely_psu must be fail, remove, certainty, adjust or average")
    if pps not in (None, "brewer") or (pps == "brewer" and fpc is None):
        raise ValueError("pps must be None or brewer, and brewer requires sampling fractions in fpc")
    count = len(weights)
    domain = _domain(subset, count)
    rows = domain & (weights > 0)
    if not rows.any():
        raise ValueError("the domain must contain positive sampling weights")
    data = _SurveyMixedCoxData(time, status, covariates, cluster, covariance_kernels, kernel_scales,
                               cluster_order, start, model_strata, ties, count, offset, random_design, random_effect_ids)
    design_clusters, design_strata, fractions = _design_codes(psu, strata, fpc, count)
    model_weight = weights[rows] / weights[domain].mean() if rescale else weights[rows]
    if case_weights is not None:
        adjustment = _numeric_vector(case_weights, "case_weights")
        if adjustment.shape != (count,) or np.any(adjustment[rows] <= 0):
            raise ValueError("case_weights must provide a positive multiplier for each model row")
        model_weight = model_weight * adjustment[rows]
    result, group = data.fit(rows, model_weight)
    width = len(result.coefficients)
    influence = np.zeros((count, width))
    sampling = (domain, design_clusters, design_strata, fractions, ultimate_cluster, lonely_psu)
    evaluator = partial(_multistage_variance, rows=rows, sampling=sampling, brewer=pps == "brewer")
    influence[rows], curves = data.influence(
        rows, model_weight, result, group, covariance=evaluator if keep_prediction_data else None,
        normalization=weights[rows] if rescale else None,
    )
    covariance = _recursive_variance(influence, domain, design_clusters, design_strata, fractions,
                                     ultimate_cluster, lonely_psu, brewer_pps=pps == "brewer")
    degrees = _design_df(design_clusters, design_strata, domain)
    return SurveyMixedCoxFit(result, covariance, degrees, degrees - width + 1, domain, linearized=influence,
                             _taylor_curves=curves)


def svycoxme_replicates(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike | None,
    design: SurveyReplicateDesign,
    *,
    covariance_kernels: ArrayLike | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    cluster_order: Sequence | None = None,
    random_design: ArrayLike | None = None,
    random_effect_ids: Sequence | None = None,
    start: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    rescale: bool | None = True,
    keep_fits: bool = False,
    ties: str = "efron",
) -> SurveyMixedCoxFit:
    """Refit a mixed Cox model for each replicate-weight column.

    ``rescale=True`` uses full weights summing to one. With ``None`` the
    full weights have mean one. With ``False`` the full weights are used
    directly. Combined replicate columns share the first column's mean
    scaling, as in svycoxme 1.0.0. Set ``cluster=None`` to supply a shared
    explicit random design for the full-sample and replicate fits.
    Set keep_fits=True to retain successful fits for design-based survival intervals.
    """
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    if rescale is not None and not isinstance(rescale, (bool, np.bool_)):
        raise ValueError("rescale must be Boolean or None")
    count = len(design.sampling_weights)
    domain = _domain(subset, count)
    data = _SurveyMixedCoxData(time, status, covariates, cluster, covariance_kernels, kernel_scales,
                               cluster_order, start, model_strata, ties, count, offset, random_design, random_effect_ids)
    if subset is not None:
        design = design.subset(domain)
    weights = design.sampling_weights
    if np.any(weights <= 0):
        raise ValueError("the model domain must have strictly positive sampling weights")
    divisor = weights.mean() if rescale is None else weights.sum() if rescale else 1.
    full, _ = data.fit(domain, weights / divisor)
    if design.combined_weights:
        first_mean = design.replicate_weights[:, 0].mean()
        if first_mean <= 0:
            raise ValueError("combined replicate weights need a positive first column mean")
        replicate_weights = design.replicate_weights / first_mean
    else:
        replicate_weights = design.replicate_weights * (weights / divisor)[:, None]
    retained = []
    replicates = np.full((replicate_weights.shape[1], len(full.coefficients)), np.nan)
    for index, replicate_weight in enumerate(replicate_weights.T):
        keep = replicate_weight > 0
        if not keep.any():
            continue
        included = domain.copy()
        included[domain] = keep
        try:
            fit, _ = data.fit(included, replicate_weight[keep])
        except (ValueError, ArithmeticError):
            continue
        replicates[index] = fit.coefficients
        if keep_fits and np.isfinite(fit.coefficients).all():
            retained.append(fit)
    valid = np.isfinite(replicates).all(axis=1)
    if not valid.any():
        raise ValueError("no replicate produced a finite full-rank mixed Cox fit")
    if not valid.all():
        warnings.warn(f"{np.count_nonzero(~valid)} invalid mixed Cox replicates were discarded", RuntimeWarning, stacklevel=2)
    covariance, center = _replicate_covariance(replicates[valid], full.coefficients, design.scale,
                                               design.rscales[valid], design.mse)
    degrees = design.design_df
    return SurveyMixedCoxFit(full, covariance, degrees, degrees - len(full.coefficients) + 1, domain,
                             replicate_estimates=replicates, variance_center=center,
                             _prediction_replicates=(tuple(retained), design.scale, design.rscales[valid], design.mse)
                             if keep_fits else None)


def svycoxme_twophase(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike | None,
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
    covariance_kernels: ArrayLike | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    cluster_order: Sequence | None = None,
    random_design: ArrayLike | None = None,
    random_effect_ids: Sequence | None = None,
    offset: ArrayLike | None = None,
    rescale: bool = True,
    keep_prediction_data: bool = False,
    ties: str = "efron",
    missing: Literal["raise", "omit"] = "raise",
) -> SurveyTwoPhaseMixedCoxFit:
    """Fit mixed Cox regression with full two-phase sampling covariance.

    The sampling design describes the full phase-one frame. Model inputs
    may describe the full frame or just the phase-two sample. For several
    records per unit, supply a zero-based ``unit_index`` into the phase-one
    frame. The result reports influence aggregated to each phase-one unit.
    ``rescale`` normalizes the model weights to mean one in the fitted domain.
    missing="omit" filters incomplete model records, keeping the survey frame.
    record_included follows phase-two records before model exclusions.
    Set keep_prediction_data=True for survival intervals across both phases.
    """
    if not isinstance(rescale, (bool, np.bool_)):
        raise ValueError("rescale must be Boolean")
    phase2 = _two_phase_mask(phase2)
    sample = _two_phase_sample(phase2, phase1_population, phase1_strata, phase2_strata, phase2_psu)
    inputs, records, units, included = _phase2_cox_rows(
        phase2, subset, unit_index, time, status, covariates, cluster, start, model_strata, offset, random_design,
        missing=missing,
    )
    fit_rows = records
    if missing == "omit":
        # Keep the full sampling frame for covariance but validate only
        # complete model inputs. Subset kernels in their original order.
        cluster_values = inputs[3]
        if cluster_values is not None and (cluster_order is not None or covariance_kernels is not None):
            observed = cluster_values[~_missing_rows(cluster_values)]
            original = (tuple(cluster_order) if cluster_order is not None
                        else _encode_labels(observed, None, len(observed), "cluster")[0])
            if len(set(original)) != len(original) or not set(observed).issubset(original):
                raise ValueError("cluster_order must cover observed cluster labels")
            active = set(cluster_values[records])
            indices = [k for k, label in enumerate(original) if label in active]
            cluster_order = tuple(original[k] for k in indices)
            if covariance_kernels is not None:
                kernels = np.asarray(covariance_kernels)
                if kernels.shape[-2:] != (len(original), len(original)):
                    raise ValueError("each covariance kernel must use the full random-effect order")
                covariance_kernels = kernels[..., indices, :][..., indices]
        inputs = tuple(None if a is None else a[records] for a in inputs)
        fit_rows = np.ones(records.sum(), dtype=bool)
    time, status, covariates, cluster, start, model_strata, offset, random_design = inputs
    if missing == "omit":
        covariates = np.asarray(covariates, dtype=float)
        if random_design is not None:
            random_design = np.asarray(random_design, dtype=float)
    data = _SurveyMixedCoxData(time, status, covariates, cluster, covariance_kernels, kernel_scales,
                               cluster_order, start, model_strata, ties, len(fit_rows), offset, random_design, random_effect_ids)
    frame_rows = np.flatnonzero(phase2)
    record_weights = sample.weights if units is None else sample.weights[units]
    weights = record_weights[records]
    if rescale:
        weights /= weights.mean()
    result, group = data.fit(fit_rows, weights)
    width = len(result.coefficients)
    linearized = np.zeros((phase2.size, width))
    record_units = frame_rows if units is None else frame_rows[units]
    evaluator = None
    if keep_prediction_data:
        sampled_units = np.searchsorted(frame_rows, record_units[records])
        evaluator = partial(_two_phase_variance, units=sampled_units, sample=sample)
    block, curves = data.influence(fit_rows, weights, result, group, covariance=evaluator,
                                   normalization=weights if rescale else None)
    np.add.at(linearized, record_units[records], block)
    first, second = sample.covariances(linearized[phase2])
    design_clusters, design_strata, _ = _design_codes(phase2_psu, phase2_strata, None, phase2.size)
    degrees = _design_df(design_clusters, design_strata, included)
    return SurveyTwoPhaseMixedCoxFit(result, first + second, degrees, degrees - width + 1, included,
                                      record_included=records, linearized=linearized, phase1_covariance=first, phase2_covariance=second,
                                      _taylor_curves=curves)


def svycoxme_pps(
    time: ArrayLike,
    status: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike | None,
    joint_inclusion: ArrayLike | None = None,
    *,
    inclusion: ArrayLike | None = None,
    approximation: Literal["overton", "HR"] | None = None,
    hr_psum: float | Mapping[Hashable, float] | None = None,
    psu: ArrayLike | None = None,
    psu_order: Sequence | None = None,
    strata: ArrayLike | None = None,
    covariance_kernels: ArrayLike | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    cluster_order: Sequence | None = None,
    random_design: ArrayLike | None = None,
    random_effect_ids: Sequence | None = None,
    start: ArrayLike | None = None,
    model_strata: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    rescale: bool = True,
    keep_prediction_data: bool = False,
    variance: Literal["HT", "YG"] = "HT",
    ties: str = "efron",
) -> SurveyMixedCoxFit:
    """Fit a mixed Cox model with one-stage PPS sampling without replacement.

    With only marginal probabilities, supply inclusion in PSU order and
    approximation="overton" or "HR". For HR, hr_psum is the population sum
    of squared inclusion probabilities divided by the stratum sample size,
    keyed by stratum. If omitted, use the stratum's sample mean probability.

    Otherwise supply joint inclusion probabilities for the sampled PSUs, in sorted
    PSU order or in ``psu_order``. The diagonal gives the first-order
    probabilities. Without ``psu``, each model row is its own unit. Influence
    is aggregated within a PSU before applying the HT or Yates–Grundy estimator.
    Set keep_prediction_data=True for survival intervals using that estimator.
    """
    if variance not in ("HT", "YG"):
        raise ValueError("variance must be HT or YG")
    if not isinstance(rescale, (bool, np.bool_)):
        raise ValueError("rescale must be Boolean")
    time = _numeric_vector(time, "time")
    count = len(time)
    psu = np.arange(count) if psu is None else psu
    labels, group = _encode_labels(psu, psu_order, count, "psu")
    if strata is None:
        stratum_labels, strata_codes = (0,), np.zeros(count, dtype=int)
    else:
        stratum_labels, strata_codes = _encode_labels(strata, None, count, "strata")
    by_unit = np.empty(len(labels), dtype=int)
    by_unit[group] = strata_codes
    if not np.array_equal(by_unit[group], strata_codes):
        raise ValueError("each PSU must belong to one sampling stratum")
    domain = _domain(subset, count)
    if not domain.any():
        raise ValueError("the domain must contain at least one record")
    if approximation is None:
        if inclusion is not None or hr_psum is not None:
            raise ValueError("inclusion and hr_psum require an approximation")
        joint = np.asarray(joint_inclusion)
        if (joint.shape != (len(labels), len(labels)) or joint.dtype.kind not in "buif"
                or not np.isfinite(joint).all() or np.any(joint <= 0) or np.any(joint > 1)
                or not np.allclose(joint, joint.T, rtol=1e-12, atol=0)):
            raise ValueError("joint_inclusion must be a symmetric probability matrix in sampled PSU order")
        marginal = joint.diagonal().astype(float)
        upper = np.minimum.outer(marginal, marginal)
        lower = np.maximum(0, marginal[:, None] + marginal - 1)
        if np.any(joint > upper * (1 + 1e-12)) or np.any(joint < lower - 1e-12):
            raise ValueError("joint inclusion probabilities are inconsistent with the marginal probabilities")
        factors = 1 - np.outer(marginal, marginal) / joint
        if variance == "YG":
            factors[np.diag_indices(len(labels))] -= factors.sum(axis=1)
        evaluator = partial(_pps_variance, units=group[domain], factors=factors)
    else:
        if approximation not in ("overton", "HR") or joint_inclusion is not None:
            raise ValueError("choose either joint_inclusion or an overton or HR approximation")
        marginal = _numeric_vector(inclusion, "inclusion")
        if len(marginal) != len(labels) or np.any((marginal <= 0) | (marginal > 1)):
            raise ValueError("inclusion requires one probability in (0, 1] per sampled PSU")
        evaluator = _approximate_pps(group[domain], marginal, by_unit, stratum_labels,
                                     approximation, hr_psum, variance)
    data = _SurveyMixedCoxData(time, status, covariates, cluster, covariance_kernels, kernel_scales,
                               cluster_order, start, model_strata, ties, count, offset, random_design, random_effect_ids)
    weights = 1 / marginal[group[domain]]
    if rescale:
        weights /= weights.mean()
    result, fit_group = data.fit(domain, weights)
    width = len(result.coefficients)
    linearized = np.zeros((count, width))
    linearized[domain], curves = data.influence(
        domain, weights, result, fit_group, covariance=evaluator if keep_prediction_data else None,
        normalization=weights if rescale else None,
    )
    covariance = evaluator(linearized[domain])
    degrees = np.unique(group[domain]).size - np.unique(strata_codes[domain]).size
    return SurveyMixedCoxFit(result, covariance, degrees, degrees - width + 1, domain, linearized=linearized,
                             _taylor_curves=curves)
