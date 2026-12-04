"""Cox proportional-hazards-compatible joint covariate imputation."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve

from ._cox import _RiskSets, _fit_likelihood
from ._multivariate_random_effects import _prior_scale
from .jomo_substantive import SubstantiveModelOptions, _design_rows
from .multilevel_imputation import _inverse_wishart, _positive_integer
from .multilevel_mixed_jomo import _AugmentedResponses, _category_levels, _ConstrainedResidual


@dataclass(frozen=True)
class SubstantiveCoxImputations:
    """Completed covariates and Cox model values in sampling order."""

    covariates: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    partial_log_likelihood: NDArray[np.float64]


def _suffix_sum(values):
    return np.cumsum(values[::-1])[::-1]


class _CoxImputationRisk:
    def __init__(self, times, events, sequential):
        self.events = np.flatnonzero(events)
        self.status = events
        self.starts = self.events if sequential else np.searchsorted(times, times[self.events], side="left")
        self.counts = np.searchsorted(self.starts, np.arange(len(times)), side="right")

    def fit(self, matrix, coefficients):
        eta = np.einsum("ni,i->n", matrix, coefficients)
        for column, values in enumerate(matrix.T):
            event_score = values[self.events].sum()
            for _ in range(14):
                risk = np.exp(eta - eta.max())
                denominator = _suffix_sum(risk)[self.starts]
                usable = denominator >= np.finfo(float).tiny
                first = np.divide(_suffix_sum(risk * values)[self.starts], denominator, where=usable,
                                  out=np.zeros_like(denominator))
                second = np.divide(_suffix_sum(risk * values ** 2)[self.starts], denominator, where=usable,
                                   out=np.zeros_like(denominator))
                for index in np.flatnonzero(~usable):
                    start = self.starts[index]
                    local = np.exp(eta[start:] - eta[start:].max())
                    local /= local.sum()
                    first[index] = np.sum(local * values[start:])
                    second[index] = np.sum(local * values[start:] ** 2)
                information = np.sum(second - first ** 2)
                if not np.isfinite(information) or information <= 1e-13:
                    raise ValueError("the substantive Cox fit needs estimable coefficients")
                change = np.clip((event_score - first.sum()) / information, -1., 1.)
                coefficients[column] += change
                eta += change * values
                if abs(change) < 1e-5:
                    break
        return np.sum(eta[self.events] - np.logaddexp.accumulate(eta[::-1])[::-1][self.starts])

    def accept(self, eta, rows, proposed, log_accept):
        log_totals = np.logaddexp.accumulate(eta[::-1])[::-1][self.starts]
        accepted = np.zeros(len(rows), dtype=bool)
        for i, (row, candidate, log_threshold) in enumerate(zip(rows, proposed, log_accept, strict=True)):
            count = self.counts[row]
            change = candidate - eta[row]
            if count:
                current_share = np.exp(np.minimum(eta[row] - log_totals[:count], 0.))
                if abs(change) < 30:
                    update = np.log1p(current_share * np.expm1(change))
                else:
                    # Rebuild the affected risk sets when removing most of their mass.
                    revised = eta.copy()
                    revised[row] = candidate
                    update = np.logaddexp.accumulate(revised[::-1])[::-1][self.starts[:count]] - log_totals[:count]
                likelihood_difference = self.status[row] * change - update.sum()
            else:
                likelihood_difference = 0.
            if log_threshold < likelihood_difference:
                accepted[i] = True
                eta[row] = candidate
                if count:
                    log_totals[:count] += update
        return accepted


def impute_substantive_cox(
    time: ArrayLike,
    event: ArrayLike,
    covariates: ArrayLike,
    design: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    category_levels: Mapping[int, Sequence[float]] | None = None,
    ties: Literal["breslow", "jomo-2.7-6"] = "breslow",
    options: SubstantiveModelOptions = SubstantiveModelOptions(),
    m: int = 5,
    seed: int | None = None,
) -> SubstantiveCoxImputations:
    """Impute covariates under a right-censored Cox partial likelihood.

    Supply observed times and event codes (one for events, zero for
    censoring). ``design`` generates row-wise Cox predictors without an
    intercept. ``ties='jomo-2.7-6'`` uses the original stable sequential
    risk set within equal follow-up times. Outputs use input row order.
    """
    m = _positive_integer(m, "m")
    if not callable(design) or not isinstance(options, SubstantiveModelOptions):
        raise ValueError("design must be callable and options must be SubstantiveModelOptions")
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    if options.residual_prior_scale is not None:
        raise ValueError("residual_prior_scale applies to Gaussian substantive models")
    if ties not in ("breslow", "jomo-2.7-6"):
        raise ValueError("ties must be breslow or jomo-2.7-6")
    time, event, x = np.asarray(time), np.asarray(event), np.asarray(covariates)
    if time.ndim != 1 or not len(time) or time.dtype.kind not in "buif" or not np.isfinite(time).all() or np.any(time < 0):
        raise ValueError("time must be a nonempty vector of finite nonnegative follow-up times")
    if event.shape != time.shape or event.dtype.kind not in "buif" or not np.isin(event, (0, 1)).all() or not event.any():
        raise ValueError("event must contain a binary indicator for each time and at least one event")
    if x.ndim != 2 or len(x) != len(time) or not x.shape[1] or x.dtype.kind not in "buif" or np.isinf(x).any():
        raise ValueError("covariates must be a numeric matrix with one row per time and no infinities")
    levels = _category_levels({} if category_levels is None else category_levels, x.shape[1])
    order = np.argsort(time, kind="stable")
    time, event, x = time[order], event[order].astype(bool), x[order].astype(float)
    result = _sample_cox(time, event, x, design, levels, ties, options, m, thin, np.random.default_rng(seed))
    return SubstantiveCoxImputations(result.covariates[:, np.argsort(order)], result.coefficients,
                                    result.partial_log_likelihood)


def _sample_cox(time, event, x, design, levels, ties, options, m, thin, rng):
    n = len(x)
    complete = np.isfinite(x).all(axis=1)
    if not np.any(complete & event):
        raise ValueError("a complete-case Cox event is required for initialization")
    initial = _design_rows(design, x[complete])
    if np.linalg.matrix_rank(np.column_stack((initial, np.ones(len(initial))))) != initial.shape[1] + 1:
        raise ValueError("the complete-case Cox design needs full rank and must omit the intercept")
    sets = _RiskSets.build(time[complete], event[complete], initial, np.ones(complete.sum()), np.arange(complete.sum()))
    sequential = ties == "jomo-2.7-6"
    coefficients, *_ = _fit_likelihood([sets], initial.shape[1], "efron" if sequential else "breslow")
    risk = _CoxImputationRisk(time, event, sequential)
    responses = _AugmentedResponses(x, np.ones((n, 1)), levels, -np.inf, np.inf)
    size, values, categorical = responses.size, responses.values, responses.categorical
    if not categorical and n <= size:
        raise ValueError("continuous covariates need more rows than covariate columns")
    model = _ConstrainedResidual(size, [block.indices for block in categorical], n)
    covariance = model.initial
    scale = _prior_scale(options.covariate_prior_scale, size, "covariate_prior_scale")
    for column, known in enumerate(responses.expanded.T):
        values[~known, column] = values[known, column].mean()
    unknown = [(column, np.flatnonzero(~known)) for column, known in enumerate(responses.expanded.T) if not known.all()]
    matrix = _design_rows(design, responses.decode(values), len(coefficients))
    output = SubstantiveCoxImputations(np.empty((m, *x.shape)), np.empty((m, len(coefficients))), np.empty(m))
    identity = np.eye(size)
    for iteration in range(options.burn_in + m * thin):
        root = np.linalg.cholesky(covariance)
        location = values.mean(axis=0) + np.einsum("ij,j->i", root, rng.standard_normal(size)) / np.sqrt(n)
        precision = cho_solve((root, True), identity)
        for block in categorical:
            block.update(values, np.broadcast_to(location, values.shape), precision, rng)
        residual = values - location
        scatter = np.einsum("ni,nj->ij", residual, residual)
        if categorical:
            model.draw(covariance, scatter, rng)
        else:
            covariance = _inverse_wishart(scale + scatter, n - 1, rng)
        precision = cho_solve((np.linalg.cholesky(covariance), True), identity)
        eta = np.einsum("ni,i->n", matrix, coefficients)
        for column, rows in unknown:
            candidates = values[rows]
            delta = rng.normal(scale=np.sqrt(covariance[column, column] / 10), size=len(rows))
            score = np.einsum("ni,i->n", candidates - location, precision[:, column])
            difference = -delta * (score + .5 * delta * precision[column, column])
            candidates[:, column] += delta
            candidate_matrix = _design_rows(design, responses.decode(candidates), len(coefficients))
            proposed = np.einsum("ni,i->n", candidate_matrix, coefficients)
            accept = risk.accept(eta, rows, proposed, -rng.exponential(size=len(rows)) - difference)
            values[rows[accept], column] = candidates[accept, column]
            matrix[rows[accept]] = candidate_matrix[accept]
        likelihood = risk.fit(matrix, coefficients)
        step = iteration + 1 - options.burn_in
        if step > 0 and step % thin == 0:
            index = step // thin - 1
            output.covariates[index] = np.where(np.isnan(x), responses.decode(values), x)
            output.coefficients[index] = coefficients
            output.partial_log_likelihood[index] = likelihood
    return output
