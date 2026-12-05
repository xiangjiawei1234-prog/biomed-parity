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
    def __init__(self, times, events, sequential, entry=None):
        self.events = np.flatnonzero(events)
        self.status = events
        self.event_times = times[self.events]
        self.entry = entry
        self.starts = self.events if sequential else np.searchsorted(times, self.event_times, side="left")
        self.counts = np.searchsorted(self.starts, np.arange(len(times)), side="right")
        self.first = (np.zeros(len(times), dtype=int) if entry is None
                      else np.searchsorted(self.event_times, entry, side="right"))

    def _sums(self, values):
        if self.entry is None:
            return _suffix_sum(values)[self.starts]
        # Each individual enters and leaves one contiguous range of event indices.
        size = len(self.events) + 1
        entering = np.bincount(self.first, weights=values, minlength=size)
        leaving = np.bincount(self.counts, weights=values, minlength=size)
        return np.cumsum(entering - leaving)[:-1]

    def _rows(self, event_index):
        start = self.starts[event_index]
        if self.entry is None:
            return slice(start, None)
        return start + np.flatnonzero(self.entry[start:] < self.event_times[event_index])

    def _log_totals(self, eta):
        if self.entry is None:
            return np.logaddexp.accumulate(eta[::-1])[::-1][self.starts]
        shift = eta.max()
        risk = np.exp(eta - shift)
        totals = self._sums(risk)
        usable = totals > self._roundoff(risk)
        totals[usable] = np.log(totals[usable]) + shift
        for index in np.flatnonzero(~usable):
            totals[index] = np.logaddexp.reduce(eta[self._rows(index)])
        return totals

    def _roundoff(self, risk):
        # Subtraction in the entry/exit sweep can lose small risk sets.
        return np.finfo(float).tiny if self.entry is None else 64 * np.finfo(float).eps * risk.sum()

    def fit(self, matrix, coefficients):
        eta = np.einsum("ni,i->n", matrix, coefficients)
        for column, values in enumerate(matrix.T):
            event_score = values[self.events].sum()
            for _ in range(14):
                risk = np.exp(eta - eta.max())
                denominator = self._sums(risk)
                usable = denominator >= self._roundoff(risk)
                first = np.divide(self._sums(risk * values), denominator, where=usable,
                                  out=np.zeros_like(denominator))
                second = np.divide(self._sums(risk * values ** 2), denominator, where=usable,
                                   out=np.zeros_like(denominator))
                for index in np.flatnonzero(~usable):
                    rows = self._rows(index)
                    local = np.exp(eta[rows] - eta[rows].max())
                    local /= local.sum()
                    first[index] = np.sum(local * values[rows])
                    second[index] = np.sum(local * values[rows] ** 2)
                information = np.sum(second - first ** 2)
                if not np.isfinite(information) or information <= 1e-13:
                    raise ValueError("the substantive Cox fit needs estimable coefficients")
                change = np.clip((event_score - first.sum()) / information, -1., 1.)
                coefficients[column] += change
                eta += change * values
                if abs(change) < 1e-5:
                    break
        return np.sum(eta[self.events] - self._log_totals(eta))

    def accept(self, eta, rows, proposed, log_accept):
        log_totals = self._log_totals(eta)
        accepted = np.zeros(len(rows), dtype=bool)
        for i, (row, candidate, log_threshold) in enumerate(zip(rows, proposed, log_accept, strict=True)):
            count = self.counts[row]
            first = self.first[row]
            window = slice(first, count)
            change = candidate - eta[row]
            if count > first:
                current_share = np.exp(np.minimum(eta[row] - log_totals[window], 0.))
                if abs(change) < 30:
                    update = np.log1p(current_share * np.expm1(change))
                else:
                    # Rebuild the affected risk sets when removing most of their mass.
                    revised = eta.copy()
                    revised[row] = candidate
                    update = self._log_totals(revised)[window] - log_totals[window]
                likelihood_difference = self.status[row] * change - update.sum()
            else:
                likelihood_difference = 0.
            if log_threshold < likelihood_difference:
                accepted[i] = True
                eta[row] = candidate
                if count > first:
                    log_totals[window] += update
        return accepted


def impute_substantive_cox(
    time: ArrayLike,
    event: ArrayLike,
    covariates: ArrayLike,
    design: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    category_levels: Mapping[int, Sequence[float]] | None = None,
    ties: Literal["breslow", "jomo-2.7-6"] = "breslow",
    entry: ArrayLike | None = None,
    options: SubstantiveModelOptions = SubstantiveModelOptions(),
    m: int = 5,
    seed: int | None = None,
) -> SubstantiveCoxImputations:
    """Impute covariates under a right-censored Cox partial likelihood.

    Supply observed exit times and event codes (one for events, zero for
    censoring). ``entry`` defines the open left endpoints of risk intervals
    for Breslow fits. Each participant supplies one row. ``design`` generates
    row-wise Cox predictors without an intercept. ``ties='jomo-2.7-6'`` uses
    the original stable sequential risk set within equal follow-up times.
    Outputs use input row order.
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
    if entry is not None:
        entry = np.asarray(entry)
        if (entry.shape != time.shape or entry.dtype.kind not in "uif" or not np.isfinite(entry).all()
                or np.any(entry >= time)):
            raise ValueError("entry must contain a finite start time strictly earlier than each exit time")
        if ties != "breslow":
            raise ValueError("delayed entry requires ties='breslow'")
    levels = _category_levels({} if category_levels is None else category_levels, x.shape[1])
    order = np.argsort(time, kind="stable")
    time, event, x = time[order], event[order].astype(bool), x[order].astype(float)
    entry = None if entry is None else entry[order]
    result = _sample_cox(time, event, x, design, levels, ties, options, m, thin, np.random.default_rng(seed), entry=entry)
    return SubstantiveCoxImputations(result.covariates[:, np.argsort(order)], result.coefficients,
                                    result.partial_log_likelihood)


def _sample_cox(time, event, x, design, levels, ties, options, m, thin, rng, *, entry):
    n = len(x)
    complete = np.isfinite(x).all(axis=1)
    if not np.any(complete & event):
        raise ValueError("a complete-case Cox event is required for initialization")
    initial = _design_rows(design, x[complete])
    if np.linalg.matrix_rank(np.column_stack((initial, np.ones(len(initial))))) != initial.shape[1] + 1:
        raise ValueError("the complete-case Cox design needs full rank and must omit the intercept")
    initial_entry = None if entry is None else entry[complete]
    sets = _RiskSets.build(time[complete], event[complete], initial, np.ones(complete.sum()), np.arange(complete.sum()),
                           entry=initial_entry)
    sequential = ties == "jomo-2.7-6"
    coefficients, *_ = _fit_likelihood([sets], initial.shape[1], "efron" if sequential else "breslow")
    risk = _CoxImputationRisk(time, event, sequential, entry=entry)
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
