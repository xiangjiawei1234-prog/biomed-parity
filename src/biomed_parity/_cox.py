"""Shared partial likelihood for grouped Cox models."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class _EntryWindows:
    descending_rows: np.ndarray
    removed_offsets: np.ndarray
    first_excluded_group: np.ndarray


@dataclass
class _RiskSets:
    design: np.ndarray
    status: np.ndarray
    weights: np.ndarray
    starts: np.ndarray
    order: np.ndarray
    entry: _EntryWindows | None = None
    offset: np.ndarray | None = None

    @classmethod
    def build(cls, times, status, design, weights, indices, *, entry=None, offset=None):
        order = indices[np.argsort(-times[indices], kind="stable")]
        sorted_times = times[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_times)) + 1, len(order)]
        windows = None
        if entry is not None:
            entry = entry[order]
            by_entry = np.argsort(-entry, kind="stable")
            group_times = sorted_times[starts[:-1]]
            # The counting-process risk set is open at each row's entry.
            windows = _EntryWindows(
                by_entry, np.r_[0, np.searchsorted(-entry[by_entry], -group_times, side="right")],
                np.searchsorted(-group_times, -entry, side="left"),
            )
        return cls(design[order], status[order], weights[order], starts, order, windows,
                   None if offset is None else offset[order])

    def evaluate(self, beta, ties, *, linearize=False, event_moments=None):
        eta = np.einsum("ni,i->n", self.design, beta)
        if self.offset is not None:
            eta += self.offset
        log_risk = eta + np.log(self.weights)
        shift = log_risk.max()
        risk = np.exp(log_risk - shift)
        dimension = len(beta)
        likelihood = risk_sum = 0.0
        risk_first = np.zeros(dimension)
        risk_second = np.zeros((dimension, dimension))
        score = np.zeros(dimension)
        information = np.zeros_like(risk_second)
        if linearize:
            score_rows = np.zeros_like(self.design)
            hazard = np.zeros(len(self.starts) - 1)
            hazard_mean = np.zeros((len(hazard), dimension))
        for index, (left, right) in enumerate(zip(self.starts[:-1], self.starts[1:])):
            rows = self.design[left:right]
            row_risk = risk[left:right]
            risk_sum += row_risk.sum()
            risk_first += np.einsum("n,ni->i", row_risk, rows)
            risk_second += np.einsum("n,ni,nj->ij", row_risk, rows, rows)
            if self.entry is not None:
                start, end = self.entry.removed_offsets[index:index + 2]
                leaving = self.entry.descending_rows[start:end]
                if leaving.size:
                    leaving_risk = risk[leaving]
                    leaving_design = self.design[leaving]
                    risk_sum -= leaving_risk.sum()
                    risk_first -= np.einsum("n,ni->i", leaving_risk, leaving_design)
                    risk_second -= np.einsum("n,ni,nj->ij", leaving_risk, leaving_design, leaving_design)
            death = self.status[left:right]
            number_deaths = int(death.sum())
            if not number_deaths:
                continue
            death_weight = self.weights[left:right][death]
            death_rows = rows[death]
            death_risk = row_risk[death]
            total_weight = death_weight.sum()
            likelihood += np.dot(death_weight, eta[left:right][death])
            score += np.einsum("n,ni->i", death_weight, death_rows)

            if ties == "efron" and number_deaths > 1:
                fractions = np.arange(number_deaths) / number_deaths
                denominators = risk_sum - fractions * death_risk.sum()
                means = (
                    risk_first - fractions[:, None] * np.einsum("n,ni->i", death_risk, death_rows)
                ) / denominators[:, None]
                death_second = np.einsum("n,ni,nj->ij", death_risk, death_rows, death_rows)
                seconds = (
                    risk_second - fractions[:, None, None] * death_second
                ) / denominators[:, None, None]
            else:
                fractions = np.zeros(1)
                denominators = np.array([risk_sum])
                means = (risk_first / risk_sum)[None, :]
                seconds = (risk_second / risk_sum)[None, :, :]

            likelihood -= total_weight * (np.log(denominators).mean() + shift)
            average_mean = means.mean(axis=0)
            score -= total_weight * average_mean
            curvature = total_weight * (seconds.mean(axis=0) - np.einsum("ni,nj->ij", means, means) / len(means))
            information += curvature
            if event_moments is not None:
                event_moments(self.order[left:right][death], death_rows-average_mean, curvature)

            if linearize:
                increments = (total_weight / len(fractions)) / denominators
                hazard[index] = increments.sum()
                hazard_mean[index] = increments @ means
                event_rows = left + np.flatnonzero(death)
                # A tied death participates in only a fraction of its own risk set.
                discounted = increments * fractions
                correction = death_risk[:, None] * (
                    death_rows * discounted.sum() - discounted @ means
                )
                score_rows[event_rows] = (
                    death_weight[:, None] * (death_rows - average_mean) + correction
                )
        if not linearize:
            return likelihood, score, information

        group_hazard = np.cumsum(hazard[::-1])[::-1]
        group_mean = np.cumsum(hazard_mean[::-1], axis=0)[::-1]
        counts = np.diff(self.starts)
        row_hazard = np.repeat(group_hazard, counts)
        row_mean = np.repeat(group_mean, counts, axis=0)
        if self.entry is not None:
            excluded = self.entry.first_excluded_group
            row_hazard -= np.r_[group_hazard, 0.][excluded]
            row_mean -= np.vstack((group_mean, np.zeros(dimension)))[excluded]
        score_rows -= risk[:, None] * (self.design * row_hazard[:, None] - row_mean)
        return score_rows

    def log_likelihood_many(self, parameters, ties):
        """Evaluate partial likelihoods without scores or curvature."""
        eta = np.einsum("ni,si->ns", self.design, parameters)
        if self.offset is not None:
            eta += self.offset[:, None]
        log_risk = eta + np.log(self.weights[:, None])
        result = np.zeros(len(parameters))
        for _, deaths, denominators in self.event_log_denominators(log_risk, ties):
            total = self.weights[deaths].sum()
            result += np.einsum("i,is->s", self.weights[deaths], eta[deaths]) - total * denominators.mean(axis=0)
        return result

    def event_log_denominators(self, log_risk, ties):
        """Yield the weighted risk denominators for each event time."""
        cumulative = np.logaddexp.accumulate(log_risk, axis=0)
        if self.entry is not None:
            leaving = np.logaddexp.accumulate(log_risk[self.entry.descending_rows], axis=0)
        for index, (left, right) in enumerate(zip(self.starts[:-1], self.starts[1:])):
            deaths = np.flatnonzero(self.status[left:right]) + left
            count = len(deaths)
            if not count:
                continue
            denominator = cumulative[right - 1].copy()
            if self.entry is not None and (removed := self.entry.removed_offsets[index + 1]):
                gap = denominator - leaving[removed - 1]
                stable = gap > 1e-3
                denominator[stable] += np.log(-np.expm1(-gap[stable]))
                if not np.all(stable):
                    # A removed row may dominate the full risk total. Evaluate
                    # the active rows directly when subtraction loses precision.
                    active = self.entry.first_excluded_group[:right] > index
                    denominator[~stable] = logsumexp(log_risk[:right][np.ix_(active, ~stable)], axis=0)
            denominators = denominator[None, :]
            if ties == "efron" and count > 1:
                relative = np.exp(np.minimum(logsumexp(log_risk[deaths], axis=0) - denominator, 0.))
                fractions = np.arange(count) / count
                denominators = denominators + np.log1p(-fractions[:, None] * relative)
            yield index, deaths, denominators


def _fit_likelihood(sets, dimension, ties, *, relative_tolerance=None, penalty=None):
    def evaluate(beta):
        likelihood, score, information = sets[0].evaluate(beta, ties)
        for subset in sets[1:]:
            value, gradient, curvature = subset.evaluate(beta, ties)
            likelihood += value
            score += gradient
            information += curvature
        if penalty is not None:
            shrinkage = np.einsum("ij,j->i", penalty, beta)
            likelihood -= .5*(beta @ shrinkage)
            score -= shrinkage
            information += penalty
        return likelihood, score, information

    beta = np.zeros(dimension)
    value, gradient, information = evaluate(beta)
    null = value
    converged = False
    initial_scale = np.max(np.diag(information))
    for _ in range(50):
        try:
            direction = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Cox information matrix is singular") from exc
        if not np.isfinite(direction).all() or np.any(np.abs(beta) > 60):
            raise ValueError("the Cox fit has no stable finite solution")
        if converged or np.max(np.abs(direction)) <= (1e-9 if relative_tolerance is None else 1e-13):
            try:
                covariance = np.linalg.solve(information, np.eye(dimension))
            except np.linalg.LinAlgError as exc:
                raise ValueError("Cox information matrix is singular") from exc
            smallest = np.min(np.linalg.eigvalsh(information))
            threshold = max(1e-12 * initial_scale, 1e-11 * np.max(np.diag(information)))
            if smallest <= threshold:
                raise ValueError("Cox information matrix has insufficient rank")
            return beta, value, null, covariance
        for fraction in 2.0 ** -np.arange(30):
            candidate = beta + fraction * direction
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                next_value, next_gradient, next_information = evaluate(candidate)
            if np.isfinite(next_value) and next_value >= value - 1e-12:
                break
        else:
            raise ValueError("the Cox fit failed to improve the partial likelihood")
        if relative_tolerance is not None:
            converged = abs(next_value-value) <= relative_tolerance*abs(next_value)
        beta = candidate
        value, gradient, information = next_value, next_gradient, next_information
    raise ValueError("the Cox fit failed to converge")
