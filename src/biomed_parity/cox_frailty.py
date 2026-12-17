"""Shared Gamma, Gaussian and Student t frailty in proportional hazards models."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy.special import gammaln, logsumexp

from ._cox import _RiskSets, _fit_likelihood
from ._survival_inputs import _encode_labels, _event_vector, _fix_near_ties, _numeric_vector


@dataclass(frozen=True)
class CoxFrailty:
    coefficients: np.ndarray
    levels: tuple
    random_effects: np.ndarray
    covariance: np.ndarray
    sampling_covariance: np.ndarray
    random_variance: np.ndarray
    effective_df: np.ndarray
    log_likelihood: float
    null_log_likelihood: float
    penalty: float
    corrected_log_likelihood: float | None
    theta: float
    family: str
    sparse: bool
    history: np.ndarray | None = None

    def predict(self, design, group=None):
        """Uncentered log relative risk, conditional on groups if provided."""
        x = np.asarray(design, float)
        if x.ndim != 2 or x.shape[1] != len(self.coefficients) or not np.isfinite(x).all():
            raise ValueError("require a finite matrix of the fitted fixed covariates")
        lp = np.einsum("ni,i->n", x, self.coefficients)
        if group is None:
            return lp
        known = dict(zip(self.levels, self.random_effects))
        if len(group) != len(x) or any(g not in known for g in group):
            raise ValueError("supply one known group per prediction row")
        return lp if self.theta == 0 else lp+np.array([known[g] for g in group])


def _correction(counts, theta):
    # Log gamma normalizers relative to the modes, using integer event counts.
    return sum(d-(d+1/theta)*np.log1p(d*theta)+np.log1p(theta*np.arange(d)).sum()
               for d in counts if d)


def _sparse_moments(sets, ids, beta, p, ties, *, reporting=False):
    """Risk moments for indicator columns without expanding the group design."""
    fixed, random = beta[:p], beta[p:]
    k = len(random)
    score = np.zeros_like(beta)
    h = np.zeros((p, p))
    cross = np.zeros((k, p))
    diagonal = np.zeros(k)
    loglik = 0.
    for risk in sets:
        group = ids[risk.order]
        x = risk.design
        eta = np.einsum("ni,i->n", x, fixed)+random[group]
        shift = eta.max()
        mass = risk.weights*np.exp(eta-shift)
        total = 0.
        first = np.zeros(p)
        second = np.zeros_like(h)
        by_group = np.zeros(k)
        group_x = np.zeros_like(cross)

        def update(rows, factor):
            nonlocal total
            weights = factor*mass[rows]
            total += weights.sum()
            first[:] += np.einsum("n,ni->i", weights, x[rows])
            second[:] += np.einsum("n,ni,nj->ij", weights, x[rows], x[rows])
            np.add.at(by_group, group[rows], weights)
            np.add.at(group_x, group[rows], weights[:, None]*x[rows])

        for i, (start, end) in enumerate(zip(risk.starts[:-1], risk.starts[1:])):
            update(slice(start, end), 1)
            if risk.entry is not None:
                a, b = risk.entry.removed_offsets[i:i+2]
                if b > a:
                    update(risk.entry.descending_rows[a:b], -1)
            failures = np.flatnonzero(risk.status[start:end])+start
            d = len(failures)
            if not d:
                continue
            observed = risk.weights[failures]
            loglik += observed @ eta[failures]
            score[:p] += np.einsum("n,ni->i", observed, x[failures])
            np.add.at(score[p:], group[failures], observed)
            steps = d if ties == "efron" else 1
            weight = observed.sum()/steps
            for j in range(steps):
                if j:
                    update(failures, -1/d)
                mu = first/total
                prob = by_group/total
                loglik -= weight*(np.log(total)+shift)
                score[:p] -= weight*mu
                score[p:] -= weight*prob
                h += weight*(second/total-np.outer(mu, mu))
                cross += weight*(group_x/total-np.outer(prob, mu))
                # survival 3.8-6 counts one sparse diagonal increment per failure,
                # even when the remaining information blocks use case weights.
                diagonal += (d/steps if reporting else weight)*prob*(1-prob)
            if steps > 1:
                update(failures, (d-1)/d)
    return loglik, score, h, cross, diagonal


def _sparse_solution(h, cross, diagonal, score):
    """Eliminate the diagonal random block before solving for fixed effects."""
    p = len(h)
    scaled = cross/diagonal[:, None]
    reduced = h-np.einsum("ki,kj->ij", scaled, cross)
    fixed_cov = np.linalg.inv(reduced)
    rhs = score[:p]-np.einsum("ki,k->i", scaled, score[p:])
    db = np.einsum("ij,j->i", fixed_cov, rhs)
    du = score[p:]/diagonal-np.einsum("ki,i->k", scaled, db)
    off = -np.einsum("ki,ij->kj", scaled, fixed_cov)
    var = 1/diagonal-np.einsum("ki,ki->k", scaled, off)
    return np.r_[db, du], fixed_cov, off, var


def _mode(sets, p, k, family, theta, ties, sparse_ids, tdf):
    def evaluate(beta, reporting=False):
        if sparse_ids is not None:
            value, score, h, cross, diagonal = _sparse_moments(sets, sparse_ids, beta, p, ties, reporting=reporting)
        else:
            value = 0.
            score = np.zeros_like(beta)
            info = np.zeros((p+k, p+k))
            for risk in sets:
                loglik, u, h = risk.evaluate(beta, ties=ties)
                value += loglik
                score += u
                info += h
        b = beta[p:]
        if family == "gamma":
            slope = np.expm1(b)/theta
            strength = np.exp(b)/theta
            penalty = (np.expm1(b)-b).sum()/theta
        elif family == "t":
            scale = theta*(tdf-2)
            square = b*b
            slope = (tdf+1)*b/(scale+square)
            strength = (tdf+1)*(scale-square)/(scale+square)**2
            constant = .5*np.log(np.pi*scale)+gammaln(tdf/2)-gammaln((tdf+1)/2)
            penalty = k*constant + .5*(tdf+1)*np.log1p(square/scale).sum()
        else:
            slope = b/theta
            strength = np.full(k, 1/theta)
            penalty = .5*(b @ b/theta + k*np.log(2*np.pi*theta))
        score[p:] -= slope
        if sparse_ids is not None:
            info = (h, cross, diagonal+strength)
        else:
            info[p:, p:] += np.diag(strength)
        return value, penalty, score, info, strength

    beta = np.zeros(p+k)
    state = evaluate(beta)
    null = state[0]
    for _ in range(60):
        value, penalty, score, info, strength = state
        if sparse_ids is None:
            step = np.linalg.solve(info, score)
        else:
            step = _sparse_solution(*info, score)[0]
        if np.max(abs(step)) < 1e-11:
            if sparse_ids is not None and any(np.any(r.weights != 1) for r in sets):
                info = evaluate(beta, reporting=True)[3]
            return beta, null, value, penalty, info, strength
        for scale in 2.**-np.arange(26):
            candidate = beta+scale*step
            b = candidate[p:]
            if family == "t":
                scale2 = theta*(tdf-2)
                total = scale2+b*b
                derivative = np.sum((scale2-b*b)/total**2)
                if derivative <= 0:
                    continue
                b -= np.sum(b/total)/derivative
            else:
                b -= logsumexp(b)-np.log(k) if family == "gamma" else b.mean()
            trial = evaluate(candidate)
            if trial[0]-trial[1] >= value-penalty-1e-11:
                state, beta = trial, candidate
                break
        else:
            break
    raise ArithmeticError("frailty fit failed to converge")


def fit_cox_frailty(time, event, design, group, *, theta=None, family="gamma", sparse=None,
                    ties="efron", entry=None, strata=None, weights=None, tolerance=None, max_steps=20,
                    df=None, criterion=None, tdf=5):
    """Fit a shared random intercept with fixed or estimated variance."""
    if family == "t":
        if not isinstance(tdf, Real) or not np.isfinite(tdf) or tdf <= 2:
            raise ValueError("t degrees of freedom must exceed two")
        if theta is None and df is None and criterion is None:
            criterion = "aic"
    if sum(v is not None for v in (theta, df, criterion)) > 1:
        raise ValueError("choose only one of theta, df or criterion")
    if criterion not in (None, "aic", "aicc"):
        raise ValueError("criterion must be aic or aicc")
    if df is not None and (not isinstance(df, Real) or not 0 < df < len(np.unique(group))):
        raise ValueError("df must be positive and less than the number of groups")
    if tolerance is None:
        tolerance = .1 if df is not None else 1e-5
    if theta is None:
        return _select_variance(time, event, design, group, family, sparse, ties, entry, strata,
                                weights, tolerance, max_steps, df, criterion, tdf)
    if not isinstance(theta, Real) or not np.isfinite(theta) or theta < 0:
        raise ValueError("theta must be a nonnegative variance")
    if family not in ("gamma", "gaussian", "t") or ties not in ("efron", "breslow"):
        raise ValueError("invalid family or tie handling")
    t = _numeric_vector(time, "time")
    e = _event_vector(event)
    n = len(t)
    x = np.asarray(design, float)
    if (x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all() or len(x) != n
            or len(e) != n or not e.any()):
        raise ValueError("require aligned design and outcomes with at least one failure")
    w = np.ones(n) if weights is None else _numeric_vector(weights, "weights")
    if len(w) != n or np.any(w <= 0):
        raise ValueError("require one positive case weight per row")
    p = x.shape[1]
    labels, ids = _encode_labels(group, None, n, "group")
    k = len(labels)
    if k < 2:
        raise ValueError("frailty needs at least two groups")
    if sparse is None:
        sparse = k > 5
    if not isinstance(sparse, (bool, np.bool_)):
        raise ValueError("sparse must be logical")
    if entry is None:
        t = _fix_near_ties(t)
    else:
        entry = _numeric_vector(entry, "entry")
        if len(entry) != n:
            raise ValueError("entry must match time")
        entry, t = np.split(_fix_near_ties(np.r_[entry, t]), 2)
        if (entry >= t).any():
            raise ValueError("entry must precede exit")
    sites, code = _encode_labels(np.zeros(n) if strata is None else strata, None, n, "strata")
    full = x if sparse or theta == 0 else np.column_stack((x, np.eye(k)[ids]))
    sets = [_RiskSets.build(t, e, full, w, np.flatnonzero(code == j), entry=entry)
            for j in range(len(sites))]
    if theta == 0:
        beta, value, null, fixed = _fit_likelihood(sets, p, ties)
        # survival reports k df in the sparse zero-variance branch, zero in the dense branch.
        dfs = np.r_[np.ones(p), k if sparse else 0]
        effects = np.zeros(k) if sparse else np.full(k, np.nan)
        return CoxFrailty(beta, labels, effects, fixed, fixed.copy(), np.zeros(k), dfs,
                          value, null, 0., value if family == "gamma" else None, theta, family, sparse)
    beta, null, value, penalty, info, strength = _mode(sets, p, k, family, theta, ties, ids if sparse else None, tdf)
    if sparse:
        _, fixed, off, random_var = _sparse_solution(*info, np.zeros(p+k))
        sampling = fixed-np.einsum("ki,k,kj->ij", off, strength, off)
        random_df = k-random_var @ strength
    else:
        if family == "gaussian":
            null -= .5*k*np.log(2*np.pi*theta)
        elif family == "t":
            null -= k*(.5*np.log(np.pi*theta*(tdf-2))+gammaln(tdf/2)-gammaln((tdf+1)/2))
        covariance = np.linalg.inv(info)
        fixed = covariance[:p, :p]
        random_var = covariance.diagonal()[p:]
        sampling = covariance - np.einsum("ik,k,jk->ij", covariance[:, p:], strength, covariance[:, p:])
        random_df = np.trace(np.linalg.solve(covariance[p:, p:], sampling[p:, p:]))
        sampling = sampling[:p, :p]
    fixed_df = sampling.diagonal()/fixed.diagonal()
    corrected = value-penalty+_correction(np.bincount(ids[e]), theta) if family == "gamma" else None
    return CoxFrailty(beta[:p], labels, beta[p:], fixed, sampling, random_var,
                      np.r_[fixed_df, random_df], value, null, penalty, corrected, theta, family, sparse)


def cox_zph_frailty(fit, time, event, design, group, *, ties="efron", entry=None, strata=None,
                     weights=None, transform="km", global_test=True):
    """Test one-column fixed terms with the shared log frailty held fixed."""
    from scipy.stats import chi2
    from .cox_zph import cox_zph

    offset = fit.predict(design, group)-fit.predict(design)
    result = cox_zph(time, event, design, ties=ties, entry=entry, strata=strata, weights=weights, transform=transform,
                     global_test=global_test, offset=offset, coefficients=fit.coefficients)
    table = result.table.copy()
    table[:len(fit.coefficients), 1] = fit.effective_df[:-1]
    if global_test:
        table[-1, 1] = fit.effective_df.sum()
    table[:, 2] = chi2.sf(table[:, 0], table[:, 1])
    return replace(result, table=table)


def _gaussian_trial(history):
    # Invert a local quadratic approximation to the variance score.
    current, residual = history[-1][:2]
    if len(history) == 1:
        return 3. if residual > 0 else 1/3
    ordered = np.array(sorted(history))
    x, y = ordered[:, 0], ordered[:, 1]
    if np.all(y > 0):
        return x[-1]*2
    if np.all(y < 0):
        return x[0]/2
    if len(history) == 2:
        return x.mean()
    center = min(max(np.searchsorted(x, current), 1), len(x)-2)
    t, r = x[center-1:center+2], y[center-1:center+2]
    if len(np.unique(r)) < 3:
        return .5*(t[0]+t[-1])
    trial = 0.
    for i in range(3):
        rest = np.arange(3) != i
        trial += t[i]*np.prod(r[rest]/(r[rest]-r[i]))
    if not t[0] <= trial <= t[2]:
        trial = (t[1]+(t[0] if trial < t[0] else t[2]))/2
    return trial


def _select_variance(time, event, design, group, family, sparse, ties, entry, strata, weights, tolerance, max_steps, df, criterion, tdf):
    from .cox_pspline import _aic_trial

    if not isinstance(max_steps, int) or max_steps < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("require positive search tolerance and iteration limit")
    history = []
    if df is not None:
        history = [(0., 0.)]
        theta = 3*df/len(time)
    else:
        theta = .1 if criterion else 1.
    halves = 0
    for _ in range(max_steps):
        fit = fit_cox_frailty(time, event, design, group, theta=theta, family=family, tdf=tdf,
                              sparse=sparse, ties=ties, entry=entry, strata=strata, weights=weights)
        value = fit.effective_df[-1]
        if df is not None:
            history.append((theta, value))
            if len(history) > 2 and abs(value-df) < tolerance:
                return replace(fit, history=np.array(history))
            theta, halves = _df_trial(history, df, halves)
        elif criterion:
            failures = int(np.sum(event))
            adjusted = (value-failures+value*(value+1)/2-1 if failures < value+2
                        else (value+1)/(1-(value+2)/failures)-1)
            ll = fit.log_likelihood
            history.append((theta, ll, value, ll-value, ll-adjusted))
            column = 4 if criterion == "aicc" else 3
            if len(history) <= 2:
                theta = 1. if len(history) == 1 else .55
            elif abs(1-history[-1][column]/history[-2][column]) < tolerance:
                return replace(fit, history=np.array(history))
            else:
                theta = _aic_trial(history, column, upper=np.inf)
        elif family == "gamma":
            if not history:
                base = fit_cox_frailty(time, event, design, group, theta=0., family=family,
                                       sparse=sparse, ties=ties, entry=entry, strata=strata, weights=weights).log_likelihood
                history.append((0., base, base))
            corrected = fit.corrected_log_likelihood
            history.append((theta, fit.log_likelihood-fit.penalty, corrected))
            if len(history) == 2:
                theta = .5 if corrected < history[0][2]+1 else 2.
            elif abs(1-corrected/history[-2][2]) < tolerance:
                return replace(fit, history=np.array(history))
            elif theta == max(row[0] for row in history) and corrected == max(row[2] for row in history):
                theta *= 2
            else:
                root_history = [(np.sqrt(t), v) for t, _, v in history]
                theta = _aic_trial(root_history, 1, upper=np.inf)**2
        else:
            square = fit.random_effects @ fit.random_effects
            trace = fit.random_variance.sum()
            residual = square/(len(fit.levels)-trace/theta)-theta
            history.append((theta, residual, square, trace))
            if len(history) >= 3 and abs(residual) < tolerance:
                return replace(fit, history=np.array(history))
            theta = _gaussian_trial(history)
    raise ArithmeticError("frailty variance search did not converge")



def _df_trial(history, target, halves):
    """Interpolate increasing frailty df on a local power curve."""
    current, value = history[-1]
    if len(history) == 2:
        return current*target/value*(1.5 if target > value else 1.), 0
    pairs = sorted(history)
    i = max(j for j, (_, y) in enumerate(pairs) if y <= target)
    if i == len(pairs)-1:
        i -= 2
    else:
        if abs(value-target) > .6*abs(history[-2][1]-target) and halves < 2:
            return (pairs[i][0]+pairs[i+1][0])/2, halves+1
        if i == len(pairs)-2 or (i and target-pairs[i][1] < pairs[i+1][1]-target):
            i -= 1
    (a, low), (b, mid), (c, high) = pairs[i:i+3]
    if not low < mid < high:
        # Heavy-tailed penalties can turn locally. Preserve an observed bracket
        # instead of fitting a power curve through a nonmonotone triple.
        brackets = [(x1, x2) for (x1, y1), (x2, y2) in zip(pairs, pairs[1:])
                    if y1 <= target <= y2 and x1 < x2]
        if not brackets:
            raise ArithmeticError("cannot bracket the target effective degrees of freedom")
        lo, hi = min(brackets, key=lambda bounds: bounds[1]-bounds[0])
        return .5*(lo+hi), 0
    power = np.log((high-low)/(mid-low))/np.log((c-a)/(b-a))
    return a+(b-a)*((target-low)/(mid-low))**(1/power), 0
