"""Read unstratified lifelines CoxPHFitter spline estimates without importing pandas."""

import numpy as np

from .royston_parmar_regression import RoystonParmarFit


def royston_parmar_from_lifelines(fitted, *, columns):
    """Convert a fitted, unpenalized spline Cox model to an RP hazard fit.

    Supply encoded column names in the order to use for native predictions.
    Knots are converted from follow-up to log time. A redundant terminal
    basis in lifelines 0.30.3 is removed only after checking its covariance.
    The source fit and its coefficient estimates are not modified.
    """
    if getattr(fitted, "baseline_estimation_method", None) != "spline":
        raise ValueError("expected a fitted lifelines CoxPHFitter with a spline baseline")
    if getattr(fitted, "strata", None) is not None or np.any(getattr(fitted, "penalizer", 0)):
        raise ValueError("only unstratified, unpenalized spline fits are supported")
    if isinstance(columns, str):
        raise ValueError("columns must be a sequence of encoded names")
    columns = tuple(columns)
    if len(set(columns)) != len(columns) or "Intercept" in columns:
        raise ValueError("columns must be distinct and exclude the intercept")
    source = getattr(fitted, "_model", fitted)
    knots = np.asarray(getattr(source, "knots", None), dtype=float)
    if (knots.ndim != 1 or len(knots) < 2 or not np.isfinite(knots).all()
            or knots[0] <= 0 or np.any(np.diff(knots) <= 0)):
        raise ValueError("fitted spline knots must be finite, positive and strictly increasing")
    params = fitted.params_
    names = list(params.index)
    covariance = fitted.variance_matrix_
    if list(covariance.index) != names or list(covariance.columns) != names:
        raise ValueError("covariance axes do not match the coefficient order")
    covariance = np.asarray(covariance, dtype=float)
    estimates = np.asarray(params, dtype=float)
    if (estimates.shape != (len(names),) or covariance.shape != (len(names), len(names))
            or not np.isfinite(estimates).all() or not np.isfinite(covariance).all()):
        raise ValueError("invalid spline estimates or covariance")
    required = [("beta_", "Intercept")]
    required.extend((f"phi{j}_", "Intercept") for j in range(1, len(knots)))
    required.extend(("beta_", column) for column in columns)
    extra = (f"phi{len(knots)}_", "Intercept")
    if extra in names:
        # A truncated cubic at the right boundary is identically zero.
        i = names.index(extra)
        if np.any(covariance[i] != 0) or np.any(covariance[:, i] != 0):
            raise ValueError("unexpected covariance for the redundant terminal spline basis")
        expected = [*required, extra]
    else:
        expected = required
    if len(set(names)) != len(names) or set(names) != set(expected):
        raise ValueError("encoded columns and spline parameters must match the fitted model")
    order = [names.index(key) for key in required]
    cov = covariance[np.ix_(order, order)]
    if not np.allclose(cov, cov.T, atol=1e-9, rtol=1e-8) or np.linalg.matrix_rank(cov) < len(order):
        raise ValueError("retained covariance must be symmetric and full rank")
    theta = estimates[order]
    return RoystonParmarFit(theta[:len(knots)], theta[len(knots):], {}, cov, np.log(knots),
                            "hazard", "log", float(fitted.log_likelihood_), len(fitted.durations))
