"""Bandwidth selection for Gaussian-kernel density estimates."""

from math import copysign, pi, sqrt
from numbers import Integral, Real
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar


def _pair_counts(scores, n_bins):
    low, high = float(scores.min()), float(scores.max())
    width = (high - low) * 1.01 / n_bins
    if not np.isfinite(width) or width <= 0:
        raise ValueError("bandwidth selection requires a nonconstant sample of finite range")
    with np.errstate(over="ignore", invalid="ignore"):
        relative = scores / width
    if scores.size > n_bins / 2:
        # Count occupancy differences on the signed, zero-anchored bin grid.
        if not np.isfinite(relative).all():
            raise ValueError("sample bin locations exceed the supported numerical range")
        grid = np.trunc(relative)
        grid -= grid.min()
        used = grid < n_bins
        occupancy = np.bincount(grid[used].astype(np.intp), minlength=n_bins).astype(float)
        counts = np.correlate(occupancy, occupancy, mode="full")[n_bins - 1:]
        counts[0] = (counts[0] - occupancy.sum()) / 2
    else:
        # A very large location offset can overflow R's small-sample bin indices.
        int_limits = np.iinfo(np.int32)
        if relative.min() < int_limits.min or relative.max() > int_limits.max:
            relative = (scores - low) / width
        grid = np.trunc(relative).astype(np.int64)
        counts = np.zeros(n_bins)
        for i, current in enumerate(grid[1:], start=1):
            distances = np.abs(grid[:i] - current)
            np.add.at(counts, distances[distances < n_bins], 1)
    return width, counts


def _objective_terms(width, counts, sample_size):
    # Skip bins with no pairs, and ignore Gaussian terms beyond the
    # same numerical cutoff used for finite binned objectives in stats.
    present = np.flatnonzero(counts)
    distances = width * present
    pair_weights = counts[present]

    def terms(h, kind):
        within = distances < sqrt(1000.) * h
        z = np.square(distances[within] / h)
        if kind == "ucv":
            curve = np.exp(-z / 4) - sqrt(8.) * np.exp(-z / 2)
        elif kind == "bcv":
            curve = (z * (z - 12) + 12) * np.exp(-z / 4)
        elif kind == "phi4":
            curve = (z * (z - 6) + 3) * np.exp(-z / 2)
        else:
            curve = (((z - 15) * z + 45) * z - 15) * np.exp(-z / 2)
        weighted = float(np.sum(curve * pair_weights[within]))
        n = sample_size
        if kind == "ucv":
            return (0.5 + weighted / n) / (n * h * sqrt(pi))
        if kind == "bcv":
            return (1 + weighted / (32 * n)) / (2 * n * h * sqrt(pi))
        order, diagonal = (5, 3) if kind == "phi4" else (7, -15)
        return (2 * weighted + n * diagonal) / (n * (n - 1) * h**order * sqrt(2 * pi))

    return terms


def _bracketed_root(function, lower, upper, f_lower, f_upper, tolerance):
    if f_lower == 0:
        return lower
    current, current_value = upper, f_upper
    other, other_value = lower, f_lower
    previous, previous_value = lower, f_lower
    for _ in range(1001):
        previous_distance = abs(current - previous)
        if abs(other_value) < abs(current_value):
            previous, previous_value = current, current_value
            current, current_value, other, other_value = other, other_value, current, current_value
        resolution = tolerance / 2 + 2 * np.finfo(float).eps * abs(current)
        half = (other - current) / 2
        if current_value == 0 or abs(half) <= resolution:
            return current
        step = half
        if previous_distance >= resolution and abs(previous_value) > abs(current_value):
            if previous == other:
                interpolation = (previous - current) * current_value / (current_value - previous_value)
            elif previous_value != other_value:
                # Inverse quadratic interpolation centered at the best point.
                prior = current_value / (current_value - previous_value)
                opposite = current_value / (current_value - other_value)
                interpolation = (
                    (previous - current) * prior * other_value
                    - (other - current) * opposite * previous_value
                ) / (other_value - previous_value)
            else:
                interpolation = half
            limit = min(1.5 * abs(half) - resolution / 2, previous_distance / 2)
            if np.signbit(interpolation) == np.signbit(half) and abs(interpolation) < limit:
                step = interpolation
        previous, previous_value = current, current_value
        current += copysign(max(abs(step), resolution), step)
        current_value = function(current)
        if np.signbit(current_value) == np.signbit(other_value):
            other, other_value = previous, previous_value
    raise ValueError("Sheather–Jones equation did not converge")


def _sj_bandwidth(terms, n, method, *, lower=None, upper=None, tolerance=None, expand=False):
    td = -terms(1.23 * n**(-1 / 9), "phi6")
    if not np.isfinite(td) or td <= 0:
        raise ValueError("sample is too sparse for the Sheather–Jones sixth-derivative pilot")
    constant = 1 / (2 * sqrt(pi) * n)
    if method == "sj-dpi":
        pilot = (2.394 / (n * td))**(1 / 7)
        fourth = terms(pilot, "phi4")
        if not np.isfinite(fourth) or fourth <= 0:
            raise ValueError("sample is too sparse for the Sheather–Jones fourth-derivative pilot")
        return (constant / fourth)**0.2

    fourth = terms(1.24 * n**(-1 / 7), "phi4")
    if not np.isfinite(fourth) or fourth <= 0:
        raise ValueError("sample is too sparse for the Sheather–Jones fourth-derivative pilot")
    pilot_scale = 1.357 * (fourth / td)**(1 / 7)

    def equation(h):
        phi = terms(pilot_scale * h**(5 / 7), "phi4")
        if not np.isfinite(phi) or phi <= 0:
            raise ValueError("Sheather–Jones equation has no positive fourth-derivative estimate")
        return (constant / phi)**0.2 - h

    for step in range(100):
        f_lower, f_upper = equation(lower), equation(upper)
        if f_lower == 0 or f_upper == 0 or np.signbit(f_lower) != np.signbit(f_upper):
            tol = 0.1 * lower if tolerance is None else tolerance
            return _bracketed_root(equation, lower, upper, f_lower, f_upper, tol)
        if not expand or step == 99:
            break
        if step % 2 == 0:
            upper *= 1.2
        else:
            lower /= 1.2
    raise ValueError("Sheather–Jones equation has no solution in the bandwidth interval")


def select_density_bandwidth(
    scores: ArrayLike,
    method: str = "SJ",
    *,
    n_bins: int = 1000,
    lower: float | None = None,
    upper: float | None = None,
    tolerance: float | None = None,
) -> float:
    """Select a bandwidth by UCV, BCV, or the Sheather–Jones STE/DPI rule.

    Stats-style selector names are case-insensitive. SJ aliases SJ-ste.
    Search endpoints and tolerance use score units. The direct plug-in rule
    uses the bin count and has no numerical search.
    """
    values = np.asarray(scores)
    if values.ndim != 1 or values.size < 2 or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("bandwidth selection needs at least two finite real scores")
    if not isinstance(method, str) or method.lower() not in ("ucv", "bcv", "sj", "sj-ste", "sj-dpi"):
        raise ValueError("bw selector must be 'ucv', 'bcv', 'SJ', 'SJ-ste', or 'SJ-dpi'")
    if not isinstance(n_bins, Integral) or isinstance(n_bins, (bool, np.bool_)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    method = method.lower()
    scores = values.astype(float, copy=False)
    n = scores.size
    if method != "sj-dpi":
        for parameter, value in (("lower", lower), ("upper", upper), ("tolerance", tolerance)):
            if value is None:
                continue
            allow_zero = parameter == "lower" and not method.startswith("sj") and tolerance is not None
            if not isinstance(value, Real) or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
                raise ValueError(f"{parameter} must be finite and positive")
    width, counts = _pair_counts(scores, n_bins)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scale = float((scores - scores[0]).std(ddof=1))
        if method.startswith("sj"):
            ranks = (n - 1) * np.array([0.25, 0.75])
            low = ranks.astype(np.intp)
            fraction = ranks - low
            ordered = np.sort(scores)
            quartiles = (1 - fraction) * ordered[low] + fraction * ordered[np.ceil(ranks).astype(np.intp)]
            scale = min(scale, float(quartiles[1] - quartiles[0]) / 1.349)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("bandwidth selection has no positive finite pilot scale")

    # Work in pilot-scale units to avoid powers of a small or large bandwidth.
    terms = _objective_terms(width / scale, counts, n)
    if method == "sj-dpi":
        return _sj_bandwidth(terms, n, method) * scale
    hmax = 1.144 * n**-0.2
    default_endpoint = lower is None or upper is None
    lower = 0.1 * hmax if lower is None else float(lower) / scale
    upper = hmax if upper is None else float(upper) / scale
    tolerance = None if tolerance is None else float(tolerance) / scale
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 <= lower < upper):
        raise ValueError("lower bandwidth must be below upper bandwidth")
    if tolerance is not None and not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("search tolerance is outside the supported numerical range")
    if method.startswith("sj"):
        chosen = _sj_bandwidth(terms, n, method, lower=lower, upper=upper, tolerance=tolerance,
                               expand=default_endpoint)
    else:
        tolerance = 0.1 * lower if tolerance is None else tolerance
        opt = minimize_scalar(lambda h: terms(h, method), bounds=(lower, upper), method="bounded",
                              options={"xatol": tolerance})
        if not opt.success or not np.isfinite(opt.fun):
            raise ValueError("cross-validation bandwidth minimization did not converge")
        chosen = float(opt.x)
        if chosen < lower + tolerance or chosen > upper - tolerance:
            warn("bandwidth minimum occurred at one end of the range", RuntimeWarning, stacklevel=2)
    return chosen * scale
