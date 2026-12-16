"""Category-free NRI and IDI for paired binary risk predictions."""

from numbers import Real
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri


class Improvement(NamedTuple):
    n: int
    events: int
    non_events: int
    up_event: float
    up_non_event: float
    down_event: float
    down_non_event: float
    nri: float
    se_nri: float
    z_nri: float
    nri_event: float
    se_nri_event: float
    z_nri_event: float
    nri_non_event: float
    se_nri_non_event: float
    z_nri_non_event: float
    improve_sensitivity: float
    improve_specificity: float
    idi: float
    se_idi: float
    z_idi: float

    def summary(self, level=.95):
        """Overall, event and non-event NRI, then IDI. Columns are estimate, SE, Z, P, lower, upper."""
        if not isinstance(level, Real) or not 0 < level < 1:
            raise ValueError("level must be between zero and one")
        est, se, z = np.array([self[7:10], self[10:13], self[13:16], self[18:21]]).T
        width = -ndtri((1-level)/2)*se
        return np.column_stack((est, se, z, 2*ndtr(-np.abs(z)), est-width, est+width))


def _component(change):
    n = len(change)
    up = np.count_nonzero(change > 0)
    down = np.count_nonzero(change < 0)
    # Variance of a signed trinomial mean, with exact cancellation for constant signs.
    v = ((up+down)*n-(up-down)**2)/n**3
    mean = float(np.mean(change, dtype=np.longdouble))
    v_mean = float(np.var(change, dtype=np.longdouble, ddof=1)/n) if n > 1 else np.nan
    return up/n, down/n, up/n-down/n, v, mean, v_mean


def _statistic(value, variance):
    se = np.sqrt(variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        return value, se, value/se


def improve_prob(old, new, outcome):
    """Compare two sets of event probabilities on their common complete observations."""
    arrays = [np.asarray(v, dtype=float) for v in (old, new, outcome)]
    if any(v.ndim != 1 or v.shape != arrays[0].shape for v in arrays):
        raise ValueError("inputs must be aligned vectors")
    keep = ~np.isnan(arrays).any(axis=0)
    old, new, y = (v[keep] for v in arrays)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("both binary outcome classes must be present")
    if np.any((old < 0) | (old > 1) | (new < 0) | (new > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    change = new-old
    event = y == 1
    up, down, gain, v, sensitivity, vs = _component(change[event])
    up0, down0, loss, v0, decrease, vd = _component(change[~event])
    return Improvement(len(y), int(event.sum()), int((~event).sum()), up, up0, down, down0,
                       *_statistic(gain-loss, v+v0), *_statistic(gain, v), *_statistic(-loss, v0),
                       sensitivity, -decrease, *_statistic(sensitivity-decrease, vs+vd))
