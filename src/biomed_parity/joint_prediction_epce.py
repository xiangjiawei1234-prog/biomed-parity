"""Expected predictive cross-entropy for single-event landmark predictions."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .joint_prediction_accuracy import _Landmark


@dataclass(frozen=True)
class DynamicEPCE:
    """Mean negative event-process log likelihood after the landmark."""

    landmark: float
    horizon: float
    included: NDArray[np.bool_]
    evaluation_times: NDArray[np.float64]
    n_events: int
    n_censored: int
    score: float
    loss_contributions: NDArray[np.float64]


def _aligned(values, name, included):
    array = np.asarray(values)
    if array.shape != included.shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain one real value per subject")
    return array[included].astype(float)


def dynamic_epce(
    time: ArrayLike,
    event: ArrayLike,
    log_survival: ArrayLike,
    landmark: float,
    horizon: float,
    *,
    event_hazard: ArrayLike | None = None,
    short_event_risks: ArrayLike | None = None,
    eps: float = 1e-3,
    entry: ArrayLike | None = None,
    convention: str = "standard",
) -> DynamicEPCE:
    """Score log survival and observed event densities through the horizon.

    Supply the log of conditional survival from the landmark to each subject's
    observed time, capped at the horizon. For observed events, give either the
    corresponding predictive hazard or the short-interval risk over eps time
    units conditional on survival to the observed time. The second option
    approximates the hazard in the manner of JMbayes2 tvEPCE.
    """
    if (event_hazard is None) == (short_event_risks is None):
        raise ValueError("provide exactly one of event_hazard or short_event_risks")
    data = _Landmark.prepare(time, event, landmark, horizon, entry, "model-based", convention)
    cases, _, censored = data.outcomes(data.horizon)
    log_s = _aligned(log_survival, "log_survival", data.included)
    if not np.all(log_s <= 0):
        raise ValueError("log_survival must be nonpositive within the landmark risk set")
    if event_hazard is None:
        if not isinstance(eps, Real) or not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be a positive finite time interval")
        probabilities = data.probabilities(short_event_risks, "short_event_risks", cases)[cases]
        with np.errstate(divide="ignore"):
            log_hazard = np.log(probabilities) - np.log(eps)
    else:
        hazard = _aligned(event_hazard, "event_hazard", data.included)[cases]
        if not np.isfinite(hazard).all() or np.any(hazard < 0):
            raise ValueError("event_hazard must be finite and nonnegative at observed events")
        with np.errstate(divide="ignore"):
            log_hazard = np.log(hazard)

    loss = -log_s
    loss[cases] -= log_hazard
    evaluation = np.full(len(data.included), np.nan)
    evaluation[data.included] = np.minimum(data.time, data.horizon)
    return DynamicEPCE(
        data.landmark, data.horizon, data.included, evaluation, int(cases.sum()), int(censored.sum()),
        float(np.sum(loss / len(loss))), data.expand(loss),
    )
