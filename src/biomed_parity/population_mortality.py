"""Population expected mortality from stepped age and calendar-year rates."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PopulationMortalityPrediction:
    """Expected mortality evaluated with profile as the final array axis."""

    cumulative_hazard: NDArray[np.float64]
    hazard: NDArray[np.float64]
    survival: NDArray[np.float64]


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    return array.astype(float, copy=False)


def _rows(values, name):
    try:
        outer = list(values)
    except TypeError:
        outer = [values]
    shared = all(np.ndim(value) == 0 for value in outer)
    rows = [_real_array(row, name) for row in ([outer] if shared else outer)]
    if any(row.ndim != 1 or not np.isfinite(row).all() for row in rows):
        raise ValueError(f"{name} must be finite vectors")
    return rows, shared


@dataclass(frozen=True)
class _MortalityPath:
    starts: NDArray[np.float64]
    rates: NDArray[np.float64]
    accumulated: NDArray[np.float64]

    @classmethod
    def create(cls, changes, rates):
        if np.any(changes <= 0) or np.any(np.diff(changes) <= 0):
            raise ValueError("profile breakpoints must be positive and strictly increasing")
        if len(rates) != len(changes) + 1 or np.any(rates < 0):
            raise ValueError("each profile needs one nonnegative hazard per interval")
        starts = np.r_[0., changes]
        with np.errstate(over="ignore"):
            accumulated = np.r_[0., np.cumsum(np.diff(starts) * rates[:-1])]
        return cls(starts, rates.copy(), accumulated)

    def evaluate(self, times):
        period = np.searchsorted(self.starts, times, side="right") - 1
        rate = self.rates[period]
        duration = times - self.starts[period]
        with np.errstate(over="ignore"):
            additional = np.multiply(duration, rate, out=np.zeros_like(duration), where=rate != 0)
            return self.accumulated[period] + additional, rate


class PopulationMortality:
    """Known profile-specific piecewise constant population mortality hazards.

    Breakpoints are positive time changes and hazards are per follow-up unit.
    Supply one vector of breakpoints for all profiles, or one vector per
    profile. Supply one row of hazards per profile, or a vector for a single
    profile. Each row has one more hazard than breakpoint.
    """

    def __init__(self, breakpoints: ArrayLike, hazards: ArrayLike):
        changes, shared = _rows(breakpoints, "breakpoints")
        rates, _ = _rows(hazards, "hazards")
        if shared:
            changes *= len(rates)
        if len(changes) != len(rates):
            raise ValueError("profile breakpoints and hazards must have the same number of rows")
        self._paths = tuple(
            _MortalityPath.create(cuts, row) for cuts, row in zip(changes, rates, strict=True)
        )

    def __len__(self):
        return len(self._paths)

    @property
    def breakpoints(self) -> NDArray[np.float64]:
        """The sorted union of positive change times in the current profiles."""
        return np.unique(np.concatenate([path.starts[1:] for path in self._paths]))

    def subset(self, selector: ArrayLike) -> "PopulationMortality":
        """Return profiles selected by an aligned mask or zero-based indices."""
        index = np.asarray(selector)
        if index.ndim != 1 or not len(index):
            raise ValueError("selector must be a nonempty vector")
        if index.dtype.kind == "b":
            if len(index) != len(self):
                raise ValueError("selector mask must match the number of profiles")
            index = np.flatnonzero(index)
        elif index.dtype.kind not in "iu" or np.any(index < 0) or np.any(index >= len(self)):
            raise ValueError("selector indices must be integers within the population")
        if not len(index):
            raise ValueError("selector must retain at least one profile")
        selected = object.__new__(type(self))
        selected._paths = tuple(self._paths[i] for i in index)
        return selected

    @classmethod
    def from_table(
        cls,
        age_breakpoints: ArrayLike,
        calendar_breakpoints: ArrayLike,
        hazards: ArrayLike,
        age: ArrayLike,
        calendar_time: ArrayLike,
        *,
        strata: ArrayLike = 0,
    ) -> "PopulationMortality":
        """Trace profiles through a stepped age × calendar [× stratum] table.

        Table cutpoints give the lower bounds of the cells. The edge cells
        extend beyond the available grid. Age and calendar time advance at
        the same rate as follow-up, while the zero-based stratum stays fixed.
        """
        axes = []
        for values, name in ((age_breakpoints, "age_breakpoints"), (calendar_breakpoints, "calendar_breakpoints")):
            axis = _real_array(values, name)
            if (axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all()
                    or np.any(axis[1:] <= axis[:-1])):
                raise ValueError(f"{name} must be a nonempty vector of finite increasing lower bounds")
            axes.append(axis)
        age_axis, calendar_axis = axes
        table = _real_array(hazards, "hazards")
        if (table.ndim not in (2, 3) or table.shape[:2] != (len(age_axis), len(calendar_axis))
                or not table.size or not np.isfinite(table).all() or np.any(table < 0)):
            raise ValueError("hazards must be a finite nonnegative age-by-calendar table with optional strata")
        if table.ndim == 2:
            table = table[..., None]
        initial_age = _real_array(age, "age")
        initial_calendar = _real_array(calendar_time, "calendar_time")
        stratum = np.asarray(strata)
        if stratum.dtype.kind not in "iu" or np.any(stratum < 0) or np.any(stratum >= table.shape[2]):
            raise ValueError("strata must contain zero-based integer table indices")
        try:
            age, calendar, stratum = np.broadcast_arrays(initial_age, initial_calendar, stratum)
        except ValueError as error:
            raise ValueError("age, calendar_time and strata must align by profile") from error
        if (age.ndim > 1 or not age.size or not np.isfinite(age).all() or not np.isfinite(calendar).all()):
            raise ValueError("age and calendar_time must be finite scalars or profile vectors")
        all_changes, all_rates = [], []
        for a, c, s in zip(np.atleast_1d(age), np.atleast_1d(calendar), np.atleast_1d(stratum), strict=True):
            with np.errstate(over="ignore"):
                aged = age_axis[1:] - a
                dated = calendar_axis[1:] - c
            shifts = np.r_[aged, dated]
            changes = np.unique(shifts[(shifts > 0) & np.isfinite(shifts)])
            starts = np.r_[0., changes]
            i = np.searchsorted(aged, starts, side="right")
            j = np.searchsorted(dated, starts, side="right")
            rates = table[i, j, s]
            different = rates[:-1] != rates[1:]
            all_changes.append(changes[different])
            all_rates.append(rates[np.r_[True, different]])
        return cls(all_changes, all_rates)

    def evaluate(self, times: ArrayLike) -> PopulationMortalityPrediction:
        """Return expected cumulative hazard, hazard and survival at times.

        Each array has shape ``np.shape(times) + (len(self),)``. Hazards
        at change times use the interval starting there. A final zero rate
        preserves the remaining population survival at infinite follow-up.
        """
        evaluation = _real_array(times, "times")
        if np.isnan(evaluation).any() or np.any(evaluation < 0):
            raise ValueError("times must be nonnegative")
        cumulative, rate = zip(*(path.evaluate(evaluation) for path in self._paths), strict=True)
        integrated = np.stack(cumulative, axis=-1)
        return PopulationMortalityPrediction(integrated, np.stack(rate, axis=-1), np.exp(-integrated))

    def background_hazard(
        self,
        left: ArrayLike,
        right: ArrayLike,
        *,
        entry: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Build fitting backgrounds for exact, interval and censored subjects.

        Exact failures receive their population hazard, finite censoring
        intervals their conditional population death probability, and right
        censoring receives NaN. A finite interval starts at the later of
        entry and its own lower endpoint. Negative infinity denotes a left
        endpoint of zero. Scalars apply to all profiles.
        """
        aligned = []
        for values, name in ((left, "left"), (right, "right"), (0. if entry is None else entry, "entry")):
            try:
                aligned.append(np.broadcast_to(_real_array(values, name), (len(self),)))
            except ValueError as error:
                raise ValueError(f"{name} must be scalar or align with the mortality profiles") from error
        left, right, entry = aligned
        left = np.where(np.isneginf(left), 0., left)
        finite = np.isfinite(right)
        if (not np.isfinite(left).all() or not np.isfinite(entry).all() or np.isnan(right).any()
                or np.any(left < 0) or np.any(entry < 0) or np.any(right < left)
                or np.any(entry[finite] >= right[finite]) or np.any(entry[~finite] > left[~finite])):
            raise ValueError("reported outcomes and entry must be nonnegative and in chronological order")
        result = np.full(len(self), np.nan)
        for i in np.flatnonzero(finite):
            path = self._paths[i]
            stop = right[i]
            if left[i] == stop:
                result[i] = path.evaluate(stop)[1]
            else:
                start = max(left[i], entry[i])
                end = np.r_[path.starts[1:], stop]
                width = np.maximum(np.minimum(end, stop) - np.maximum(path.starts, start), 0.)
                with np.errstate(over="ignore"):
                    result[i] = -np.expm1(-np.sum(width * path.rates))
        return result
