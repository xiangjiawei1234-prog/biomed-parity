"""Population expected mortality from stepped age and calendar-year rates."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _encode_labels


@dataclass(frozen=True)
class PopulationMortalityPrediction:
    """Expected mortality evaluated with profile as the final array axis."""

    cumulative_hazard: NDArray[np.float64]
    hazard: NDArray[np.float64]
    survival: NDArray[np.float64]


@dataclass(frozen=True)
class PopulationCohort:
    """Expected survival and risk counts, indexed by time then group."""

    times: NDArray[np.float64]
    groups: tuple
    survival: NDArray[np.float64]
    at_risk: NDArray[np.int64]
    method: str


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
        us_year_intervals: int | None = None,
    ) -> "PopulationMortality":
        """Trace profiles through a stepped age × calendar [× stratum] table.

        Table cutpoints give the lower bounds of the cells. The edge cells
        extend beyond the available grid. Age and calendar time advance at
        the same rate as follow-up, while the zero-based stratum stays fixed.
        For US life tables use days since 1970 for calendar dates and age
        in days. us_year_intervals=1 aligns to the birth year (type 4).
        Larger integers reproduce survival's legacy interpolated year axis.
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
        if us_year_intervals is not None:
            if (not isinstance(us_year_intervals, Integral) or isinstance(us_year_intervals, bool)
                    or not 1 <= us_year_intervals <= len(calendar_axis)):
                raise ValueError("us_year_intervals must be an integer from one to the calendar axis length")
            calendar, calendar_axis, table = _us_years(age, calendar, calendar_axis, table,
                                                       int(us_year_intervals))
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

    def cohort(self, times=None, *, followup=None, group=None, method=None):
        """Estimate cohort expected survival with survival::survexp conventions.

        With no follow-up limits, average individual survival (Ederer).
        With follow-up, use Hakulinen unless method="conditional" is set.
        Group columns follow sorted labels. Subjects exiting at a positive
        evaluation time contribute through that time, but not beyond it.
        """
        if method is None:
            method = "ederer" if followup is None else "hakulinen"
        if method not in ("ederer", "hakulinen", "conditional"):
            raise ValueError("method must be ederer, hakulinen or conditional")
        if (method == "ederer") != (followup is None):
            raise ValueError("supply followup for hakulinen or conditional only")
        if followup is not None:
            followup = _real_array(followup, "followup")
            if followup.shape != (len(self),) or not np.isfinite(followup).all() or np.any(followup < 0):
                raise ValueError("followup requires one finite nonnegative duration per profile")
        if times is None:
            if followup is None:
                raise ValueError("times are required without followup")
            times = np.unique(followup)
        requested = np.atleast_1d(_real_array(times, "times"))
        if (requested.ndim != 1 or not requested.size or not np.isfinite(requested).all()
                or np.any(requested < 0) or np.any(np.diff(requested) < 0)):
            raise ValueError("times must be nondecreasing, finite and nonnegative")
        if group is None:
            labels, codes = (0,), np.zeros(len(self), dtype=int)
        else:
            labels, codes = _encode_labels(group, None, len(self), "group")
        survival = np.empty((len(requested), len(labels)))
        counts = np.empty(survival.shape, dtype=np.int64)
        rows = np.argsort(codes, kind="stable")
        for g, members in enumerate(np.split(rows, np.cumsum(np.bincount(codes))[:-1])):
            paths = [self._paths[j] for j in members]
            if followup is None:
                counts[:, g] = len(members)
                total = np.zeros(len(requested))
                for path in paths:
                    total += np.exp(-path.evaluate(requested)[0])
                survival[:, g] = total / len(members)
                continue
            stop = followup[members]
            limits = np.sort(stop[stop > 0])
            counts[:, g] = len(limits) - np.searchsorted(limits, requested)
            if method == "conditional":
                survival[:, g] = _conditional_curve(paths, stop, requested)
            else:
                survival[:, g] = _hakulinen_curve(paths, stop, requested)
        return PopulationCohort(requested.copy(), labels, survival, counts, method)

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

def _hakulinen_curve(paths, stops, times):
    # The within-interval ratio telescopes between successive exit times.
    grid = np.unique(np.r_[times, stops[stops < times[-1]]])
    begin = np.zeros(len(grid))
    end = np.zeros(len(grid))
    for path, stop in zip(paths, stops, strict=True):
        if stop <= 0:
            continue
        n = np.searchsorted(grid, stop, side="right")
        values = np.exp(-path.evaluate(grid[:n])[0])
        end[:n] += values
        if n:
            begin[0] += 1.
            begin[1:n] += values[:-1]
    ratios = np.divide(end, begin, out=np.zeros_like(end), where=begin > 0)
    return np.cumprod(ratios)[np.searchsorted(grid, times)]


def _conditional_curve(paths, stops, times):
    # Integrate the mean hazard with a sweep over exits and rate changes.
    # This avoids constructing a subjects-by-exits matrix.
    events, changes = [], []
    for path, stop in zip(paths, stops, strict=True):
        if stop <= 0:
            continue
        n = np.searchsorted(path.starts, stop)
        events.append(np.r_[path.starts[:n], stop])
        changes.append(np.diff(np.r_[0., path.rates[:n], 0.]))
    if not events:
        return np.ones(len(times))
    points = np.concatenate(events)
    grid = np.unique(np.r_[times, points])
    delta = np.bincount(np.searchsorted(grid, points), weights=np.concatenate(changes), minlength=len(grid))
    rate = np.cumsum(delta)
    risk = len(stops) - np.searchsorted(np.sort(stops), grid, side="right")
    mean = np.divide(rate, risk, out=np.zeros_like(rate), where=risk > 0)
    cumulative = np.r_[0., np.cumsum(np.maximum(mean[:-1], 0.) * np.diff(grid))]
    return np.exp(-cumulative[np.searchsorted(grid, times)])

def _us_years(age, calendar, cuts, table, intervals):
    """Map birth dates to January 1 and expand legacy interpolation cells."""
    with np.errstate(over="ignore"):
        birth = calendar - age
    if np.any(age < 0) or np.any(np.abs(birth) >= 2**53):
        raise ValueError("US calendar dates and ages must be representable day counts with nonnegative age")
    year = np.floor(birth).astype("datetime64[D]").astype("datetime64[Y]")
    january = year.astype("datetime64[D]").astype(np.int64)
    aligned = age + january
    if intervals == 1:
        return aligned, cuts, table
    # survival 3.8-6's legacy stepper uses 1 + (factor - 1) * nyear
    # lower bounds. At the last bound it jumps straight to the final column.
    index = np.arange(1 + (intervals - 1) * len(cuts))
    bounds = np.rint(np.interp(index, intervals * np.arange(len(cuts)), cuts) - 1e-4)
    if np.any(np.diff(bounds) <= 0):
        raise ValueError("US year interpolation needs distinct day boundaries")
    lower, remainder = np.divmod(index[:-1], intervals)
    fraction = remainder[None, :, None] / intervals
    cells = table[:, lower] * (1 - fraction) + table[:, lower + 1] * fraction
    return aligned, bounds, np.concatenate((cells, table[:, -1:]), axis=1)
