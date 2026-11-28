"""Data-frame and formula adaptation for the right-censored G-rho tests."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .survival import SurvDiffOneSampleResult, SurvDiffResult, survdiff, survdiff_one_sample


_COLUMN = r"(?:`[^`]+`|(?:[^\W\d]|\.)[\w.]*)"
_FORMULA = re.compile(rf"\s*(?:survival::)?Surv\s*\(\s*({_COLUMN})\s*(?:,\s*({_COLUMN})\s*)?\)\s*~\s*(.+)\s*")
_COLUMN_TERM = re.compile(_COLUMN)
_SPECIAL = re.compile(r"(strata|offset)\s*\((.*)\)")
_FLAG = re.compile(r"(shortlabel|na\.group)\s*=\s*(TRUE|FALSE)")


@dataclass(frozen=True)
class SurvDiffFormulaResult:
    result: SurvDiffResult | SurvDiffOneSampleResult
    used_rows: NDArray[np.intp]
    omitted_rows: NDArray[np.intp]


@dataclass(frozen=True)
class _Stratum:
    names: tuple[str, ...]
    shortlabel: bool | None = None
    na_group: bool = False


def _split(text, separator):
    # Separators within backticks belong to column names.
    return [part.strip() for part in re.split(rf"{separator}(?=(?:[^`]*`[^`]*`)*[^`]*$)", text)]


def _column_name(term):
    if not _COLUMN_TERM.fullmatch(term):
        raise ValueError("formula terms must use column names, optionally in backticks")
    return term.strip("`")


def _parse(formula):
    match = _FORMULA.fullmatch(formula) if isinstance(formula, str) else None
    if match is None:
        raise ValueError("formula must start with Surv(time) or Surv(time, event), followed by ~")
    time, event, rhs = match.groups()
    groups, stratification, offsets = [], [], []
    for term in _split(rhs, r"\+"):
        special = _SPECIAL.fullmatch(term)
        if special is None:
            name = _column_name(term)
            if name not in groups:
                groups.append(name)
            continue
        command, arguments = special.groups()
        if command == "offset":
            offsets.append(_column_name(arguments.strip()))
            continue
        columns, flags = [], {}
        for argument in _split(arguments, ","):
            flag = _FLAG.fullmatch(argument)
            if flag is None:
                columns.append(_column_name(argument))
            else:
                key, value = flag.groups()
                if key in flags:
                    raise ValueError(f"duplicate strata option {key}")
                flags[key] = value == "TRUE"
        if not columns:
            raise ValueError("strata needs at least one column")
        stratum = _Stratum(tuple(columns), flags.get("shortlabel"), flags.get("na.group", False))
        if stratum not in stratification:
            stratification.append(stratum)
    if offsets and (len(offsets) != 1 or groups or stratification):
        raise ValueError("use one offset on its own for a one-sample test")
    if not offsets and not groups:
        raise ValueError("a comparison needs at least one group column")
    return _column_name(time), None if event is None else _column_name(event), groups, stratification, offsets


def _missing(value):
    if value is None or np.ma.is_masked(value):
        return True
    try:
        return not bool(value == value)
    except TypeError:
        return True


def _numeric(column, missing, name):
    values = np.full(len(column), np.nan)
    if any(not isinstance(value, Real) and not isinstance(value, np.bool_) for value in column[~missing]):
        raise ValueError(f"{name} must be numeric")
    values[~missing] = column[~missing].astype(float)
    return values


def _row_indices(subset, size):
    if subset is None:
        return np.arange(size)
    values = np.asarray(subset)
    if values.ndim != 1:
        raise ValueError("subset must be a one-dimensional mask or index vector")
    if values.dtype.kind == "b" and len(values) == size:
        return np.flatnonzero(values)
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= size):
        raise ValueError("subset requires a row mask or in-range zero-based indices")
    return values.astype(np.intp)


def _label(value):
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)):
        return format(value, ".15g")
    return str(value)


def _factor(values, missing, declared, na_group):
    observed = values[~missing].tolist()
    if any(not isinstance(value, (str, Real, np.bool_)) or (not isinstance(value, str) and not np.isfinite(value))
           for value in observed):
        raise ValueError("groups and strata must be strings or finite numbers")
    try:
        levels = sorted(set(observed)) if declared is None else list(declared)
    except TypeError as error:
        raise ValueError("a group or stratum column must have comparable levels") from error
    lookup = {level: i for i, level in enumerate(levels)}
    if len(lookup) != len(levels) or set(observed) - lookup.keys():
        raise ValueError("declared category levels must be unique and include the observed values")
    texts = [_label(level) for level in levels]
    if np.any(missing):
        if not na_group:
            raise ValueError("group and stratum combination still contains missing values")
        texts.append("NA")
    codes = np.array([len(levels) if absent else lookup[value] for value, absent in zip(values, missing, strict=True)])
    return texts, codes


def _combination(names, factors, shortlabel):
    labels = []
    for i, (name, (levels, _)) in enumerate(zip(names, factors, strict=True)):
        display = levels if shortlabel else [f"{name}={level}" for level in levels]
        if i and not shortlabel:
            width = max(map(len, display))
            display = [item.ljust(width) for item in display]
        labels.append(display)
    row_codes = np.column_stack([codes for _, codes in factors])
    distinct, inverse = np.unique(row_codes, axis=0, return_inverse=True)
    group_names = [", ".join(labels[i][code] for i, code in enumerate(row)) for row in distinct]
    # R factors merge combinations whose printed factor labels are equal.
    return np.asarray(group_names)[inverse], tuple(dict.fromkeys(group_names))


def survdiff_formula(
    formula: str,
    data,
    *,
    subset: ArrayLike | None = None,
    missing: str = "omit",
    levels: Mapping[str, Sequence] | None = None,
    rho: float = 0,
    timefix: bool = True,
) -> SurvDiffFormulaResult:
    """Apply the G-rho test to named columns and return row inclusion metadata.

    Accept simple group terms joined by ``+``, ``strata(...)`` and a sole
    ``offset(...)`` for one-sample tests. A group is the joint combination
    of ordinary group columns. The formula only resolves named columns.
    ``subset`` is a Boolean mask or zero-based indices. ``levels`` overrides
    category order; pandas categorical columns also supply their own order.
    """
    time, event, groups, strata, offsets = _parse(formula)
    if missing not in ("omit", "raise"):
        raise ValueError("missing must be 'omit' or 'raise'")
    if not isinstance(timefix, (bool, np.bool_)):
        raise ValueError("timefix must be a boolean")
    levels = {} if levels is None else levels
    factor_names = set(groups).union(*(s.names for s in strata))
    if not isinstance(levels, Mapping) or levels.keys() - factor_names:
        raise ValueError("levels must map group or strata column names to category orders")
    names = [time, *groups, *offsets, *(name for s in strata for name in s.names)]
    if event is not None:
        names.append(event)
    columns, absent, declared = {}, {}, dict(levels)
    for name in dict.fromkeys(names):
        try:
            column = data[name]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"data has no column {name!r}") from error
        source_categories = getattr(getattr(column, "cat", None), "categories", None)
        if source_categories is not None and name in factor_names:
            declared.setdefault(name, source_categories)
        values = np.asanyarray(column)
        if values.ndim != 1 or (columns and len(values) != len(columns[time])):
            raise ValueError("data columns must be equally sized vectors")
        absent[name] = np.fromiter((_missing(value) for value in values), dtype=bool, count=len(values))
        columns[name] = np.asarray(values)

    time_values = _numeric(columns[time], absent[time], time)
    event_values = np.ones(len(time_values))
    unusable = absent[time].copy()
    if event is not None:
        event_values = _numeric(columns[event], absent[event], event)
        if np.nanmax(event_values, initial=-np.inf) == 2:
            event_values -= 1
        unusable |= (event_values != 0) & (event_values != 1)
    required = set(groups + offsets).union(*(s.names for s in strata if not s.na_group))
    for name in required:
        unusable |= absent[name]
    selected = _row_indices(subset, len(time_values))
    valid = ~unusable[selected]
    rows, omitted = selected[valid], selected[~valid]
    if not len(rows) or (missing == "raise" and len(omitted)):
        raise ValueError("the selected formula rows contain missing values or no usable observations")
    if not np.isfinite(time_values[rows]).all():
        raise ValueError("time must be finite")

    if offsets:
        name = offsets[0]
        probabilities = _numeric(columns[name][rows], absent[name][rows], name)
        result = survdiff_one_sample(event_values[rows], probabilities, rho=rho)
    else:
        def factor(name, allow_na=False):
            return _factor(columns[name][rows], absent[name][rows], declared.get(name), allow_na)

        group, group_order = _combination(groups, [factor(name) for name in groups], False)
        parts = []
        for part in strata:
            short = part.shortlabel
            if short is None:
                short = all(name in declared or (columns[name].dtype.kind in "OU" and
                            all(isinstance(x, str) for x in columns[name][~absent[name]])) for name in part.names)
            parts.append(_combination(part.names, [factor(name, part.na_group) for name in part.names], short))
        if len(parts) > 1:
            strata_labels, strata_order = _combination(
                [""] * len(parts),
                [_factor(labels, np.zeros(len(rows), dtype=bool), order, False) for labels, order in parts], True,
            )
        elif parts:
            strata_labels, strata_order = parts[0]
        else:
            strata_labels = strata_order = None
        result = survdiff(time_values[rows], event_values[rows], group, strata=strata_labels,
                          rho=rho, timefix=timefix, group_order=group_order, strata_order=strata_order)
    return SurvDiffFormulaResult(result, rows, omitted)
