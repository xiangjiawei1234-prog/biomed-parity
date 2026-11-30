"""Data-frame and formula adaptation for the right-censored G-rho tests."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_formula_expression import (
    _COLUMN_TERM, _CONSTANTS, _categorical_expression, _column_name, _compile_expression, _evaluate_expression,
)
from .survival import SurvDiffOneSampleResult, SurvDiffResult, survdiff, survdiff_one_sample


_RESPONSE = re.compile(r"(?:survival::)?Surv\s*\((.*)\)", re.DOTALL)
_SURV_ARGUMENT = re.compile(r"(time|time2|event|type)\s*=(?!=)\s*(.+)", re.DOTALL)
_SPECIAL = re.compile(r"(strata|offset)\s*\((.*)\)", re.DOTALL)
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
    parts, start, depth, quote, escaped = [], 0, 0, None, False
    for index, char in enumerate(text):
        if quote is not None:
            if not escaped and char == quote:
                quote = None
            escaped = not escaped and char == "\\"
        elif char in "`'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced parentheses in survival formula")
        elif not depth and char == separator:
            parts.append(text[start:index].strip())
            start = index + 1
    if depth or quote is not None:
        raise ValueError("unbalanced parentheses or quotes in survival formula")
    return [*parts, text[start:].strip()]


def _parse(formula):
    pieces = _split(formula, "~") if isinstance(formula, str) else []
    match = _RESPONSE.fullmatch(pieces[0]) if len(pieces) == 2 else None
    if match is None or not pieces[1]:
        raise ValueError("formula must start with Surv(time) or Surv(time, event), followed by ~")
    response = _split(match[1], ",")
    named, positional = {}, []
    for argument in response:
        parsed = _SURV_ARGUMENT.fullmatch(argument)
        if parsed is None:
            positional.append(argument)
        elif parsed[1] in named:
            raise ValueError(f"duplicate Surv argument {parsed[1]}")
        else:
            named[parsed[1]] = parsed[2]
    if "type" in named and named.pop("type") not in ('"right"', "'right'"):
        raise ValueError("Surv formula tests require right-censored data")
    if "time2" in named and "event" not in named:
        named["event"] = named.pop("time2")
    for parameter in ("time", "event"):
        if parameter not in named and positional:
            named[parameter] = positional.pop(0)
    if positional or "time" not in named or "time2" in named or not all(named.values()):
        raise ValueError("Surv requires a time expression and an optional event expression")
    groups, stratification, offsets = [], [], []
    for term in _split(pieces[1], "+"):
        special = _SPECIAL.fullmatch(term)
        if special is None:
            if term not in groups:
                groups.append(term)
            continue
        command, arguments = special.groups()
        if command == "offset":
            offsets.append(arguments.strip())
            continue
        columns, flags = [], {}
        for argument in _split(arguments, ","):
            flag = _FLAG.fullmatch(argument)
            if flag is None:
                columns.append(argument)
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
    return named["time"], named.get("event"), groups, stratification, offsets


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
        if np.isinf(value):
            return "-Inf" if value < 0 else "Inf"
        if value == 0:
            return "0"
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
    subset: ArrayLike | str | None = None,
    missing: str = "omit",
    levels: Mapping[str, Sequence] | None = None,
    rho: float = 0,
    timefix: bool = True,
) -> SurvDiffFormulaResult:
    """Apply the G-rho test to named columns and return row inclusion metadata.

    Accept simple group terms joined by ``+``, ``strata(...)`` and a sole
    ``offset(...)`` for one-sample tests. A group is the joint combination
    of ordinary group terms. Terms can be named columns or vector expressions.
    ``subset`` is a Boolean expression, row mask, or zero-based indices. ``levels`` overrides
    category order; pandas categorical columns also supply their own order.
    """
    time, event, groups, strata, offsets = _parse(formula)
    if missing not in ("omit", "raise"):
        raise ValueError("missing must be 'omit' or 'raise'")
    if not isinstance(timefix, (bool, np.bool_)):
        raise ValueError("timefix must be a boolean")
    levels = {} if levels is None else levels
    expressions = [time, *groups, *offsets, *(name for s in strata for name in s.names)]
    if event is not None:
        expressions.append(event)
    names, compiled = {}, {}
    for expression in dict.fromkeys(expressions):
        if _COLUMN_TERM.fullmatch(expression) and expression not in _CONSTANTS:
            names[expression] = _column_name(expression)
        else:
            tree, variables, names[expression] = _compile_expression(expression)
            compiled[expression] = tree, variables
    time, event = names[time], None if event is None else names[event]
    groups = list(dict.fromkeys(names[expression] for expression in groups))
    offsets = [names[expression] for expression in offsets]
    strata = [_Stratum(tuple(names[expression] for expression in s.names), s.shortlabel, s.na_group) for s in strata]
    factor_names = set(groups).union(*(s.names for s in strata))
    if not isinstance(levels, Mapping):
        raise ValueError("levels must map group or strata column names to category orders")
    raw_columns, columns, absent, declared = {}, {}, {}, dict(levels)
    source_categories, factor_sources = {}, set()
    size = None

    def read_column(name):
        nonlocal size
        if name in raw_columns:
            return raw_columns[name]
        try:
            column = data[name]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"data has no column {name!r}") from error
        categories = getattr(getattr(column, "cat", None), "categories", None)
        if categories is not None:
            source_categories[name] = categories
            if name in factor_names:
                declared.setdefault(name, categories)
        values = np.asanyarray(column)
        if values.ndim != 1 or (size is not None and len(values) != size):
            raise ValueError("data columns must be equally sized vectors")
        size = len(values)
        missing_values = np.fromiter((_missing(value) for value in values), dtype=bool, count=size)
        raw_columns[name] = np.asarray(values), missing_values
        return raw_columns[name]

    def expression_column(name):
        values, missing_values = read_column(name)
        if values.dtype.kind == "O":
            observed = values[~missing_values]
            if all(isinstance(value, (bool, np.bool_)) for value in observed):
                values = np.where(missing_values, False, values).astype(bool)
            elif all(isinstance(value, (Real, np.bool_)) for value in observed):
                values = _numeric(values, missing_values, name)
            elif all(isinstance(value, str) for value in observed):
                values = np.where(missing_values, "", values).astype(str)
        return np.ma.array(values, mask=missing_values)

    def source_order(name):
        factor_sources.add(name)
        return levels.get(name, source_categories.get(name))

    def resolve(expression, name):
        if expression not in compiled:
            return read_column(name)
        tree, variables = compiled[expression]
        try:
            categorical = (_categorical_expression(tree, variables, expression_column, source_order, _label)
                           if name in factor_names else None)
            if categorical is None:
                values = _evaluate_expression(tree, variables, expression_column)
            else:
                values, labels = categorical
                declared.setdefault(name, labels)
        except (TypeError, OverflowError) as error:
            raise ValueError(f"incompatible values in formula expression {expression!r}") from error
        return np.atleast_1d(np.ma.getdata(values)), np.atleast_1d(np.ma.getmaskarray(values))

    for expression, name in names.items():
        columns[name], absent[name] = resolve(expression, name)
    if levels.keys() - (factor_names | factor_sources):
        raise ValueError("levels must map group or strata column names to category orders")
    if size is None or any(values.shape != (size,) for values in columns.values()):
        raise ValueError("formula expressions must produce one value per data row")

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
    if isinstance(subset, str):
        tree, variables, _ = _compile_expression(subset)
        mask = _evaluate_expression(tree, variables, expression_column)
        if mask.dtype.kind != "b" or mask.shape != (size,):
            raise ValueError("a subset expression must produce one logical value per data row")
        subset = mask.filled(False)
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
