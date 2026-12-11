"""Data-frame and formula adaptation for the right-censored G-rho tests."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from numbers import Real
import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_formula_expression import (
    _COLUMN_TERM, _CONSTANTS, _categorical_expression, _column_name, _compile_expression, _evaluate_expression,
    _missing, _referenced_columns,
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
    strata_table: dict[str, int] | None = None


@dataclass(frozen=True)
class _Stratum:
    names: tuple[str, ...]
    shortlabel: bool | None = None
    na_group: bool = False


def _split(text, separators, *, keep_operators=False):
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
        elif not depth and char in separators:
            parts.append(text[start:index].strip())
            if keep_operators:
                parts.append(char)
            start = index + 1
    if depth or quote is not None:
        raise ValueError("unbalanced parentheses or quotes in survival formula")
    return [*parts, text[start:].strip()]


def _model_terms(text, all_columns, *, interactions=False):
    identifiers, variables = {}, {}

    def identity(name):
        if name not in identifiers:
            identifiers[name] = (_column_name(name) if _COLUMN_TERM.fullmatch(name)
                                 else _compile_expression(name)[2])
        return identifiers[name]

    def key(term):
        return frozenset(map(identity, term))

    def unique(terms):
        ordered = {}
        for term in terms:
            ordered.setdefault(key(term), term)
        return list(ordered.values())

    def interact(first, second):
        return unique(tuple(dict.fromkeys(left + right)) for left, right in product(first, second))

    def record(name):
        variables.setdefault(identity(name), name)
        return (name,)

    def parse(expression):
        expression = expression.strip()
        for precedence in ("+-", "*/", ":", "^"):
            tokens = _split(expression, precedence, keep_operators=True)
            if len(tokens) == 1:
                continue
            left = parse(tokens[0]) if tokens[0] else []
            for operation, right in zip(tokens[1::2], tokens[2::2], strict=True):
                if not right or (not tokens[0] and operation not in ("+", "-")):
                    raise ValueError("invalid grouping terms in survival formula")
                if operation == "^":
                    if not re.fullmatch(r"[1-9][0-9]*", right):
                        raise ValueError("a formula power must be a positive integer")
                    factors = min(len(left), int(right))
                    left = unique(tuple(dict.fromkeys(part for term in block for part in term))
                                  for degree in range(1, factors + 1) for block in combinations(left, degree))
                    continue
                other = parse(right)
                if operation == "+":
                    left = unique(left + other)
                elif operation == "-":
                    removed = {key(term) for term in other}
                    left = [term for term in left if key(term) not in removed]
                elif operation == "*":
                    left = unique(left + other + interact(left, other))
                elif operation == "/":
                    parent = tuple(dict.fromkeys(part for term in left for part in term))
                    left = unique(left + interact([parent], other)) if parent else left
                else:
                    left = interact(left, other)
            return left
        if expression.startswith("(") and expression.endswith(")"):
            return parse(expression[1:-1])
        if expression in ("0", "1"):
            return []
        if expression == ".":
            return [record(column) for column in all_columns()]
        if not expression:
            raise ValueError("invalid grouping terms in survival formula")
        return [record(expression)]

    result = parse(text)
    if interactions:
        terms = [tuple(variables[identity(part)] for part in term) for term in unique(result)]
        return sorted(terms, key=len), list(variables.values())
    if any(len(key(term)) > 1 for term in result):
        raise ValueError("survdiff requires individual group terms; compute interaction groups in a column")
    return [term[0] for term in unique(result)], list(variables.values())


def _classify_terms(terms):
    groups, stratification, offsets = [], [], []
    for term in terms:
        special = _SPECIAL.fullmatch(term)
        if special is None:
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
        stratification.append(_Stratum(tuple(columns), flags.get("shortlabel"), flags.get("na.group", False)))
    return groups, stratification, offsets


def _parse(formula, data):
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

    def remaining_columns():
        if isinstance(data, Mapping):
            names = data.keys()
        else:
            names = getattr(data, "columns", getattr(getattr(data, "dtype", None), "names", None))
        if names is None:
            raise ValueError("a dot term requires data with named columns")
        response_columns = set().union(*(_referenced_columns(term) for term in named.values()))
        return [name if _COLUMN_TERM.fullmatch(name) and name not in _CONSTANTS and name != "." else f"`{name}`"
                for name in names if isinstance(name, str) and name not in response_columns]

    included, mentioned = _model_terms(pieces[1], remaining_columns)
    groups, active_strata, _ = _classify_terms(included)
    group_columns, strata, offsets = _classify_terms(mentioned)
    if offsets and (len(offsets) != 1 or groups or active_strata):
        raise ValueError("use one offset on its own for a one-sample test")
    if not offsets and not groups:
        raise ValueError("a comparison needs at least one group column")
    if not offsets and strata and not active_strata:
        raise ValueError("survdiff has no groups to test after removing all strata terms")
    return named["time"], named.get("event"), groups, strata, offsets, group_columns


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


def _stratum_factor(part, columns, absent, declared, rows):
    short = part.shortlabel
    if short is None:
        short = all(name in declared or (columns[name].dtype.kind in "OU" and
                    all(isinstance(value, str) for value in columns[name][~absent[name]])) for name in part.names)
    # R creates the strata factor before applying subset and na.action.
    candidates = np.arange(len(columns[part.names[0]])) if part.na_group else np.flatnonzero(
        ~np.logical_or.reduce([absent[name] for name in part.names]))
    factors = []
    for name in part.names:
        order = declared.get(name)
        if order is None:
            try:
                order = sorted(set(columns[name][~absent[name]]))
            except TypeError as error:
                raise ValueError("a group or stratum column must have comparable levels") from error
        factors.append(_factor(columns[name][candidates], absent[name][candidates], order, part.na_group))
    values, levels = _combination(part.names, factors, short)
    return values[np.searchsorted(candidates, rows)], levels


def survdiff_formula(
    formula: str,
    data,
    *,
    subset: ArrayLike | str | None = None,
    missing: str = "omit",
    levels: Mapping[str, Sequence] | None = None,
    rho: float = 0,
    timefix: bool = True,
    functions: Mapping[str, Callable] | None = None,
) -> SurvDiffFormulaResult:
    """Apply the G-rho test to named columns and return row inclusion metadata.

    Accept simple group terms joined by ``+``, ``strata(...)`` and a sole
    ``offset(...)`` for one-sample tests. A group is the joint combination
    of ordinary group terms. Terms can be named columns or vector expressions.
    ``subset`` is a Boolean expression, row mask, or zero-based indices. ``levels`` overrides
    category order; pandas categorical columns also supply their own order.
    ``functions`` registers vector transformations that receive NumPy masked arrays.
    """
    time, event, groups, strata, offsets, group_columns = _parse(formula, data)
    if missing not in ("omit", "raise"):
        raise ValueError("missing must be 'omit' or 'raise'")
    if not isinstance(timefix, (bool, np.bool_)):
        raise ValueError("timefix must be a boolean")
    if functions is not None and (not isinstance(functions, Mapping)
                                  or not all(isinstance(name, str) and name and callable(function)
                                             for name, function in functions.items())):
        raise ValueError("functions must map names to callables")
    levels = {} if levels is None else levels
    expressions = [time, *groups, *group_columns, *offsets, *(name for s in strata for name in s.names)]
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
    group_columns = [names[expression] for expression in group_columns]
    strata = [_Stratum(tuple(names[expression] for expression in s.names), s.shortlabel, s.na_group) for s in strata]
    factor_names = set(group_columns).union(*(s.names for s in strata))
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
            categorical = (_categorical_expression(tree, variables, expression_column, source_order, _label, functions)
                           if name in factor_names else None)
            if categorical is None:
                values = _evaluate_expression(tree, variables, expression_column, functions)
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
    required = set(group_columns + offsets).union(*(s.names for s in strata if not s.na_group))
    for name in required:
        unusable |= absent[name]
    if isinstance(subset, str):
        tree, variables, _ = _compile_expression(subset)
        mask = _evaluate_expression(tree, variables, expression_column, functions)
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

    strata_table = None
    if offsets:
        name = offsets[0]
        probabilities = _numeric(columns[name][rows], absent[name][rows], name)
        result = survdiff_one_sample(event_values[rows], probabilities, rho=rho)
    else:
        def factor(name, allow_na=False):
            return _factor(columns[name][rows], absent[name][rows], declared.get(name), allow_na)

        group, group_order = _combination(groups, [factor(name) for name in groups], False)
        parts = [_stratum_factor(part, columns, absent, declared, rows) for part in strata]
        if len(parts) > 1:
            strata_labels, strata_order = _combination(
                [""] * len(parts),
                [_factor(labels, np.zeros(len(rows), dtype=bool), order, False) for labels, order in parts], True,
            )
        elif parts:
            strata_labels, strata_order = parts[0]
        else:
            strata_labels = strata_order = None
        if strata_order is not None:
            counts = Counter(strata_labels)
            strata_table = {stratum: counts[stratum] for stratum in strata_order}
            strata_order = tuple(stratum for stratum in strata_order if counts[stratum])
        result = survdiff(time_values[rows], event_values[rows], group, strata=strata_labels,
                          rho=rho, timefix=timefix, group_order=group_order, strata_order=strata_order)
    return SurvDiffFormulaResult(result, rows, omitted, strata_table)
