"""Formula design and missing-row handling for rms-style ordinal regression."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real
import re
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_formula_expression import (
    _COLUMN_TERM, _compile_expression, _evaluate_expression, _label, _missing, _numeric_payload, _referenced_columns,
)
from .ordinal_censoring import encode_censored_ordinal
from .ordinal_gof import OrdinalGoodnessOfFit, ordinal_gof
from .rms_ordinal import OrdinalRegressionFit, fit_ordinal
from .rms_ordinal_mixed import ClusteredOrdinalFit, fit_clustered_ordinal
from .splines import RestrictedCubicSpline, fit_restricted_cubic_spline
from .survival_formula import _model_terms, _numeric, _row_indices, _split


_TRANSFORM = re.compile(r"(asis|catg|factor|scored|pol|lsp|rcs)\s*\((.*)\)", re.DOTALL)
_SPECIAL = re.compile(r"(offset|cluster|mix_re)\s*\((.*)\)", re.DOTALL)
_CENSORED = re.compile(r"(?:rms::)?Ocens\s*\((.*)\)", re.DOTALL)
_GENERAL = re.compile(r"(?:rms::)?gTrans\s*\((.*)\)", re.DOTALL)


class _Columns:
    def __init__(self, data, subset=None):
        self.data = data
        names = data.keys() if isinstance(data, Mapping) else getattr(data, "columns", None)
        if names is None:
            names = getattr(getattr(data, "dtype", None), "names", None)
        if names is None or not len(names):
            raise ValueError("data must have named columns")
        self.names = tuple(names)
        first = np.asanyarray(data[self.names[0]])
        if first.ndim != 1:
            raise ValueError("formula columns must be equally sized vectors")
        self.total = len(first)
        self.rows = _row_indices(subset, self.total)
        self.raw = {}
        self.categories = {}
        self.bases = {}

    def basis_matrix(self, basis, source):
        key = id(basis), source
        if key not in self.bases:
            self.bases[key] = _basis_matrix(basis, self.expression(source))
        return self.bases[key]

    def read(self, name):
        if name not in self.raw:
            if name not in self.names:
                raise ValueError(f"data has no column {name!r}")
            column = self.data[name]
            category = getattr(column, "cat", column)
            self.categories[name] = (getattr(category, "categories", None), getattr(category, "ordered", False))
            array = np.asanyarray(column)
            if array.shape != (self.total,):
                raise ValueError("formula columns must be equally sized vectors")
            values = (array.filled(0) if np.ma.isMaskedArray(array) else array)[self.rows]
            mask = np.ma.getmaskarray(array)[self.rows]
            mask |= np.fromiter((_missing(value) for value in values), dtype=bool, count=len(values))
            if values.dtype.kind == "O":
                observed = values[~mask]
                if observed.size and all(isinstance(value, (bool, np.bool_)) for value in observed):
                    values = np.where(mask, False, values).astype(bool)
                elif observed.size and all(isinstance(value, (Real, np.bool_)) for value in observed):
                    values = _numeric_payload(values, mask)
            self.raw[name] = np.ma.array(values, mask=mask)
        return self.raw[name]

    def expression(self, expression):
        node, names, _ = _compile_expression(expression)
        values = _evaluate_expression(node, names, self.read)
        if values.ndim == 0:
            shape = self.rows.shape
            return np.ma.array(np.broadcast_to(values.data, shape), mask=np.broadcast_to(values.mask, shape))
        return values


def _number_terms(text):
    vector = re.fullmatch(r"c\s*\((.*)\)", text, re.DOTALL)
    pieces = _split(vector[1], ",") if vector else [text]
    try:
        result = tuple(float(piece) for piece in pieces)
    except ValueError as error:
        raise ValueError("spline knots and polynomial degrees must be numeric constants") from error
    if not np.isfinite(result).all():
        raise ValueError("spline knots and polynomial degrees must be finite")
    return result


def _source_name(expression):
    sources = _referenced_columns(expression)
    _, names, _ = _compile_expression(expression)
    return next((name.strip("`") for name in names.values() if name.strip("`") in sources), expression)


@dataclass(frozen=True)
class OrdinalBasis:
    """Custom basis with optional column labels and zero-based nonlinear columns."""

    transform: Callable[[np.ma.MaskedArray], ArrayLike]
    columns: tuple[str, ...] = ()
    nonlinear: tuple[int, ...] = ()

    def __post_init__(self):
        if not callable(self.transform):
            raise ValueError("an ordinal basis requires a callable transform")
        if isinstance(self.columns, str) or not all(isinstance(name, str) for name in self.columns):
            raise ValueError("ordinal basis column labels must be a sequence of strings")
        if not all(isinstance(index, Integral) and not isinstance(index, (bool, np.bool_)) and index >= 0
                   for index in self.nonlinear):
            raise ValueError("ordinal basis nonlinear columns must be zero-based indices")
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "nonlinear", tuple(self.nonlinear))


def _basis_matrix(basis, values):
    matrix = np.ma.asarray(basis.transform(values))
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or len(matrix) != len(values) or not matrix.shape[1] or matrix.dtype.kind not in "biuf":
        raise ValueError("gTrans must return a numeric vector or matrix aligned to the input rows")
    return matrix.astype(float).filled(np.nan)


@dataclass(frozen=True)
class _Term:
    expression: str
    columns: tuple[str, ...]
    kind: str = "numeric"
    levels: tuple = ()
    knots: tuple[float, ...] = ()
    spline: RestrictedCubicSpline | None = None
    basis: OrdinalBasis | None = None

    @property
    def nonlinear(self):
        if self.spline is not None:
            return self.spline.nonlinear_columns
        if self.basis is not None:
            return tuple(i in self.basis.nonlinear for i in range(len(self.columns)))
        nonlinear = self.kind in ("lsp", "pol", "scored")
        return tuple(nonlinear and i > 0 for i in range(len(self.columns)))

    def matrix(self, data):
        if self.basis is not None:
            matrix = data.basis_matrix(self.basis, self.expression)
            if matrix.shape[1] != len(self.columns):
                raise ValueError("gTrans returned a different number of columns than its fitted design")
            return matrix
        value = data.expression(self.expression)
        if self.kind in ("factor", "scored"):
            missing = np.ma.getmaskarray(value)
            observed = value.data[~missing]
            unknown = set(observed.tolist()).difference(self.levels)
            if unknown:
                raise ValueError(f"{self.expression} has unseen levels {sorted(map(str, unknown))}")
            indicators = observed[:, None] == self.levels[1:]
            if self.kind == "scored":
                codes = {label: float(label) for label in self.levels}
                score = np.array([codes[item] for item in observed])
                indicators = np.column_stack((score, indicators[:, 1:]))
            matrix = np.full((len(value), len(self.columns)), np.nan)
            matrix[~missing] = indicators
            return matrix
        number = _numeric(value.data, np.ma.getmaskarray(value), self.expression)
        if self.kind == "pol":
            return number[:, None] ** np.arange(1, len(self.columns) + 1)
        if self.kind == "lsp":
            return np.column_stack((number, np.maximum(number[:, None] - self.knots, 0.)))
        if self.spline is not None:
            return self.spline.transform(number)
        return number[:, None]


def _general_term(arguments, data, transforms):
    if len(arguments) != 2:
        raise ValueError("gTrans requires an input column and the name of a registered transform")
    source, key = arguments
    key = re.sub(r"^parms\s*=\s*", "", key).strip("`")
    basis = transforms.get(key)
    if basis is None:
        raise ValueError(f"gTrans has no registered transform {key!r}")
    if not isinstance(basis, OrdinalBasis):
        basis = OrdinalBasis(basis)
    name = _source_name(source)
    if not basis.columns:
        count = data.basis_matrix(basis, source).shape[1]
        columns = ("",) * count
    else:
        columns = basis.columns
    columns = tuple(label or name + "'" * i for i, label in enumerate(columns))
    if max(basis.nonlinear, default=-1) >= len(columns):
        raise ValueError("ordinal basis nonlinear index exceeds the number of columns")
    return _Term(source, columns, "gTrans", basis=basis)


def _fit_term(expression, data, factor_levels, ordered, transforms):
    if general := _GENERAL.fullmatch(expression):
        return _general_term(_split(general[1], ","), data, transforms)
    special = _TRANSFORM.fullmatch(expression)
    kind, arguments = (special[1], _split(special[2], ",")) if special else ("numeric", [expression])
    if len(arguments) != 1 and (len(arguments) != 2 or kind not in ("rcs", "pol", "lsp")):
        raise ValueError(f"invalid arguments in {expression!r}")
    source = arguments[0]
    name = _source_name(source)
    values = data.expression(source)
    direct_column = _COLUMN_TERM.fullmatch(source) is not None
    categories, source_ordered = data.categories.get(name, (None, False)) if direct_column else (None, False)
    declared = factor_levels.get(name, categories) if direct_column else None
    observed = values.compressed()
    if kind == "scored" or (kind == "numeric" and (name in ordered or source_ordered)):
        kind = "scored"
    if kind in ("catg", "factor", "scored") or (kind == "numeric" and (
        declared is not None or values.dtype.kind in "bUS" or any(isinstance(item, str) for item in observed)
    )):
        try:
            sort_key = float if kind == "scored" else None
            labels = tuple(sorted(set(observed.tolist()), key=sort_key) if declared is None else declared)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} levels must be comparable or declared") from error
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError(f"{name} needs at least two unique levels")
        if kind == "scored":
            try:
                scores = np.asarray(labels, dtype=float)
            except ValueError as error:
                raise ValueError(f"{name} needs numeric levels for scored coding") from error
            if not np.isfinite(scores).all() or np.any(np.diff(scores) <= 0):
                raise ValueError(f"{name} scored levels must be numeric and increasing")
            return _Term(source, (name, *(f"{name}={_label(label)}" for label in labels[2:])), "scored", labels)
        return _Term(source, tuple(f"{name}={_label(label)}" for label in labels[1:]), "factor", labels)
    if kind == "pol":
        order, *extra = _number_terms(arguments[1]) if len(arguments) == 2 else (2.,)
        if extra or not order.is_integer() or order < 1:
            raise ValueError("pol requires a positive integer degree")
        return _Term(source, (name, *(f"{name}^{n}" for n in range(2, int(order) + 1))), kind)
    if kind == "lsp":
        knots = _number_terms(arguments[1]) if len(arguments) == 2 else ()
        if not knots or np.any(np.diff(knots) <= 0):
            raise ValueError("lsp requires strictly increasing knots")
        return _Term(source, tuple(name + "'" * i for i in range(len(knots) + 1)), kind, knots=knots)
    if kind == "rcs":
        settings = _number_terms(arguments[1]) if len(arguments) == 2 else (5.,)
        if len(settings) == 1 and not settings[0].is_integer():
            raise ValueError("rcs requires a knot count or explicit knots")
        number = _numeric(values.data, np.ma.getmaskarray(values), source)
        spline = fit_restricted_cubic_spline(
            number, knots=settings if len(settings) > 1 else None, n_knots=int(settings[0]) if len(settings) == 1 else 5,
        )
        return _Term(source, tuple(name + "'" * i for i in range(len(spline.knots) - 1)), kind, spline=spline)
    return _Term(source, (name,))


@dataclass(frozen=True)
class _OrdinalDesign:
    terms: tuple[_Term, ...]
    products: tuple[tuple[tuple[int, int], ...], ...]
    offsets: tuple[str, ...]

    @property
    def columns(self):
        return tuple(" * ".join(self.terms[index].columns[column] for index, column in terms) for terms in self.products)

    def encode(self, rows):
        expanded = [term.matrix(rows) for term in self.terms]
        with np.errstate(over="ignore", invalid="ignore"):
            columns = [np.prod([expanded[index][:, column] for index, column in terms], axis=0)
                       for terms in self.products]
        design = np.column_stack(columns) if columns else np.empty((len(rows.rows), 0))
        offset = np.zeros(len(rows.rows))
        for expression in self.offsets:
            value = rows.expression(expression)
            offset += _numeric(value.data, np.ma.getmaskarray(value), expression)
        return design, offset


def _restricted_operands(term):
    parts = _split(term, "%")
    if len(parts) == 1:
        return None
    if len(parts) != 3 or parts[1] != "ia" or not (parts[0] and parts[2]):
        raise ValueError("%ia% needs two predictor terms")
    return parts[0], parts[2]


def _compile_design(groups, offsets, rows, factor_levels, ordered, transforms):
    main = [term[0] for term in groups if len(term) == 1 and _restricted_operands(term[0]) is None]
    index = {term: i for i, term in enumerate(main)}
    main_terms = set(main)
    encoders = [_fit_term(part, rows, factor_levels, ordered, transforms) for part in main]
    sources = {_source_name(term.expression) for term in encoders}
    blocks, categorical = [], []
    for group in groups:
        restricted = _restricted_operands(group[0]) if len(group) == 1 else None
        if restricted is None:
            if any(part not in main_terms for part in group):
                raise ValueError("each interaction must also include its constituent main effects")
            indices = tuple(sorted(index[part] for part in group))
        else:
            for operand in restricted:
                if operand not in index:
                    term = _fit_term(operand, rows, factor_levels, ordered, transforms)
                    if _source_name(term.expression) not in sources:
                        raise ValueError("each %ia% predictor must also occur as a main effect")
                    index[operand] = len(encoders)
                    encoders.append(term)
            indices = tuple(index[operand] for operand in restricted)
        widths = [range(len(encoders[i].columns)) for i in indices]
        if len(indices) == 1 and encoders[indices[0]].kind == "factor":
            categorical.append(range(len(blocks), len(blocks) + len(widths[0])))
        if restricted is None:
            columns = (tuple(reversed(order)) for order in product(*reversed(widths)))
        else:
            left, right = (encoders[i].nonlinear for i in indices)
            columns = ((i, j) for i, j in product(*widths) if not (left[i] and right[j]))
        blocks.extend(tuple(zip(indices, order, strict=True)) for order in columns)
    return _OrdinalDesign(tuple(encoders), tuple(blocks), offsets), categorical


def _formula_specials(terms):
    groups = []
    special = {"offset": [], "cluster": [], "mix_re": []}
    for term in terms:
        matches = [match for part in term if (match := _SPECIAL.fullmatch(part))]
        if not matches:
            groups.append(term)
        elif len(term) != 1:
            raise ValueError("offset, cluster and mix_re must be additive terms")
        else:
            name, expression = matches[0].groups()
            special[name].append(expression)
    if len(special["cluster"]) > 1 or len(special["mix_re"]) > 1:
        raise ValueError("a formula can contain at most one cluster and one mix_re term")
    cluster, = special["cluster"] or [None]
    mixture, = special["mix_re"] or [None]
    if mixture is not None and cluster is None:
        raise ValueError("mix_re requires a cluster term")
    return groups, tuple(special["offset"]), cluster, mixture


@dataclass(frozen=True)
class OrdinalFormulaFit:
    """Fitted regression and its reproducible model-matrix encoder."""

    fit: OrdinalRegressionFit | ClusteredOrdinalFit
    used_rows: NDArray[np.intp]
    omitted_rows: NDArray[np.intp]
    _design: _OrdinalDesign
    _mixture: str | None = None
    gof: OrdinalGoodnessOfFit | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        return self._design.columns

    def design_matrix(self, data) -> NDArray[np.float64]:
        """Transform new data using the training levels, knots and term order."""
        return self._design.encode(_Columns(data))[0]

    def _predict(self, data, prediction, latent):
        rows = _Columns(data)
        design, offset = self._design.encode(rows)
        missing = np.isnan(design).any(axis=1) | np.isnan(offset)
        extra = {}
        if self._mixture is not None:
            value = rows.expression(self._mixture)
            mixture = _numeric(value.data, np.ma.getmaskarray(value), self._mixture)
            extra["mixture"] = mixture
            missing |= np.isnan(mixture)
        if latent is not None:
            if not isinstance(self.fit, ClusteredOrdinalFit):
                raise ValueError("latent predictions require a clustered model")
            value = np.ma.asarray(latent, dtype=float).filled(np.nan)
            if value.shape not in ((), (len(design),)):
                raise ValueError("latent must be a scalar or have one value per prediction row")
            extra["latent"] = np.broadcast_to(value, (len(design),))
            missing |= np.isnan(value)
        keep = ~missing
        predicted = prediction(design[keep], offset=offset[keep], **{name: value[keep] for name, value in extra.items()})
        output = np.full((len(design), *predicted.shape[1:]), np.nan)
        output[keep] = predicted
        return output

    def predict_proba(self, data, *, latent: ArrayLike | None = None) -> NDArray[np.float64]:
        """Predict category probabilities, marginal over random effects by default."""
        return self._predict(data, self.fit.predict_proba, latent)

    def predict_exceedance(self, data, *, latent: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return one row of exceedance probabilities per observation."""
        return self._predict(data, self.fit.predict_exceedance, latent)


def fit_ordinal_formula(
    formula: str,
    data,
    *,
    subset: ArrayLike | None = None,
    na_action: Literal["omit", "raise"] = "omit",
    weights: str | ArrayLike | None = None,
    factor_levels: Mapping | None = None,
    ordered: tuple[str, ...] = (),
    y_precision: int = 7,
    compute_gof: bool = False,
    transforms: Mapping[str, OrdinalBasis | Callable] | None = None,
    **fit_options,
) -> OrdinalFormulaFit:
    """Fit an ordinal response formula, preserving training design metadata.

    Formulas use threshold intercepts, treatment or scored factors, numeric
    expressions, spline transformations, registered gTrans bases, hierarchical
    and %ia% interactions, and offsets.
    Subsets use zero-based row indices or a Boolean mask. Ocens(lower, upper)
    supplies censored outcomes, with a fitted support grid for numeric bounds.
    The cluster and mix_re terms select the clustered ordinal likelihood.
    Set compute_gof=True for threshold diagnostics on exact outcomes.
    """
    if na_action not in ("omit", "raise"):
        raise ValueError("na_action must be omit or raise")
    pieces = _split(formula, "~") if isinstance(formula, str) else []
    if len(pieces) != 2 or not all(pieces):
        raise ValueError("formula must contain an outcome and predictors separated by ~")
    response, rhs = pieces
    rows = _Columns(data, subset)
    censored = _CENSORED.fullmatch(response)
    if compute_gof and censored:
        raise ValueError("goodness of fit requires exact outcomes without Ocens")
    endpoints = _split(censored[1], ",") if censored else [response]
    if not 1 <= len(endpoints) <= 2 or not all(endpoints):
        raise ValueError("Ocens requires a lower outcome bound and an optional upper bound")
    lower = rows.expression(endpoints[0])
    upper = rows.expression(endpoints[-1]) if censored else None
    response_columns = set().union(*(_referenced_columns(endpoint) for endpoint in endpoints))
    excluded = response_columns | ({weights} if isinstance(weights, str) else set())
    terms, _ = _model_terms(
        rhs, lambda: (f"`{name}`" for name in rows.names if name not in excluded), interactions=True,
    )
    groups, offsets, cluster, mixture = _formula_specials(terms)
    if factor_levels is None:
        factor_levels = {}
    if not isinstance(factor_levels, Mapping):
        raise ValueError("factor_levels must map columns to their level orders")
    if transforms is None:
        transforms = {}
    if not isinstance(transforms, Mapping):
        raise ValueError("transforms must map names to ordinal bases")
    design, categorical = _compile_design(groups, offsets, rows, factor_levels, ordered, transforms)
    matrix, offset = design.encode(rows)
    missing = np.ma.getmaskarray(lower) | np.isnan(matrix).any(axis=1) | np.isnan(offset)
    if upper is not None:
        missing |= np.ma.getmaskarray(upper)
    if cluster is not None:
        cluster_values = rows.expression(cluster)
        missing |= np.ma.getmaskarray(cluster_values)
    if mixture is not None:
        mix_values = rows.expression(mixture)
        missing |= np.ma.getmaskarray(mix_values)
    weight = None
    if weights is not None:
        if isinstance(weights, str):
            column = rows.read(weights)
            weight = _numeric(column.data, np.ma.getmaskarray(column), weights)
        else:
            weight = np.ma.asarray(weights, dtype=float).filled(np.nan)
            if weight.shape != (rows.total,):
                raise ValueError("weights must have one value per original row")
            weight = weight[rows.rows]
        missing |= np.isnan(weight)
    if na_action == "raise" and missing.any():
        raise ValueError("formula data contains missing values")
    keep = ~missing
    outcome = lower.data[keep]
    if upper is not None:
        high = upper.data[keep]
        if fit_options.get("levels") is None and outcome.dtype.kind in "biuf" and high.dtype.kind in "biuf":
            exact = outcome == high
            right_only = exact.any() and np.all(exact | np.isposinf(high))
            if right_only and fit_options.get("censoring_convention") == "rms_8.2-1":
                # The formula interface already accounts for the open endpoint
                # when it takes the exact-plus-right-censored KM shortcut.
                fit_options["censoring_convention"] = "open"
            outcome = encode_censored_ordinal(outcome, high, precision=y_precision)
        else:
            fit_options["upper"] = high
    elif "levels" not in fit_options and len(response_columns) == 1:
        categories, _ = rows.categories[next(iter(response_columns))]
        if categories is not None:
            observed = set(outcome.tolist())
            fit_options["levels"] = [label for label in categories if label in observed]
    if fit_options.get("penalty_matrix") is None and "categorical_blocks" not in fit_options:
        fit_options["categorical_blocks"] = categorical
    options = dict(offset=offset[keep], weights=None if weight is None else weight[keep], **fit_options)
    if cluster is None:
        fit = fit_ordinal(matrix[keep], outcome, **options)
    else:
        mixed_values = None if mixture is None else _numeric(mix_values.data, np.ma.getmaskarray(mix_values), mixture)[keep]
        fit = fit_clustered_ordinal(matrix[keep], outcome, cluster_values.data[keep], mixture=mixed_values, **options)
    gof = ordinal_gof(fit, matrix[keep], outcome) if compute_gof else None
    return OrdinalFormulaFit(fit, rows.rows[keep], rows.rows[missing], design, mixture, gof)
