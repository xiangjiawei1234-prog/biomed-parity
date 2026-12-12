"""Formula front end for Gaussian mixed models with covariance kernels."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from ._survival_formula_expression import _column_name, _label, _referenced_columns
from .lmekin import GaussianKernelFit, GaussianPrediction, lmekin
from .rms_ordinal_formula import _Columns, _OrdinalDesign, _compile_design, _formula_specials
from .survival_formula import _model_terms, _numeric, _split


def _additive_parts(expression):
    parts = _split(expression, "+-", keep_operators=True)
    if not parts[-1]:
        raise ValueError("incomplete model formula")
    if parts[0]:
        yield "+", parts[0]
    yield from zip(parts[1::2], parts[2::2], strict=True)


def _extract_terms(expression):
    fixed, random = [], []
    intercept = True
    for sign, part in _additive_parts(expression):
        if part in ("0", "1"):
            intercept = (part == "1") == (sign == "+")
        elif part.startswith("(") and part.endswith(")") and len(_split(part[1:-1], "|")) > 1:
            pieces = _split(part[1:-1], "|")
            if sign != "+" or len(pieces) != 2 or not all(pieces):
                raise ValueError("expected an additive (effects | group) term")
            effects, group = pieces
            path = _split(group, "/")
            if group == "1":
                random.append((effects, ()))
            else:
                names = tuple(_column_name(key) for key in path)
                if len(set(names)) != len(names):
                    raise ValueError("nested grouping columns must be distinct")
                random.extend((effects, names[:depth]) for depth in range(len(names), 0, -1))
        else:
            fixed.extend((sign, part))
    return "".join(fixed).removeprefix("+") or "1", intercept, random


@dataclass(frozen=True)
class _ModelMatrix:
    design: _OrdinalDesign
    intercept: bool
    reference: tuple[int, str, int] | None = None

    @property
    def columns(self):
        columns = self.design.columns
        if self.reference is not None:
            position, name, _ = self.reference
            return columns[:position] + (name,) + columns[position:]
        return (("(Intercept)",) if self.intercept else ()) + columns

    def encode(self, data):
        matrix, offset = self.design.encode(data)
        if self.intercept:
            matrix = np.column_stack((np.ones(len(matrix)), matrix))
        elif self.reference is not None:
            position, _, width = self.reference
            baseline = 1 - matrix[:, position:position + width].sum(axis=1)
            matrix = np.insert(matrix, position, baseline, axis=1)
        return matrix, offset


def _model_matrix(expression, intercept, rows, levels, excluded):
    terms, _ = _model_terms(expression, lambda: (f"`{key}`" for key in rows.names if key not in excluded),
                             interactions=True)
    groups, offsets, cluster, mixture = _formula_specials(terms)
    if cluster is not None or mixture is not None:
        raise ValueError("use (effects | group) for random effects")
    design, _ = _compile_design(groups, offsets, rows, levels, (), {})
    if not intercept:
        # R model.matrix expands the first factor's main effect to all levels.
        for position, product in enumerate(design.products):
            term = design.terms[product[0][0]]
            if len(product) == 1 and term.kind == "factor":
                name = term.columns[0].split("=")[0] + "=" + _label(term.levels[0])
                return _ModelMatrix(design, False, (position, name, len(term.columns)))
    return _ModelMatrix(design, intercept)


def _group_labels(rows, group):
    columns = [rows.read(key) for key in group]
    labels = np.empty(len(rows.rows), dtype=object)
    missing = np.zeros(len(labels), dtype=bool)
    for column in columns:
        missing |= np.ma.getmaskarray(column)
    if group:
        labels[:] = list(zip(*(column.data for column in columns), strict=True))
    else:
        labels.fill(())
    return labels, missing


def _group_order(group, observed, rows, levels):
    ranks = []
    for i, key in enumerate(group):
        values = {item[i] for item in observed}
        order = levels.get(key, rows.categories.get(key, (None, False))[0])
        ordered = sorted(values) if order is None else [v for v in order if v in values]
        if len(ordered) != len(values) or set(ordered) != values:
            raise ValueError("group levels must uniquely cover the observed labels")
        ranks.append({value: index for index, value in enumerate(ordered)})
    return tuple(sorted(observed, key=lambda item: tuple(rank[value] for rank, value in zip(ranks, item))))


@dataclass(frozen=True)
class _RandomTerm:
    matrix: _ModelMatrix
    group: tuple[str, ...]
    levels: tuple

    @property
    def columns(self):
        if not self.group:
            return self.matrix.columns
        group = "/".join(self.group)
        return tuple(f"{name} | {group}={'/'.join(map(str, label))}"
                     for name in self.matrix.columns for label in self.levels)

    def encode(self, values, labels):
        if not self.group:
            return sparse.csr_matrix(values)
        lookup = {label: i for i, label in enumerate(self.levels)}
        try:
            codes = np.array([lookup[label] for label in labels], dtype=np.intp)
        except KeyError as error:
            raise ValueError(f"{self.group} contains an unknown group") from error
        rows, columns = np.nonzero(values)
        indices = columns * len(lookup) + codes[rows]
        return sparse.csr_matrix((values[rows, columns], (rows, indices)),
                                 shape=(len(values), values.shape[1] * len(lookup)))


@dataclass(frozen=True)
class GaussianFormulaFit:
    """Fitted model and saved fixed and grouped random design encoders."""

    fit: GaussianKernelFit
    used_rows: NDArray[np.intp]
    omitted_rows: NDArray[np.intp]
    _fixed: _ModelMatrix
    _random: tuple[_RandomTerm, ...]

    @property
    def columns(self):
        return self._fixed.columns

    @property
    def random_columns(self):
        return tuple(name for term in self._random for name in term.columns)

    def predict(self, data, *, conditional=True, **options) -> GaussianPrediction:
        """Predict from saved levels and contrasts, optionally using fitted random effects."""
        rows = _Columns(data)
        fixed, offset = self._fixed.encode(rows)
        random = None
        if conditional:
            blocks = []
            for term in self._random:
                values, _ = term.matrix.encode(rows)
                labels, missing = _group_labels(rows, term.group)
                if missing.any():
                    raise ValueError("group labels must be present for conditional prediction")
                blocks.append(term.encode(values, labels))
            random = sparse.hstack(blocks, format="csr")
        return self.fit.predict(fixed, random, offset=offset, **options)


def lmekin_formula(formula: str, data, covariance_kernels=None, *, subset=None, weights=None,
                   factor_levels: Mapping | None = None, na_action: Literal["omit", "raise"] = "omit",
                   method="ML", kernel_ratios=None, small_sample=False) -> GaussianFormulaFit:
    """Fit named fixed terms and (effects | group) blocks in formula order.

    Each random block orders effects first and group levels second. Supplied
    kernels span the entire concatenated design. The default gives each
    random coefficient type its own independent variance across groups.
    """
    if na_action not in ("omit", "raise"):
        raise ValueError("na_action must be omit or raise")
    pieces = _split(formula, "~")
    if len(pieces) != 2 or not all(pieces):
        raise ValueError("expected a response and predictors separated by ~")
    response, rhs = pieces
    fixed_terms, intercept, random_parts = _extract_terms(rhs)
    if not random_parts:
        raise ValueError("at least one (effects | group) term is required")
    rows = _Columns(data, subset)
    levels = {} if factor_levels is None else factor_levels
    outcome = rows.expression(response)
    y = _numeric(outcome.data, np.ma.getmaskarray(outcome), response)
    excluded = _referenced_columns(response)
    if isinstance(weights, str):
        excluded.add(weights)
    for _, group in random_parts:
        excluded.update(group)
    fixed = _model_matrix(fixed_terms, intercept, rows, levels, excluded)
    x, offset = fixed.encode(rows)
    missing = np.isnan(y) | np.isnan(x).any(axis=1) | np.isnan(offset)
    if weights is not None:
        if isinstance(weights, str):
            raw = rows.read(weights)
            weights = _numeric(raw.data, np.ma.getmaskarray(raw), weights)
        else:
            weights = np.ma.asarray(weights, dtype=float).filled(np.nan)
            if weights.shape != (rows.total,):
                raise ValueError("weights must have one value per original row")
            weights = weights[rows.rows]
        missing |= np.isnan(weights)
    terms = []
    for effects, group in random_parts:
        expression, include, nested = _extract_terms(effects)
        if nested:
            raise ValueError("nested random specifications are unsupported")
        matrix = _model_matrix(expression, include and bool(group), rows, levels, excluded)
        if matrix.design.offsets or not matrix.columns:
            raise ValueError("a random term needs design columns and cannot contain an offset")
        values, _ = matrix.encode(rows)
        labels, absent = _group_labels(rows, group)
        missing |= np.isnan(values).any(axis=1) | absent
        terms.append((matrix, group, values, labels))
    if missing.all() or (missing.any() and na_action == "raise"):
        raise ValueError("formula data contains missing values or no complete rows")
    keep = ~missing
    random_terms, blocks, sizes = [], [], []
    for matrix, group, values, labels in terms:
        observed = set(labels[keep].tolist())
        labels_order = _group_order(group, observed, rows, levels)
        term = _RandomTerm(matrix, group, labels_order)
        blocks.append(term.encode(values[keep], labels[keep]))
        random_terms.append(term)
        sizes.extend([len(labels_order)] * len(matrix.columns) if group else [len(matrix.columns)])
    z = sparse.hstack(blocks, format="csr")
    if covariance_kernels is None:
        boundaries = np.cumsum([0, *sizes])
        covariance_kernels = []
        for start, stop in zip(boundaries, boundaries[1:]):
            indices = np.arange(start, stop)
            covariance_kernels.append(sparse.csr_matrix((np.ones(len(indices)), (indices, indices)),
                                                        shape=(z.shape[1], z.shape[1])))
    fit = lmekin(y[keep], x[keep], z, covariance_kernels, offset=offset[keep], method=method,
                 weights=None if weights is None else weights[keep], kernel_ratios=kernel_ratios,
                 small_sample=small_sample)
    return GaussianFormulaFit(fit, rows.rows[keep], rows.rows[missing], fixed, tuple(random_terms))
