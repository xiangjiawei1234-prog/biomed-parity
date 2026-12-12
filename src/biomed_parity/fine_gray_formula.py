"""Named Fine–Gray regression using Hist(time, status) and a reusable design."""

from dataclasses import dataclass
import re

import numpy as np
from numpy.typing import NDArray

from ._survival_formula_expression import _referenced_columns
from .fine_gray import FineGrayFit, fine_gray
from .rms_ordinal_formula import _Columns, _OrdinalDesign, _compile_design, _formula_specials
from .survival_formula import _model_terms, _numeric, _split


@dataclass(frozen=True)
class FineGrayFormulaFit:
    fit: FineGrayFit
    included: NDArray[np.intp]
    design: _OrdinalDesign

    @property
    def columns(self):
        return self.design.columns

    def predict(self, data, times=None):
        """Encode new data with the training factor levels and transformations."""
        x, _ = self.design.encode(_Columns(data))
        return self.fit.predict(x, times)


def fine_gray_formula(formula: str, data, *, cause=1, cencode=0, cengroup: str | None = None,
                      subset=None, factor_levels=None, na_action="omit", **options) -> FineGrayFormulaFit:
    """Fit Hist(time, status) ~ predictors without an intercept or delayed entry.

    The censoring group is a column name. With dot expansion it is excluded
    along with the response columns. Included indices are zero-based.
    """
    pieces = _split(formula, "~")
    match = re.fullmatch(r"Hist\s*\((.*)\)", pieces[0], re.DOTALL) if len(pieces) == 2 else None
    response = _split(match[1], ",") if match else []
    if len(response) != 2 or not all(response):
        raise ValueError("expected Hist(time, status) ~ predictors")
    if na_action not in ("omit", "raise"):
        raise ValueError("na_action must be omit or raise")
    rows = _Columns(data, subset)
    excluded = set.union(*map(_referenced_columns, response))
    if cengroup is not None:
        excluded.add(cengroup)
    terms, _ = _model_terms(pieces[1], lambda: (f"`{k}`" for k in rows.names if k not in excluded),
                            interactions=True)
    groups, offsets, cluster, mixture = _formula_specials(terms)
    if offsets or cluster is not None or mixture is not None or not groups:
        raise ValueError("provide fixed predictors without offsets or random effects")
    outcome, status = (rows.expression(name) for name in response)
    time = _numeric(outcome.data, np.ma.getmaskarray(outcome), response[0])
    censor = None if cengroup is None else rows.read(cengroup)
    levels = {} if factor_levels is None else factor_levels
    design, _ = _compile_design(groups, (), rows, levels, (), {})
    x, _ = design.encode(rows)
    missing = np.isnan(time) | np.ma.getmaskarray(status) | np.isnan(x).any(axis=1)
    if censor is not None:
        missing |= np.ma.getmaskarray(censor)
    if missing.any() and na_action == "raise":
        raise ValueError("missing formula values")
    included = rows.rows[~missing]
    if not len(included):
        raise ValueError("no complete observations")
    if missing.any():
        complete = _Columns(data, included)
        design, _ = _compile_design(groups, (), complete, levels, (), {})
        x, _ = design.encode(complete)
    fit = fine_gray(time[~missing], status.data[~missing], x, failcode=cause, cencode=cencode,
                    cengroup=None if censor is None else censor.data[~missing], **options)
    return FineGrayFormulaFit(fit, included, design)
