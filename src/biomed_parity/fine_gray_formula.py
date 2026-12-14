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
    varying: _OrdinalDesign
    censoring_design: _OrdinalDesign | None = None

    @property
    def columns(self):
        return self.design.columns + tuple(f"cov2({name})" for name in self.varying.columns)

    def _new_design(self, data):
        rows = _Columns(data)
        x, _ = self.design.encode(rows)
        z, _ = self.varying.encode(rows)
        return x if x.shape[1] else None, z if z.shape[1] else None

    def predict(self, data, times=None):
        """Encode new data with the training factor levels and transformations."""
        x, z = self._new_design(data)
        return self.fit.predict(x, times, cov2=z)

    def predict_se(self, data, times=None):
        """Pointwise standard errors for profiles in the fitted design."""
        x, z = self._new_design(data)
        return self.fit.predict_se(x, times, cov2=z)


def fine_gray_formula(formula: str, data, *, cause=1, cencode=0, cengroup: str | None = None,
                      censoring_formula: str | None = None, subset=None, factor_levels=None, na_action="omit", tf=None, **options) -> FineGrayFormulaFit:
    """Fit Hist(time, status) ~ predictors without an intercept or delayed entry.

    The censoring group is a column name. With dot expansion it is excluded
    along with the response columns. Included indices are zero-based.
    A separate censoring_formula such as "~ age + sex" fits Cox weights.
    Additive cov2 terms use event time unless tf supplies another basis.
    """
    pieces = _split(formula, "~")
    match = re.fullmatch(r"(?:Hist|Crsk)\s*\((.*)\)", pieces[0], re.DOTALL) if len(pieces) == 2 else None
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
    censor_terms = []
    if censoring_formula is not None:
        if "censoring_covariates" in options:
            raise ValueError("supply only one censoring design")
        parts = _split(censoring_formula, "~")
        if len(parts) != 2:
            raise ValueError("expected ~ predictors or Cens(time, status) ~ predictors")
        if parts[0].strip():
            lhs = re.fullmatch(r"Cens\s*\((.*)\)", parts[0], re.DOTALL)
            if not lhs or _split(lhs[1], ",") != response:
                raise ValueError("Cens must use the same response columns")
        terms, _ = _model_terms(parts[1], lambda: (f"`{k}`" for k in rows.names if k not in excluded),
                                interactions=True)
        censor_terms, offsets, cluster, mixture = _formula_specials(terms)
        if offsets or cluster is not None or mixture is not None or not censor_terms:
            raise ValueError("censoring_formula must provide fixed predictors")
    fixed, varying = [], []
    for group in groups:
        special = [re.fullmatch(r"cov([12])\s*\((.*)\)", part, re.DOTALL) for part in group]
        if not any(special):
            fixed.append(group)
        elif len(group) != 1 or len(_split(special[0][2], ",")) != 1:
            raise ValueError("cov1 and cov2 require one additive expression each")
        else:
            (fixed if special[0][1] == "1" else varying).append((special[0][2],))
    outcome, status = (rows.expression(name) for name in response)
    time = _numeric(outcome.data, np.ma.getmaskarray(outcome), response[0])
    censor = None if cengroup is None else rows.read(cengroup)
    levels = {} if factor_levels is None else factor_levels

    def encode(frame):
        main, _ = _compile_design(fixed, (), frame, levels, (), {})
        dynamic, _ = _compile_design(varying, (), frame, levels, (), {})
        censoring, _ = _compile_design(censor_terms, (), frame, levels, (), {})
        return main, dynamic, main.encode(frame)[0], dynamic.encode(frame)[0], censoring, censoring.encode(frame)[0]

    design, dynamic, x, z, censoring, w = encode(rows)
    missing = np.isnan(time) | np.ma.getmaskarray(status) | np.isnan(x).any(axis=1) | np.isnan(z).any(axis=1)
    missing |= np.isnan(w).any(axis=1)
    if censor is not None:
        missing |= np.ma.getmaskarray(censor)
    if missing.any() and na_action == "raise":
        raise ValueError("missing formula values")
    included = rows.rows[~missing]
    if not len(included):
        raise ValueError("no complete observations")
    if missing.any():
        design, dynamic, x, z, censoring, w = encode(_Columns(data, included))
    if censor_terms:
        options["censoring_covariates"] = w
    elif "censoring_covariates" in options:
        raise ValueError("use censoring_formula for row-aligned censoring predictors")
    if varying and tf is None:
        def tf(times):
            return np.broadcast_to(times[:, None], (len(times), z.shape[1]))
    fit = fine_gray(time[~missing], status.data[~missing], x if fixed else None, failcode=cause, cencode=cencode,
                    cov2=z if varying else None, tf=tf,
                    cengroup=None if censor is None else censor.data[~missing], **options)
    return FineGrayFormulaFit(fit, included, design, dynamic, censoring if censor_terms else None)
