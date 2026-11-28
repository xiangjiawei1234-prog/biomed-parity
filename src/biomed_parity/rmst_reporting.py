"""Plain-text reporting for fitted two-arm restricted mean models."""

from collections.abc import Sequence
from math import isfinite
from numbers import Integral

from .rmst import AdjustedRMSTResult, MeanEstimate, RegressionCoefficient, RMSTResult


_CONTRASTS = ("RMST (arm=1)-(arm=0)", "RMST (arm=1)/(arm=0)", "RMTL (arm=1)/(arm=0)")


def _number(value: float, digits: int | None) -> str:
    if not isfinite(value):
        return "NaN" if value != value else "-Inf" if value < 0 else "Inf"
    rounded = float(value) if digits is None else round(float(value), digits)
    if rounded.is_integer() and abs(rounded) < 1e16:
        return str(int(rounded))
    return str(rounded)


def _table(title, columns, labels, values, digits):
    cells = [[_number(value, digits) for value in row] for row in values]
    label_width = max(map(len, labels))
    widths = [max(len(heading), *(len(cell) for cell in column))
              for heading, column in zip(columns, zip(*cells, strict=True), strict=True)]
    lines = [title]
    for label, row in zip(("", *labels), (columns, *cells), strict=True):
        lines.append(label.ljust(label_width) + "  " + "  ".join(
            cell.rjust(width) for cell, width in zip(row, widths, strict=True)))
    return "\n".join(lines)


def _arm_values(mean: MeanEstimate):
    return mean.estimate, mean.standard_error, mean.lower, mean.upper


def _coefficient_values(row: RegressionCoefficient, ratio: bool):
    head = (row.coefficient, row.standard_error, row.statistic, row.pvalue)
    scaled = (row.estimate,) if ratio else ()
    return (*head, *scaled, row.lower, row.upper)


def format_rmst2(
    result: RMSTResult | AdjustedRMSTResult,
    *,
    digits: int = 3,
    covariate_names: Sequence[str] | None = None,
    tau_was_supplied: bool | None = None,
) -> str:
    """Format the estimate, interval and coefficient tables from ``rmst2``.

    ``digits`` controls decimal rounding. Names, when supplied, identify the
    covariates in design-column order. To identify the source of the truncation
    time, give ``tau_was_supplied=True`` for an explicit value or ``False`` for
    a default. Omit it when the fitted result's provenance is unknown.
    """
    if not isinstance(result, (RMSTResult, AdjustedRMSTResult)):
        raise TypeError("result must be an RMSTResult or AdjustedRMSTResult")
    if not isinstance(digits, Integral) or isinstance(digits, bool):
        raise ValueError("digits must be an integer")
    digits = int(digits)
    if tau_was_supplied is not None and not isinstance(tau_was_supplied, bool):
        raise ValueError("tau_was_supplied must be a boolean or None")
    tau = _number(result.tau, 2 if tau_was_supplied is False else None)
    if tau_was_supplied is False:
        note = f"The truncation time, tau, was not specified. Thus, the default tau {tau} is used."
    else:
        suffix = " was specified." if tau_was_supplied else ""
        note = f"The truncation time: tau = {tau}{suffix}"

    level = round((1 - result.alpha) * 100)
    interval_columns = (f"lower .{level}", f"upper .{level}")
    contrasts = (result.rmst_difference, result.rmst_ratio, result.rmtl_ratio)
    values = [(row.estimate, row.lower, row.upper, row.pvalue) for row in contrasts]
    contrast_columns = ("Est.", *interval_columns, "p")
    if isinstance(result, RMSTResult):
        if covariate_names is not None:
            raise ValueError("covariate_names applies to adjusted fits")
        rmst = _table("Restricted Mean Survival Time (RMST) by arm", ("Est.", "se", *interval_columns),
                      ("RMST (arm=1)", "RMST (arm=0)"),
                      [_arm_values(result.arm1.rmst), _arm_values(result.arm0.rmst)], digits)
        rmtl = _table("Restricted Mean Time Lost (RMTL) by arm", ("Est.", "se", *interval_columns),
                      ("RMTL (arm=1)", "RMTL (arm=0)"),
                      [_arm_values(result.arm1.rmtl), _arm_values(result.arm0.rmtl)], digits)
        contrast = _table("Between-group contrast", contrast_columns, _CONTRASTS, values, digits)
        return "\n\n".join((note, rmst, rmtl, contrast))

    count = len(result.rmst_difference_model) - 2
    if covariate_names is None:
        names = ("covariates",) if count == 1 else tuple(f"x{i+1}" for i in range(count))
    else:
        names = tuple(covariate_names) if not isinstance(covariate_names, str) else ()
        if len(names) != count or any(not isinstance(x, str) or not x.strip() or x.splitlines() != [x] for x in names):
            raise ValueError("supply one nonempty single-line name per covariate column")
    labels = ("intercept", "arm", *names)
    contrast = _table("Summary of between-group contrast (adjusted for the covariates)",
                      contrast_columns, _CONTRASTS, values, digits)
    models = (("difference of RMST", result.rmst_difference_model, False),
              ("ratio of RMST", result.rmst_ratio_model, True),
              ("ratio of time-lost", result.rmtl_ratio_model, True))
    tables = [note, contrast]
    for label, rows, ratio in models:
        columns = ("coef", "se(coef)", "z", "p") + (("exp(coef)",) if ratio else ()) + interval_columns
        tables.append(_table(f"Model summary ({label})", columns, labels,
                             [_coefficient_values(row, ratio) for row in rows], digits))
    return "\n\n".join(tables)
