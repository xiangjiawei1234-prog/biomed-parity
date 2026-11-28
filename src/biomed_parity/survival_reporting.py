"""Plain-text reporting for fitted G-rho survival tests."""

from decimal import Context, Decimal, localcontext
from math import isfinite, isnan
from numbers import Integral

import numpy as np

from .survival import SurvDiffOneSampleResult, SurvDiffResult
from .survival_formula import SurvDiffFormulaResult


def _nonfinite(value):
    return "NaN" if isnan(value) else "-Inf" if value < 0 else "Inf"


def _number_column(values, digits):
    # Select one decimal precision for the whole column, or use a shared
    # scientific format when it takes fewer characters.
    with localcontext(Context(prec=22)):
        rounded = [Decimal(format(value, f".{digits}g")).normalize()
                   for value in values if isfinite(value)]
    if not rounded:
        return [_nonfinite(value) for value in values]
    decimals = max(0, *(-value.as_tuple().exponent for value in rounded))
    mantissa_decimals = max(len(value.as_tuple().digits) for value in rounded) - 1
    exponent_width = max(2, *(len(str(abs(value.adjusted()))) for value in rounded))

    def scientific(value):
        mantissa, exponent = format(value, f".{mantissa_decimals}e").split("e")
        return f"{mantissa}e{int(exponent):+0{exponent_width + 1}d}"

    fixed_cells = [format(0.0 if value == 0 else value, f".{decimals}f") if isfinite(value)
                   else _nonfinite(value) for value in values]
    scientific_cells = [scientific(0.0 if value == 0 else value) if isfinite(value)
                        else _nonfinite(value) for value in values]
    return scientific_cells if max(map(len, scientific_cells)) < max(map(len, fixed_cells)) else fixed_cells


def _group_table(headings, columns, labels):
    widths = [max(len(heading), *map(len, column))
              for heading, column in zip(headings, columns, strict=True)]
    lines = [" ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True))
             for row in (headings, *zip(*columns, strict=True))]
    label_width = max(map(len, labels))
    return "\n".join(label.ljust(label_width) + " " + line
                     for label, line in zip(("", *labels), lines, strict=True))


def _pvalue_label(pvalue, digits):
    if isnan(pvalue):
        return "NA"
    digits = max(1, digits - 2)
    epsilon = np.finfo(float).eps
    if pvalue >= epsilon:
        return _number_column((pvalue,), digits)[0]
    digits = max(1, digits - 2)
    separator = "" if digits == 1 else " "
    return "<" + separator + _number_column((epsilon,), digits)[0]


def format_survdiff(
    result: SurvDiffResult | SurvDiffOneSampleResult | SurvDiffFormulaResult,
    *,
    digits: int = 3,
) -> str:
    """Format the numeric report from a fitted one-sample or grouped G-rho test.

    Digits controls significant digits when choosing column formats. A formula
    result also supplies the number of rows omitted after applying its subset.
    """
    if isinstance(digits, (bool, np.bool_)) or not isinstance(digits, Integral) or not 1 <= digits <= 22:
        raise ValueError("digits must be an integer between 1 and 22")
    omitted = 0
    if isinstance(result, SurvDiffFormulaResult):
        omitted = len(result.omitted_rows)
        result = result.result
    if isinstance(result, SurvDiffOneSampleResult):
        n = result.n
        with np.errstate(invalid="ignore"):
            z = np.sign(result.expected - result.observed) * np.sqrt(result.statistic)
        pvalue = float(format(result.pvalue, f".{digits}g")) if isfinite(result.pvalue) else result.pvalue
        cells = _number_column((result.observed, result.expected, z, pvalue), digits)
        headings = ("Observed", "Expected", "Z", "p")
        width = max(map(len, (*headings, *cells)))
        body = "\n".join(" ".join(cell.rjust(width) for cell in row) for row in (headings, cells))
    elif isinstance(result, SurvDiffResult):
        n = int(np.sum(result.counts))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            observed = result.observed.sum(axis=1) if result.observed.ndim == 2 else result.observed
            expected = result.expected.sum(axis=1) if result.expected.ndim == 2 else result.expected
            square = np.square(observed - expected)
            values = (result.counts, observed, expected, square / expected, square / np.diag(result.variance))
        columns = [_number_column(value, digits) for value in values]
        body = _group_table(("N", "Observed", "Expected", "(O-E)^2/E", "(O-E)^2/V"),
                            columns, labels=tuple(str(group) for group in result.groups))
        chisq = _number_column((round(result.statistic, 1),), digits)[0]
        pvalue = _pvalue_label(result.pvalue, digits)
        body += f"\n\n Chisq= {chisq}  on {result.df} degrees of freedom, p= {pvalue}"
    else:
        raise TypeError("result must be a survdiff or survdiff_formula result")
    if omitted:
        label = "observation" if omitted == 1 else "observations"
        body = f"n={n}, {omitted} {label} deleted due to missingness.\n\n" + body
    return body
