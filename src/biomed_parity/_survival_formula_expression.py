"""Evaluate supported R-style vector operations for survival formulas."""

import ast
from functools import reduce
from io import StringIO
import json
from numbers import Real
import operator
import re
import tokenize
import warnings

import numpy as np
from scipy.stats import rankdata
from scipy.special import expit, gammainc, gammaincc, gammaln, hyp1f1, hyperu, logit, log_ndtr, ndtr


_COLUMN = r"(?:`[^`]+`|(?:[^\W\d]|\.)[\w.]*)"
_COLUMN_TERM = re.compile(_COLUMN)
_EXPRESSION_TOKEN = re.compile(
    rf'''(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')'''
    rf"|(?P<number>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
    rf"|(?P<name>{_COLUMN})|(?P<operator>%in%|%ia%|!=|//|[|&!^%:])"
)
_PRINTED_TOKEN = re.compile(
    r'''(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|variable_\d+|\b(?:and|or|not)\b|'''
    r"(?P<compact> (?:\*\*|//|/|@|%) )|(?P<keyword>(?<![!=<>])=(?!=))"
)
_CONSTANTS = {
    "TRUE": True, "FALSE": False, "Inf": np.inf, "NaN": np.nan,
    "NA": np.ma.array(False, mask=True), "NA_integer_": np.ma.array(0, mask=True),
    "NA_real_": np.ma.array(0., mask=True), "NA_character_": np.ma.array("", mask=True),
    "NULL": np.empty(0, dtype=bool),
}
_OPERATORS = {"&": " and ", "|": " or ", "!": " not ", "^": "**", "%ia%": " @ ", "%in%": " % ", ":": " // "}
_ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}
_FUNCTIONS = {
    "I": lambda x: x, "log": np.log, "log1p": np.log1p, "log10": np.log10,
    "log2": np.log2, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs, "round": np.round,
    "floor": np.floor, "ceiling": np.ceil, "sign": np.sign, "trunc": np.trunc,
    "expm1": np.expm1, "qlogis": logit,
}


def _column_name(term):
    if not _COLUMN_TERM.fullmatch(term):
        raise ValueError("formula terms must use column names, optionally in backticks")
    return term.strip("`")


def _special_precedence(text, operator):
    # R sequences bind more tightly than membership, both above multiplication.
    weak = {"*", "/", "<", ">", "<=", ">=", "==", "!=", "not", "and", "or", ",", "="}
    if operator == "//":
        weak.update(("%", "@"))
    tokens = (token.string for token in tokenize.generate_tokens(StringIO(text).readline)
              if token.string.strip() and token.type != tokenize.COMMENT)

    def group():
        output, term = [], []
        operand = False

        def finish_term():
            if term:
                expression = " ".join(term)
                output.append(f"({expression})" if operator in term else expression)
                term.clear()

        for token in tokens:
            if token == ")":
                break
            if token == "(":
                term.append(f"({group()})")
                operand = True
            elif token in weak or (token in ("+", "-") and operand):
                finish_term()
                output.append(token)
                operand = False
            else:
                term.append(token)
                operand = token not in ("+", "-", "**", "%", "@", "//")
        finish_term()
        return " ".join(output)

    return group()


def _compile_expression(text):
    names = {}
    operators_used = set()

    def translate(token):
        original = token[0]
        if token.lastgroup == "name":
            alias = f"variable_{len(names)}"
            names[alias] = original
            return alias
        if token.lastgroup == "operator":
            if original in ("%", "//"):
                raise ValueError("unsupported special operator in formula expression")
            operators_used.add(original)
            return _OPERATORS.get(original, original)
        return original

    translated = _EXPRESSION_TOKEN.sub(translate, text).strip()
    try:
        for special in (":", "%in%"):
            if special in operators_used:
                translated = _special_precedence(translated, _OPERATORS[special].strip())
        tree = ast.parse(translated, mode="eval").body
    except (SyntaxError, ValueError, tokenize.TokenError) as error:
        raise ValueError(f"invalid expression {text!r}; use column names or supported formula transformations") from error
    operators = {"and": "&", "or": "|", "not": "!", " ** ": "^", " / ": "/", " // ": ":",
                 " @ ": " %ia% ", " % ": " %in% "}

    def display(token):
        if token.lastgroup == "string":
            return json.dumps(ast.literal_eval(token[0]), ensure_ascii=False)
        if token.lastgroup == "keyword":
            return " = "
        return names.get(token[0], operators.get(token[0], token[0]))

    label = _PRINTED_TOKEN.sub(display, ast.unparse(tree))
    # R prints a unary logical complement without a space.
    return tree, names, label.replace("! ", "!")


def _referenced_columns(text):
    if _COLUMN_TERM.fullmatch(text):
        return set() if text in _CONSTANTS else {_column_name(text)}
    tree, names, _ = _compile_expression(text)
    nodes = tuple(ast.walk(tree))
    functions = {node.func for node in nodes if isinstance(node, ast.Call)}
    return {_column_name(names[node.id]) for node in nodes if isinstance(node, ast.Name)
            and node not in functions and names[node.id] not in _CONSTANTS}


def _missing(value):
    if value is None or np.ma.is_masked(value):
        return True
    try:
        return not bool(value == value)
    except TypeError:
        return True


def _label(value):
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)):
        if np.isinf(value):
            return "-Inf" if value < 0 else "Inf"
        return "0" if value == 0 else format(value, ".15g")
    return str(value)


def _masked_result(value, mask=False):
    data = np.ma.getdata(value)
    mask = mask | np.ma.getmaskarray(value)
    if data.dtype.kind in "f":
        mask = mask | np.isnan(data)
    elif data.dtype.kind == "O":
        missing = np.fromiter((_missing(item) for item in data.flat), dtype=bool, count=data.size)
        mask = mask | missing.reshape(data.shape)
    return np.ma.array(data, mask=np.broadcast_to(mask, data.shape))


def _nan_mask(value):
    if value.dtype.kind == "f":
        return np.isnan(value.data)
    return np.zeros(value.shape, dtype=bool)


def _numeric_payload(values, mask):
    # Both kinds of missingness are masked. A NaN payload identifies R
    # NaN, while a masked finite placeholder identifies R NA.
    result = np.zeros(len(values), dtype=float)
    result[~mask] = values[~mask]
    for i in np.flatnonzero(mask):
        if isinstance(values[i], (float, np.floating)) and np.isnan(values[i]):
            result[i] = np.nan
    return result


def _apply_expression(function, *arguments):
    data = [np.ma.getdata(value) for value in arguments]
    mask = reduce(np.logical_or, (np.ma.getmaskarray(value) for value in arguments), False)
    with np.errstate(all="ignore"):
        result = _masked_result(function(*data), mask)
        if result.dtype.kind == "f" and np.any(mask):
            na = reduce(np.logical_or, (np.ma.getmaskarray(v) & ~_nan_mask(v) for v in arguments))
            result = np.ma.array(np.where(na, 0., result.data), mask=result.mask)
        return result


_PROBABILITY_ARGS = {
    "pexp": {"rate": 1.},
    "pgamma": {"shape": None, "rate": 1., "scale": 1.},
    "pweibull": {"shape": None, "scale": 1.},
    "pnorm": {"mean": 0., "sd": 1.},
    "plnorm": {"meanlog": 0., "sdlog": 1.},
    "plogis": {"location": 0., "scale": 1.},
}


def _gamma_probability(q, shape, scale, lower, logged):
    x, a = np.broadcast_arrays(np.maximum(q, 0.) / scale, shape)
    tail, other = (gammainc, gammaincc) if lower else (gammaincc, gammainc)
    value = tail(a, x)
    if logged:
        # Evaluate the complementary tail near one. For underflow use the
        # scaled incomplete gamma identities with Kummer M and Tricomi U.
        underflow = (value == 0) & (x > 0) & np.isfinite(x) & (a > 0) & np.isfinite(a)
        value = np.where(value > .5, np.log1p(-other(a, x)), np.log(value))
        if np.any(underflow):
            z, k = x[underflow], a[underflow]
            factor = hyp1f1(1., k + 1, z) / k if lower else hyperu(1., k + 1, z)
            value[underflow] = k * np.log(z) - z - gammaln(k) + np.log(factor)
    atom = (x > 0) if lower else (x <= 0)
    value = np.where(a == 0, np.log(atom.astype(float)) if logged else atom, value)
    return np.where((scale > 0) & ~np.isnan(x), value, np.nan)


def _probability(name, node, names, evaluate):
    defaults = {"q": None, **_PROBABILITY_ARGS[name]}
    parsed = _named_arguments(node, names, [*defaults, "lower.tail", "log.p"], name)
    arguments = []
    for key, default in defaults.items():
        if default is None and key not in parsed:
            raise ValueError(f"{name} requires {key}")
        value = evaluate(parsed[key]) if key in parsed else np.ma.array(default)
        if value.dtype.kind not in "biuf":
            raise ValueError(f"{name} requires numeric {key}")
        arguments.append(value.astype(float))

    def flag(key, default):
        if key not in parsed:
            return default
        value = evaluate(parsed[key])
        if value.ndim or value.dtype.kind != "b" or np.ma.is_masked(value):
            raise ValueError(f"{name} requires a logical scalar for {key}")
        return bool(value)

    lower, logged = flag("lower.tail", True), flag("log.p", False)

    if name == "pgamma":
        if "rate" in parsed and "scale" in parsed:
            rate, scale = arguments[-2:]
            if rate.ndim or scale.ndim or not abs(rate * scale - 1) < 1e-15:
                raise ValueError("specify rate or scale for pgamma, not both")
            warnings.warn("specify either rate or scale for pgamma", UserWarning, stacklevel=2)

        def gamma(q, shape, rate, scale):
            return _gamma_probability(q, shape, scale if "scale" in parsed else 1 / rate, lower, logged)

        return _apply_expression(gamma, *arguments)

    def probability(q, first, scale=1.):
        # Work directly on the requested tail to avoid cancellation near 1.
        if name in ("pexp", "pweibull"):
            if name == "pexp":
                hazard = np.maximum(q, 0.) * first
                valid = first >= 0
            else:
                hazard = (np.maximum(q, 0.) / scale) ** first
                valid = (first > 0) & (scale > 0)
            if lower:
                result = -np.expm1(-hazard)
                if logged:
                    result = np.where(hazard > np.log(2), np.log1p(-np.exp(-hazard)), np.log(result))
            else:
                result = -hazard if logged else np.exp(-hazard)
            return np.where(valid, result, np.nan)
        if name == "plnorm":
            q = np.log(np.maximum(q, 0.))
        z = (q - first) / scale
        if name == "plogis":
            z = z if lower else -z
            return np.where(scale > 0, -np.logaddexp(0., -z) if logged else expit(z), np.nan)
        z = np.where(scale == 0, np.where(q < first, -np.inf, np.inf), z)
        return np.where(scale >= 0, (log_ndtr if logged else ndtr)(z if lower else -z), np.nan)

    return _apply_expression(probability, *arguments)


def _logical_expression(values, either):
    decisive = reduce(np.logical_or, (value.astype(bool).filled(not either) == either for value in values))
    missing = reduce(np.logical_or, (np.ma.getmaskarray(value) for value in values))
    return _masked_result(decisive == either, missing & ~decisive)


def _common_match_type(values):
    if not any(value.dtype.kind in "US" or (value.dtype.kind == "O"
               and any(isinstance(item, str) for item in value.compressed())) for value in values):
        return values
    converted = []
    for value in values:
        mask = np.ma.getmaskarray(value) & ~_nan_mask(value)
        text = ["NaN" if nan else _label(item) for item, nan in zip(value.data.flat, _nan_mask(value).flat)]
        converted.append(np.ma.array(np.asarray(text, dtype=str).reshape(value.shape), mask=mask))
    return converted


def _membership(left, right):
    left, right = _common_match_type([left, right])
    matched = np.isin(left.data, right.compressed())
    right_na = np.ma.getmaskarray(right) & ~_nan_mask(right)
    missing_match = np.where(_nan_mask(left), _nan_mask(right).any(), right_na.any())
    return _masked_result(np.where(np.ma.getmaskarray(left), missing_match, matched))


def _parallel_extreme(name, values, remove):
    if not values or any(v.dtype.kind not in "biuf" or v.ndim > 1 for v in values):
        raise ValueError(f"{name} requires numeric vectors")
    if not any(v.size == 0 for v in values):
        length = max(v.size for v in values)
    else:
        length = 0
    op = np.minimum if name == "pmin" else np.maximum
    result = np.resize(values[0].data, length)
    missing = np.resize(np.ma.getmaskarray(values[0]), length)
    for value in values[1:]:
        other = np.resize(value.data, length)
        absent = np.resize(np.ma.getmaskarray(value), length)
        # R keeps the last missing value if the entire row is missing.
        take = missing if remove else absent
        keep = absent if remove else missing
        result = np.where(take, other, np.where(keep, result, op(result, other)))
        missing = (missing & absent) if remove else (missing | absent)
    if all(v.ndim == 0 for v in values):
        return _masked_result(result[0], missing[0])
    return _masked_result(result, missing)


def _sample_quantiles(x, probabilities, method):
    """Hyndman–Fan order statistics with R 4.5 boundary rounding."""
    p = np.ma.asarray(probabilities, dtype=float)
    eps = np.finfo(float).eps
    if p.ndim > 1 or np.any((p.compressed() < -100*eps) | (p.compressed() > 1+100*eps)):
        raise ValueError("quantile probabilities must be in [0, 1]")
    mask = np.ma.getmaskarray(p)
    if not len(x):
        return _masked_result(np.zeros(p.shape), True)
    p = np.clip(p.filled(0.), 0., 1.)
    ordered = np.sort(x)
    n = len(x)
    a, b = ((0, 1), (0, 1), (-.5, 1.5), (0, 1), (.5, .5), (0, 0),
            (1, 1), (1/3, 1/3), (3/8, 3/8))[method-1]
    position = a + p * (n + 1 - a - b)
    fuzz = 0 if method == 7 else 4*eps
    left = np.floor(position * (1 + fuzz)).astype(int)
    if method == 1:
        weight = (position > left).astype(float)
    elif method == 2:
        weight = np.where(position > left, 1., .5)
    elif method == 3:
        weight = ((position != left) | (left % 2 != 0)).astype(float)
    else:
        weight = np.where(np.abs(position-left) < fuzz, 0., position-left)
    lo = ordered[np.clip(left-1, 0, n-1)]
    hi = ordered[np.clip(left, 0, n-1)]
    with np.errstate(invalid="ignore"):
        mixed = (1-weight)*lo + weight*hi
    return _masked_result(np.where((weight == 0) | (lo == hi), lo, np.where(weight == 1, hi, mixed)), mask)


def _summary_expression(name, node, names, evaluate):
    params = {"quantile": ("x", "probs", "na.rm", "names", "type"),
              "mean": ("x", "trim", "na.rm")}.get(name, ("x", "na.rm"))
    args = {k: evaluate(v) for k, v in _named_arguments(node, names, params, name).items()}
    x = args.get("x")
    if x is None or x.ndim > 1 or x.dtype.kind not in "buif":
        raise ValueError(f"{name} requires a numeric vector")

    def scalar(key, default, kinds):
        value = args.get(key)
        if value is None:
            return default
        if value.ndim or value.dtype.kind not in kinds or np.ma.is_masked(value) or not np.isfinite(value.item()):
            raise ValueError(f"invalid {name} argument {key}")
        return value.item()

    if not scalar("na.rm", False, "b") and np.ma.is_masked(x):
        if name == "quantile":
            raise ValueError("quantile requires na.rm=TRUE for missing data")
        return _masked_result(0., True)
    data = x.compressed().astype(float)
    if name == "quantile":
        scalar("names", True, "b")
        method = scalar("type", 7, "iuf")
        if method not in range(1, 10):
            raise ValueError("quantile type must be an integer from 1 to 9")
        return _sample_quantiles(data, args.get("probs", np.linspace(0, 1, 5)), int(method))
    if not len(data) or (name == "sd" and len(data) < 2):
        return _masked_result(np.nan if name == "mean" else 0., True)
    with np.errstate(invalid="ignore"):
        if name == "sd":
            value = np.std(data, ddof=1)
        else:
            trim = scalar("trim", 0., "iuf") if name == "mean" else .5
            if 0 < trim < .5:
                k = int(trim*len(data))
                data = np.sort(data)[k:len(data)-k]
            value = np.median(data) if trim >= .5 else np.mean(data, dtype=np.longdouble)
    return _masked_result(float(value))


def _transform_vector(name, node, names, evaluate):
    params = ("x", "na.last", "ties.method") if name == "rank" else ("x", "center", "scale")
    args = {k: evaluate(v) for k, v in _named_arguments(node, names, params, name).items()}
    x = args.pop("x", None)
    if x is None or x.ndim != 1 or x.dtype.kind not in "buif":
        raise ValueError(f"{name} requires a numeric vector")
    if any(v.ndim or np.ma.is_masked(v) for v in args.values()):
        raise ValueError(f"{name} requires nonmissing scalar options")
    options = {k: v.item() for k, v in args.items()}
    mask = np.ma.getmaskarray(x)
    values = x.compressed().astype(float)
    result = np.zeros(len(x))
    if name == "rank":
        ties = options.get("ties.method", "average")
        last = options.get("na.last", True)
        if ties not in ("min", "max", "average", "first", "last"):
            raise ValueError("unsupported ties.method for rank")
        if not isinstance(last, bool) and last != "keep":
            raise ValueError("rank na.last must be TRUE, FALSE or 'keep'")
        if ties == "last":
            ranks = rankdata(values[::-1], method="ordinal")[::-1]
        else:
            ranks = rankdata(values, method="ordinal" if ties == "first" else ties)
        result[~mask] = ranks + (mask.sum() if last is False else 0)
        if last == "keep":
            return _masked_result(result, mask)
        result[mask] = np.arange(1, mask.sum()+1) + (len(values) if last else 0)
        return _masked_result(result)
    center, scale = options.get("center", True), options.get("scale", True)
    if not all(isinstance(v, Real) and np.isfinite(v) for v in (center, scale)):
        raise ValueError("scale center and scale must be logical or finite numeric scalars")
    with np.errstate(all="ignore"):
        if center is True and values.size:
            values -= float(np.mean(values, dtype=np.longdouble))
        elif center is not False:
            values -= center
        if scale is True:
            values /= np.sqrt(np.sum(values**2) / max(len(values)-1, 1))
        elif scale is not False:
            values /= scale
    result[~mask] = values
    return _masked_result(result, mask)


def _evaluate_expression(node, names, read, functions=None):
    def evaluate(child):
        return _evaluate_expression(child, names, read, functions)

    if isinstance(node, ast.Name):
        name = names[node.id]
        return _masked_result(_CONSTANTS[name]) if name in _CONSTANTS else read(_column_name(name))
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, Real)):
        return _masked_result(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return _apply_expression(_ARITHMETIC[type(node.op)],
                                 evaluate(node.left).astype(float), evaluate(node.right).astype(float))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _membership(evaluate(node.left), evaluate(node.right))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv):
        bounds = [evaluate(node.left), evaluate(node.right)]
        if any(value.size != 1 or value.dtype.kind not in "buif" or np.ma.is_masked(value)
               or not np.isfinite(value.item()) for value in bounds):
            raise ValueError("sequence endpoints must be finite numeric scalars")
        start, stop = (float(value.item()) for value in bounds)
        count = int(abs(stop - start) + 1e-7) + 1
        return _masked_result(start + (1 if stop >= start else -1) * np.arange(count))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISONS:
        return _apply_expression(_COMPARISONS[type(node.ops[0])], evaluate(node.left), evaluate(node.comparators[0]))
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.Not, ast.UAdd, ast.USub):
        function = {ast.Not: np.logical_not, ast.UAdd: operator.pos, ast.USub: operator.neg}[type(node.op)]
        return _apply_expression(function, evaluate(node.operand))
    if isinstance(node, ast.BoolOp):
        return _logical_expression([evaluate(value) for value in node.values], isinstance(node.op, ast.Or))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = names[node.func.id]
        if functions and (function := functions.get(_column_name(name))) is not None:
            values = [evaluate(value) for value in node.args]
            keywords = {}
            for argument in node.keywords:
                parameter = names.get(argument.arg)
                if parameter is None or _column_name(parameter) in keywords:
                    raise ValueError("invalid or duplicate named argument in formula function")
                keywords[_column_name(parameter)] = evaluate(argument.value)
            return _masked_result(function(*values, **keywords))
        if name in ("rank", "scale"):
            return _transform_vector(name, node, names, evaluate)
        if name in ("mean", "sd", "median", "quantile"):
            return _summary_expression(name, node, names, evaluate)
        if name in _PROBABILITY_ARGS:
            return _probability(name, node, names, evaluate)
        if name in ("pmin", "pmax"):
            remove = False
            if node.keywords:
                if len(node.keywords) != 1 or names.get(node.keywords[0].arg) != "na.rm":
                    raise ValueError(f"{name} only accepts na.rm as a named argument")
                flag = evaluate(node.keywords[0].value)
                if flag.ndim or flag.dtype.kind != "b" or np.ma.is_masked(flag):
                    raise ValueError("na.rm must be TRUE or FALSE")
                remove = bool(flag)
            return _parallel_extreme(name, [evaluate(arg) for arg in node.args], remove)
        if name == "cut":
            return _cut(node, names, read, functions)[0]
        if name == "c" and not node.keywords:
            vectors = [np.atleast_1d(evaluate(value)) for value in node.args]
            vectors = [value for value in vectors if value.size]
            return np.ma.concatenate(_common_match_type(vectors)) if vectors else _masked_result([])
        values = node.args
        if node.keywords:
            optional = {"log": "base", "round": "digits"}.get(name)
            if (optional is None or len(values) != 1 or len(node.keywords) != 1
                    or names.get(node.keywords[0].arg) != optional):
                raise ValueError("unsupported named argument in survival formula expression")
            values = [*values, node.keywords[0].value]
        if name in _FUNCTIONS:
            if name in ("log", "round") and len(values) == 2:
                x, y = map(evaluate, values)
                if name == "log":
                    return _apply_expression(lambda x, base: np.log(x) / np.log(base), x, y)
                if y.ndim == 0 and not np.ma.is_masked(y) and float(y).is_integer():
                    return _apply_expression(lambda x: np.round(x, int(y)), x)
            if len(values) == 1:
                return _apply_expression(_FUNCTIONS[name], evaluate(values[0]))
        if name in ("is.na", "is.nan", "is.finite", "is.infinite") and len(values) == 1:
            value = evaluate(values[0])
            mask = np.ma.getmaskarray(value)
            if name == "is.na":
                return _masked_result(mask)
            if name == "is.nan":
                return _masked_result(_nan_mask(value))
            if value.dtype.kind not in "biuf":
                return _masked_result(np.zeros(value.shape, dtype=bool))
            check = np.isfinite if name == "is.finite" else np.isinf
            return _masked_result(check(value.data) & ~mask)
        if name == "ifelse" and len(values) == 3:
            condition, yes, no = map(evaluate, values)
            return np.ma.where(condition, yes, no)
    raise ValueError("formula expression must use column names or supported formula transformations")


def _factor_values(node, names, read, functions):
    if isinstance(node, ast.Name) and names[node.id] == "NULL":
        return []
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and names[node.func.id] == "c" and not node.keywords:
        return [value for argument in node.args for value in _factor_values(argument, names, read, functions)]
    values = np.atleast_1d(_evaluate_expression(node, names, read, functions))
    if values.ndim != 1:
        raise ValueError("factor options must be vectors")
    return values.tolist()


def _named_arguments(node, names, parameters, function):
    parsed = {}
    for argument in node.keywords:
        name = names.get(argument.arg)
        if name not in parameters or name in parsed:
            raise ValueError(f"unsupported or duplicate {function} argument")
        parsed[name] = argument.value
    remaining = [name for name in parameters if name not in parsed]
    if len(node.args) > len(remaining):
        raise ValueError(f"too many {function} arguments")
    parsed.update(zip(remaining, node.args))
    return parsed


def _categorical_expression(node, names, read, source_order, functions=None):
    """Return a masked vector and ordered labels for a factor term, or None."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    function = names[node.func.id]
    if functions and _column_name(function) in functions:
        return None
    if function == "I" and len(node.args) == 1 and not node.keywords:
        return _categorical_expression(node.args[0], names, read, source_order, functions)
    if function == "cut":
        return _cut(node, names, read, functions)
    if function not in ("factor", "as.factor", "ordered", "as.ordered"):
        return None
    parameters = ("x",) if function.startswith("as.") else ("x", "levels", "labels", "exclude", "ordered")
    parsed = _named_arguments(node, names, parameters, "factor")
    if "x" not in parsed:
        raise ValueError("factor requires a vector")
    source = parsed.pop("x")
    categorical = _categorical_expression(source, names, read, source_order, functions)
    values, source_levels = (_evaluate_expression(source, names, read, functions), None) if categorical is None else categorical
    if values.ndim != 1:
        raise ValueError("factor requires a vector")
    options = {name: _factor_values(argument, names, read, functions) for name, argument in parsed.items()}
    if "ordered" in options and (len(options["ordered"]) != 1 or not isinstance(options["ordered"][0], bool)):
        raise ValueError("ordered must be a logical flag")

    def key(value):
        return None if value is None else _label(value)

    observed = values.tolist()
    excluded = {key(value) for value in options.get("exclude", [None])}
    if "levels" in options:
        candidates = options["levels"]
    else:
        declared = source_order(_column_name(names[source.id])) if isinstance(source, ast.Name) else source_levels
        present = set(observed)
        try:
            if declared is not None:
                candidates = [value for value in declared if function.startswith("as.") or value in present]
            else:
                candidates = sorted(present - {None})
        except TypeError as error:
            raise ValueError("factor values need comparable levels") from error
        if None in present:
            candidates.append(None)
    levels = [key(value) for value in candidates if key(value) not in excluded]
    if len(set(levels)) != len(levels):
        raise ValueError("factor levels must be unique")
    labels = options.get("labels")
    if labels is None:
        labels = ["NA" if level is None else level for level in levels]
    elif len(labels) == 1 and len(levels) > 1 and labels[0] is not None:
        labels = [f"{_label(labels[0])}{i}" for i in range(1, len(levels) + 1)]
    if len(labels) != len(levels):
        raise ValueError("factor labels must match the number of levels or supply a single prefix")
    labels = ["NA" if value is None else _label(value) for value in labels]
    lookup = dict(zip(levels, labels, strict=True))
    result = [lookup.get(key(value)) for value in observed]
    missing = [value is None for value in result]
    return np.ma.array(result, mask=missing), tuple(dict.fromkeys(labels))


def _cut_points(breaks, values):
    points = np.asarray(breaks, dtype=float)
    if len(points) == 1:
        count = points[0]
        if not np.isfinite(count) or count < 2:
            raise ValueError("cut requires at least two intervals")
        observed = values.compressed()
        if not len(observed) or not np.isfinite(observed).all():
            raise ValueError("automatic cut intervals require a finite data range")
        lower, upper = float(observed.min()), float(observed.max())
        if lower == upper:
            padding = abs(lower or 1.) * .001
            points = np.linspace(lower - padding, upper + padding, int(count) + 1)
        else:
            points = np.linspace(lower, upper, int(count) + 1)
            padding = .001 * (upper - lower)
            points[0], points[-1] = lower - padding, upper + padding
    else:
        points = np.sort(points[~np.isnan(points)])
    if len(points) < 2 or np.any(points[:-1] == points[1:]):
        raise ValueError("cut requires at least two distinct breakpoints")
    return points


def _cut_interval_names(points, right, include, digits):
    signed = np.isneginf(points).any()
    for precision in range(digits, max(digits, 12) + 1):
        formatted = [
            (" Inf" if signed and value > 0 else _label(value)) if np.isinf(value)
            else format(value + 0., f".{precision}g")
            for value in points
        ]
        if all(lower != upper for lower, upper in zip(formatted, formatted[1:])):
            return [
                ("[" if not right or (include and i == 0) else "(")
                + f"{lower},{upper}" + ("]" if right or (include and i == len(points) - 2) else ")")
                for i, (lower, upper) in enumerate(zip(formatted, formatted[1:]))
            ]
    return [f"Range_{i}" for i in range(1, len(points))]


def _cut(node, names, read, functions):
    parameters = ("x", "breaks", "labels", "include.lowest", "right", "dig.lab", "ordered_result")
    parsed = _named_arguments(node, names, parameters, "cut")
    if not {"x", "breaks"} <= parsed.keys():
        raise ValueError("cut requires a numeric vector and breakpoints")
    values = _evaluate_expression(parsed.pop("x"), names, read, functions)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError("cut requires a numeric vector")
    options = {name: _factor_values(argument, names, read, functions) for name, argument in parsed.items()}
    points = _cut_points(options["breaks"], values)
    flags = {"include.lowest": False, "right": True, "ordered_result": False}
    for name in flags.keys() & options.keys():
        option = options[name]
        if len(option) != 1 or not isinstance(option[0], bool):
            raise ValueError(f"cut {name} must be a logical flag")
        flags[name] = option[0]
    include, right = flags["include.lowest"], flags["right"]
    codes = np.searchsorted(points, values.data, side="left" if right else "right") - 1
    if include:
        codes[values.data == points[0 if right else -1]] = 0 if right else len(points) - 2
    mask = np.ma.getmaskarray(values) | (codes < 0) | (codes >= len(points) - 1)
    labels = options.get("labels")
    if labels and len(labels) == 1 and labels[0] is False:
        return np.ma.array(codes + 1, mask=mask), None
    if labels:
        if len(labels) != len(points) - 1:
            raise ValueError("cut labels must match the number of intervals")
        labels = [_label(value) if value is not None else "NA" for value in labels]
    else:
        digits = options.get("dig.lab", [3])
        if (len(digits) != 1 or not isinstance(digits[0], Real) or not np.isfinite(digits[0])
                or digits[0] < 1 or not float(digits[0]).is_integer()):
            raise ValueError("cut dig.lab must be a positive integer")
        labels = _cut_interval_names(points, right, include, int(digits[0]))
    assigned = np.asarray(labels)[np.clip(codes, 0, len(labels) - 1)]
    return np.ma.array(assigned, mask=mask), tuple(dict.fromkeys(labels))
