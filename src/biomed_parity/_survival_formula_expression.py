"""Evaluate supported R-style vector operations for survival formulas."""

import ast
from functools import reduce
import json
from numbers import Real
import operator
import re

import numpy as np


_COLUMN = r"(?:`[^`]+`|(?:[^\W\d]|\.)[\w.]*)"
_COLUMN_TERM = re.compile(_COLUMN)
_EXPRESSION_TOKEN = re.compile(
    rf'''(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')'''
    rf"|(?P<number>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
    rf"|(?P<name>{_COLUMN})|(?P<operator>%ia%|!=|[|&!^])"
)
_PRINTED_TOKEN = re.compile(
    r'''(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|variable_\d+|\b(?:and|or|not)\b|'''
    r"(?P<compact> (?:\*\*|/|@) )|(?P<keyword>(?<![!=<>])=(?!=))"
)
_CONSTANTS = {
    "TRUE": True, "FALSE": False, "Inf": np.inf, "NaN": np.nan, "NA": np.nan,
    "NA_integer_": np.nan, "NA_real_": np.nan, "NA_character_": np.nan,
}
_OPERATORS = {"&": " and ", "|": " or ", "!": " not ", "^": "**", "%ia%": " @ "}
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
    "floor": np.floor, "ceiling": np.ceil, "sign": np.sign,
}


def _column_name(term):
    if not _COLUMN_TERM.fullmatch(term):
        raise ValueError("formula terms must use column names, optionally in backticks")
    return term.strip("`")


def _compile_expression(text):
    names = {}

    def translate(token):
        original = token[0]
        if token.lastgroup == "name":
            alias = f"variable_{len(names)}"
            names[alias] = original
            return alias
        return _OPERATORS.get(original, original) if token.lastgroup == "operator" else original

    translated = _EXPRESSION_TOKEN.sub(translate, text).strip()
    try:
        tree = ast.parse(translated, mode="eval").body
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"invalid expression {text!r}; use column names or supported formula transformations") from error
    operators = {"and": "&", "or": "|", "not": "!", " ** ": "^", " / ": "/", " @ ": " %ia% "}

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


def _masked_result(value, mask=False):
    data = np.ma.getdata(value)
    mask = mask | np.ma.getmaskarray(value)
    if data.dtype.kind in "f":
        mask = mask | np.isnan(data)
    elif data.dtype.kind == "O":
        missing = np.fromiter((_missing(item) for item in data.flat), dtype=bool, count=data.size)
        mask = mask | missing.reshape(data.shape)
    return np.ma.array(data, mask=np.broadcast_to(mask, data.shape))


def _apply_expression(function, *arguments):
    data = [np.ma.getdata(value) for value in arguments]
    mask = reduce(np.logical_or, (np.ma.getmaskarray(value) for value in arguments), False)
    with np.errstate(all="ignore"):
        return _masked_result(function(*data), mask)


def _logical_expression(values, either):
    decisive = reduce(np.logical_or, (value.astype(bool).filled(not either) == either for value in values))
    missing = reduce(np.logical_or, (np.ma.getmaskarray(value) for value in values))
    return _masked_result(decisive == either, missing & ~decisive)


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
        if name == "is.na" and len(values) == 1:
            return _masked_result(np.ma.getmaskarray(evaluate(values[0])))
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


def _categorical_expression(node, names, read, source_order, label, functions=None):
    """Return a masked vector and ordered labels for a factor term, or None."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    function = names[node.func.id]
    if functions and _column_name(function) in functions:
        return None
    if function == "I" and len(node.args) == 1 and not node.keywords:
        return _categorical_expression(node.args[0], names, read, source_order, label, functions)
    if function not in ("factor", "as.factor", "ordered", "as.ordered"):
        return None
    parameters = ("x",) if function.startswith("as.") else ("x", "levels", "labels", "exclude", "ordered")
    parsed = {}
    for argument in node.keywords:
        name = names.get(argument.arg)
        if name not in parameters or name in parsed:
            raise ValueError("unsupported or duplicate factor argument")
        parsed[name] = argument.value
    remaining = [name for name in parameters if name not in parsed]
    if len(node.args) > len(remaining):
        raise ValueError("too many factor arguments")
    parsed.update(zip(remaining, node.args))
    if "x" not in parsed:
        raise ValueError("factor requires a vector")
    source = parsed.pop("x")
    values = _evaluate_expression(source, names, read, functions)
    if values.ndim != 1:
        raise ValueError("factor requires a vector")
    options = {name: _factor_values(argument, names, read, functions) for name, argument in parsed.items()}
    if "ordered" in options and (len(options["ordered"]) != 1 or not isinstance(options["ordered"][0], bool)):
        raise ValueError("ordered must be a logical flag")

    def key(value):
        return None if value is None else label(value)

    observed = values.tolist()
    excluded = {key(value) for value in options.get("exclude", [None])}
    if "levels" in options:
        candidates = options["levels"]
    else:
        declared = source_order(_column_name(names[source.id])) if isinstance(source, ast.Name) else None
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
        labels = [f"{label(labels[0])}{i}" for i in range(1, len(levels) + 1)]
    if len(labels) != len(levels):
        raise ValueError("factor labels must match the number of levels or supply a single prefix")
    labels = ["NA" if value is None else label(value) for value in labels]
    lookup = dict(zip(levels, labels, strict=True))
    result = [lookup.get(key(value)) for value in observed]
    missing = [value is None for value in result]
    return np.ma.array(result, mask=missing), tuple(dict.fromkeys(labels))
