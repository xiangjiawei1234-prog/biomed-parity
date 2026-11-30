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
    rf"|(?P<name>{_COLUMN})|(?P<operator>!=|[|&!^])"
)
_PRINTED_TOKEN = re.compile(
    r'''(?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|variable_\d+|\b(?:and|or|not)\b|'''
    r"(?P<compact> (?:\*\*|/) )|(?P<keyword>(?<![!=<>])=(?!=))"
)
_CONSTANTS = {
    "TRUE": True, "FALSE": False, "Inf": np.inf, "NaN": np.nan, "NA": np.nan,
    "NA_integer_": np.nan, "NA_real_": np.nan, "NA_character_": np.nan,
}
_OPERATORS = {"&": " and ", "|": " or ", "!": " not ", "^": "**"}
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
    operators = {"and": "&", "or": "|", "not": "!", " ** ": "^", " / ": "/"}

    def display(token):
        if token.lastgroup == "string":
            return json.dumps(ast.literal_eval(token[0]), ensure_ascii=False)
        if token.lastgroup == "keyword":
            return " = "
        return names.get(token[0], operators.get(token[0], token[0]))

    label = _PRINTED_TOKEN.sub(display, ast.unparse(tree))
    # R prints a unary logical complement without a space.
    return tree, names, label.replace("! ", "!")


def _masked_result(value, mask=False):
    data = np.asarray(value)
    if data.dtype.kind in "f":
        mask = mask | np.isnan(data)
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


def _evaluate_expression(node, names, read):
    def evaluate(child):
        return _evaluate_expression(child, names, read)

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
