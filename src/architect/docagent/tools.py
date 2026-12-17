"""Tools the document agent may call."""

import ast
import operator
import re

from langchain_core.tools import BaseTool, tool

from architect.common.retrieval import SearchIndex, format_chunks

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_MAX_EXPRESSION_CHARS = 200
_MAX_EXPONENT = 100
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_MAX_MAGNITUDE = 1e100


def evaluate(expression: str) -> float:
    """Evaluate arithmetic without `eval`. Raises ValueError for anything else.

    "17%" means 17/100 and "2,340" means 2340, so the model can copy numbers as written.
    """
    if len(expression) > _MAX_EXPRESSION_CHARS:
        raise ValueError("expression is too long")
    plain = _PERCENT.sub(r"(\1/100)", _THOUSANDS_COMMA.sub("", expression)).strip()
    try:
        return _evaluate(ast.parse(plain, mode="eval").body)
    except (SyntaxError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("not a valid arithmetic expression") from exc
    except ZeroDivisionError as exc:
        raise ValueError("division by zero") from exc


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        value = _OPERATORS[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent is too large")
        value = _OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError("only numbers and + - * / // ** and percentages are allowed")
    if isinstance(value, complex) or abs(value) > _MAX_MAGNITUDE:
        raise ValueError("result is out of range")
    return value


@tool
def calculator(expression: str) -> str:
    """Work out an arithmetic expression. Use it for any calculation.

    Copy numbers exactly as given, including percentages: "3 * 85 + 260", "17% * 2,340".
    """
    try:
        return f"{expression} = {evaluate(expression):.12g}"
    except ValueError as exc:
        return f"Error: {exc}"


def make_search_tool(index: SearchIndex) -> BaseTool:
    titles = "; ".join(chunk.title for chunk in index.chunks)

    # Search matches exact words, so the model needs the titles to pick words that exist.
    @tool(
        description=(
            "Find the sections of the document that match a few English keywords. It matches "
            "exact words, not synonyms, so include words from the title of the section that "
            f"could hold the answer. Section titles: {titles}."
        )
    )
    def search_document(query: str) -> str:
        return format_chunks(index.search(query)) or f"No match. Section titles: {titles}."

    return search_document
