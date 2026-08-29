from __future__ import annotations

import ast
import math
import operator


class CalculationError(ValueError):
    pass


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> float:
    """Evaluate a bounded arithmetic expression without names or function calls."""
    if len(expression) > 160:
        raise CalculationError("expression is too long")
    try:
        root = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError("invalid arithmetic syntax") from exc

    def evaluate(node: ast.AST, depth: int = 0) -> float:
        if depth > 12:
            raise CalculationError("expression is too deeply nested")
        if isinstance(node, ast.Expression):
            return evaluate(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            value = float(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and (abs(right) > 8 or abs(left) > 1e6):
                raise CalculationError("power operation exceeds safety bound")
            value = _BINARY[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            value = _UNARY[type(node.op)](evaluate(node.operand, depth + 1))
        else:
            raise CalculationError("only numeric arithmetic is allowed")
        if not math.isfinite(value) or abs(value) > 1e12:
            raise CalculationError("result exceeds safety bound")
        return value

    try:
        return evaluate(root)
    except ZeroDivisionError as exc:
        raise CalculationError("division by zero") from exc
