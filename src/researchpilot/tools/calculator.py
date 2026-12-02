"""Safe arithmetic expression evaluation without Python ``eval``."""

import ast
import math
import operator
from collections.abc import Callable
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError


MAX_EXPRESSION_LENGTH = 256
MAX_AST_NODES = 64
MAX_EXPONENT_MAGNITUDE = 100
MAX_INTEGER_BITS = 4096

Number: TypeAlias = int | float
BinaryOperator: TypeAlias = Callable[[Number, Number], Number]


class CalculatorError(Exception):
    """Base exception for calculator failures."""


class InvalidExpressionError(CalculatorError):
    """Raised when an expression is invalid or uses unsupported syntax."""


class CalculationError(CalculatorError):
    """Raised when a valid expression cannot be evaluated safely."""


class CalculatorInput(BaseModel):
    """Validated input expression for the calculator."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)


class CalculatorOutput(BaseModel):
    """Structured expression and numeric result."""

    expression: str
    result: Number


_BINARY_OPERATORS: dict[type[ast.operator], BinaryOperator] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class SafeCalculator:
    """Evaluate basic arithmetic using an explicit AST allowlist."""

    def calculate(self, expression: str) -> CalculatorOutput:
        """Evaluate arithmetic with parentheses and return its numeric result.

        Supported operators are addition, subtraction, multiplication,
        division, floor division, modulo, exponentiation, and unary signs.
        Names, function calls, and all other Python syntax are rejected.
        """
        try:
            calculator_input = CalculatorInput(expression=expression)
        except ValidationError as exc:
            raise InvalidExpressionError(
                "A non-empty arithmetic expression of at most "
                f"{MAX_EXPRESSION_LENGTH} characters is required."
            ) from exc

        try:
            parsed = ast.parse(calculator_input.expression, mode="eval")
        except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
            raise InvalidExpressionError(
                "The calculator input is not a valid arithmetic expression."
            ) from exc

        if sum(1 for _ in ast.walk(parsed)) > MAX_AST_NODES:
            raise InvalidExpressionError(
                f"Expressions are limited to {MAX_AST_NODES} syntax nodes."
            )

        try:
            result = self._evaluate(parsed.body)
        except InvalidExpressionError:
            raise
        except (ArithmeticError, OverflowError, ValueError) as exc:
            raise CalculationError(
                "The arithmetic expression could not be evaluated."
            ) from exc

        return CalculatorOutput(
            expression=calculator_input.expression,
            result=result,
        )

    def _evaluate(self, node: ast.expr) -> Number:
        """Evaluate a single permitted expression node recursively."""
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidExpressionError(
                    "Only integer and decimal numeric literals are supported."
                )
            return self._validate_number(value)

        if isinstance(node, ast.BinOp):
            operation = _BINARY_OPERATORS.get(type(node.op))
            if operation is None:
                raise InvalidExpressionError(
                    "The expression contains an unsupported operator."
                )
            left = self._evaluate(node.left)
            right = self._evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT_MAGNITUDE:
                raise InvalidExpressionError(
                    f"Exponents must have magnitude at most "
                    f"{MAX_EXPONENT_MAGNITUDE}."
                )
            return self._validate_number(operation(left, right))

        if isinstance(node, ast.UnaryOp):
            operation = _UNARY_OPERATORS.get(type(node.op))
            if operation is None:
                raise InvalidExpressionError(
                    "The expression contains an unsupported unary operator."
                )
            return self._validate_number(operation(self._evaluate(node.operand)))

        raise InvalidExpressionError(
            "The expression contains unsupported syntax."
        )

    @staticmethod
    def _validate_number(value: Number) -> Number:
        """Reject non-finite floats and unreasonably large integer results."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidExpressionError("The result must be a real number.")
        if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
            raise CalculationError("The integer result exceeds the safe limit.")
        if isinstance(value, float) and not math.isfinite(value):
            raise CalculationError("The result is not a finite number.")
        return value
