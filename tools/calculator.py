"""算术计算工具。

用 ast 白名单解析表达式，不使用 eval，避免模型传入任意代码。
"""

import ast
import math
import operator

from langchain_core.tools import tool


MAX_EXPRESSION_CHARS = 200
MAX_POWER_EXPONENT = 64
MAX_INTEGER_BITS = 14_000  # 约 4200 位十进制数字，防止嵌套乘方产生过大的中间值。

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _eval_node(node):
    # 每一步都检查，防止嵌套乘方先生成超大整数，或无穷大参与后续运算。
    value = _evaluate(node)
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ValueError("计算结果过大，请缩小数值")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("计算结果超出可表示范围")
    return value


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("只支持数字常量和算术运算")
        return node.value

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op_type = type(node.op)

        if op_type is ast.Pow:
            if abs(right) > MAX_POWER_EXPONENT:
                raise ValueError(
                    f"乘方指数过大，绝对值不能超过 {MAX_POWER_EXPONENT}"
                )
            return left ** right

        handler = _BIN_OPS.get(op_type)
        if handler is None:
            raise ValueError(
                "只支持 + - * / // % ** 和括号运算"
            )
        if op_type in {ast.Div, ast.FloorDiv, ast.Mod} and right == 0:
            raise ValueError("除数不能为 0")
        return handler(left, right)

    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value

    raise ValueError("表达式包含不支持的语法，只支持算术运算")


@tool(
    description=(
        "计算算术表达式。支持加减乘除、整除、取余、乘方和括号，"
        "例如 (23*47+18)/6。涉及数值计算时必须使用本工具，不要口算。"
    )
)
def calculate(expression: str) -> str:
    """安全地计算算术表达式，返回带原式的计算结果。"""
    expression = (expression or "").strip()
    if not expression:
        raise ValueError("表达式不能为空")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(
            f"表达式过长，请控制在 {MAX_EXPRESSION_CHARS} 个字符以内"
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误：{exc.msg}") from exc

    try:
        result = _eval_node(tree)
    except ArithmeticError as exc:
        raise ValueError("算术运算无效或结果超出可表示范围") from exc
    text = str(result) if isinstance(result, int) else f"{result:.10g}"
    return f"{expression} = {text}"
