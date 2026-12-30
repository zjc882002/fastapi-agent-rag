from math import isfinite

from langchain_core.tools import tool


@tool(description="计算BMI，输入身高（厘米）和体重（公斤），返回 BMI 数值。")
def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    """根据身高（厘米）和体重（公斤）计算 BMI。"""
    if not all(isfinite(x) and x > 0 for x in (height_cm, weight_kg)):
        raise ValueError("身高和体重必须是大于 0 的有限数值")
    height_m = height_cm / 100
    try:
        bmi = weight_kg / (height_m ** 2)
    except ArithmeticError as exc:
        raise ValueError("身高或体重超出计算范围") from exc
    if not isfinite(bmi):
        raise ValueError("身高或体重超出计算范围")
    return round(bmi, 2)
