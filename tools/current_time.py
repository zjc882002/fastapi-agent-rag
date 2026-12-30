"""当前时间工具。

用固定 UTC 偏移而不是时区数据库，Windows 上不依赖 tzdata。
"""

from datetime import datetime, timedelta, timezone

from langchain_core.tools import tool


_WEEKDAYS = "一二三四五六日"
_MIN_OFFSET = -12
_MAX_OFFSET = 14


@tool(
    description=(
        "获取当前日期和时间。需要判断今天几号、现在几点、星期几，"
        "或要基于当前时间做推算时使用。默认返回北京时间（UTC+8）。"
    )
)
def current_time(utc_offset_hours: float = 8.0) -> str:
    """返回指定 UTC 偏移时区的当前时间，默认 UTC+8。"""
    try:
        offset = float(utc_offset_hours)
    except (TypeError, ValueError) as exc:
        raise ValueError("时区偏移必须是数字，例如 8 或 -5") from exc

    if not _MIN_OFFSET <= offset <= _MAX_OFFSET:
        raise ValueError(
            f"时区偏移需在 {_MIN_OFFSET} 到 {_MAX_OFFSET} 之间"
        )

    now = datetime.now(timezone(timedelta(hours=offset)))
    weekday = _WEEKDAYS[now.weekday()]
    return (
        f"当前时间：{now:%Y-%m-%d %H:%M:%S}（星期{weekday}），"
        f"时区 UTC{offset:+g}，"
        f"ISO 8601：{now.isoformat(timespec='seconds')}"
    )
