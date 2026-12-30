"""同一次请求的排队、推理、重试和工具调用共享一个截止时间。"""

import time


class Deadline:
    def __init__(self, seconds=float("inf")):
        # perf_counter 在 Windows 上也能精确计时。单独运行工具时默认无整轮时限。
        self.end = time.perf_counter() + seconds

    def cancel(self):
        # 调用方停止等待时，让后台任务的下一次检查立即失败。
        self.end = 0

    def remaining(self):
        seconds = self.end - time.perf_counter()
        if seconds <= 0:
            raise TimeoutError("请求已超时")
        return seconds
