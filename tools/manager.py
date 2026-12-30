"""直接接收模型的工具调用字典，返回可追加到上下文的 ToolMessage。"""

import logging
import threading
import time
from concurrent.futures import Future

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from rag.vector_store import RetrievalError
from utils.deadline import Deadline

logger = logging.getLogger(__name__)


class ToolManager:
    def __init__(self, tools, timeout_seconds=20, max_workers=8):
        if timeout_seconds <= 0 or max_workers < 1:
            raise ValueError("工具超时和并发上限必须为正数")
        # tools 是传入的工具列表。self.tools 按名称索引，方便根据模型返回的名字查找工具。
        self.tools = {}
        for tool in tools:
            if tool.name in self.tools:
                raise ValueError(f"duplicate tool name: {tool.name}")
            self.tools[tool.name] = tool
        self.timeout = timeout_seconds  # 单次工具调用最多等待的秒数
        # 所有会话共享这个信号量，最多允许 max_workers 个工具调用同时运行。
        self.slots = threading.BoundedSemaphore(max_workers)

    def _invoke(self, tool, args, deadline):
        # 超时只停止等待。后台线程真正结束后才释放名额，防止慢调用无限堆积。
        if not self.slots.acquire(blocking=False):
            raise ValueError("工具繁忙，请稍后重试")
        result = Future()

        def run():
            try:
                deadline.remaining()
                result.set_result(tool.invoke(args))
            except Exception as exc:
                result.set_exception(exc)
            finally:
                self.slots.release()

        try:
            threading.Thread(target=run, daemon=True).start()
        except Exception:
            self.slots.release()
            raise
        return result.result(timeout=min(self.timeout, deadline.remaining()))

    def execute(self, call, request_id="", deadline=None, user_id=None):
        start = time.monotonic()
        name = call["name"]
        deadline = deadline or Deadline()
        deadline.remaining()

        status = "error"
        try:
            if name not in self.tools:
                raise ValueError("工具不存在")
            args = call["args"]
            if name == "search_knowledge":
                # 传完整调用，让 LangChain 返回正文和引用。覆盖模型可能伪造的用户编号。
                args = dict(type="tool_call", name=name, id=call["id"],
                            args={**args, "user_id": user_id})
            value = self._invoke(self.tools[name], args, deadline)
            if isinstance(value, ToolMessage):
                deadline.remaining()
                return value
            if value is None or not str(value).strip():
                raise ValueError("工具返回为空")
            text = str(value)
            status = "success"
        except RetrievalError:
            raise  # 检索服务故障由聊天接口统一返回 503。
        except ValidationError as exc:
            fields = [".".join(map(str, e["loc"])) for e in exc.errors()]
            text = "参数校验失败：" + ", ".join(fields)
        except TimeoutError:
            text = "工具执行超时"
        except (ValueError, ConnectionError) as exc:
            text = str(exc)
        except Exception as exc:
            text = f"工具执行失败：{type(exc).__name__}"

        # 单个工具超时可反馈给模型，整轮超时则立即结束。
        deadline.remaining()
        # 日志不记录工具参数和正文，避免保存用户输入的隐私数据。
        logger.info("request=%s tool=%s status=%s ms=%.0f",
                    request_id, name, status, (time.monotonic() - start) * 1000)
        if status == "error":
            text = "[Error] " + text
        # 返回完整结果，ContextManager 按每次推理的可用空间统一裁剪。
        return ToolMessage(content=text, tool_call_id=call["id"], status=status)
