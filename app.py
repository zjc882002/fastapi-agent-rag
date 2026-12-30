"""FastAPI 入口。启动命令：python -m uvicorn app:app --workers 1"""

import json
import logging
from contextlib import aclosing
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import PROMPT, ReActAgent, StepLimit
from config.handle_config import yaml_config as config
from llm import LLMClient, LLMError
from memory.context import ContextManager, ContextTooLong
from rag.rag_service import make_search_tool
from rag.vector_store import RetrievalError, VectorStore
from memory.store import ChatStore
from tools.bmi import calculate_bmi
from tools.calculator import calculate
from tools.current_time import current_time
from tools.manager import ToolManager
from tools.web_search import web_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
app = FastAPI()
logger = logging.getLogger(__name__)

# 只在这里组装依赖。新增工具只需加入列表，模型和执行器使用同一份定义。
vector_store = VectorStore(base_url=config["model"]["base_url"], **config.get("rag", {}))
tool_list = [calculate_bmi, calculate, current_time, web_search, make_search_tool(vector_store)]
agent = ReActAgent(
    llm=LLMClient(tool_list, config["model"]),
    store=ChatStore(config),
    tools=ToolManager(tool_list, **config["tools"]),
    context=ContextManager(PROMPT, tool_list, **config["context"]),
    **config.get("agent", {}),
)


class ChatMessageInput(BaseModel):
    # 至少包含一个非空白字符，保留问题中的换行和代码缩进。
    session_id: str = Field(min_length=1, pattern=r"\S")
    question: str = Field(min_length=1, pattern=r"\S")
    user_id: int


class ChatResponse(BaseModel):
    response: str
    request_id: str
    status: str


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    # 参数校验发生在 app_start 之前，保留出错字段，避免回传用户输入。
    errors = [{"loc": err["loc"], "msg": err["msg"]} for err in exc.errors()]
    return JSONResponse(status_code=422, content={
        "status": "invalid_input", "response": "请求参数有误。",
        "request_id": str(uuid4()), "detail": errors,
    })


@app.post("/app_start")
def app_start(chat_input: ChatMessageInput, response: Response) -> ChatResponse:
    request_id = str(uuid4())
    try:
        answer, _ = agent.run(**chat_input.model_dump(), request_id=request_id)
        return ChatResponse(status="ok", response=answer, request_id=request_id)
    except Exception as exc:
        code, status, message = chat_error(exc, request_id)
        response.status_code = code
        return ChatResponse(status=status, response=message, request_id=request_id)


def chat_error(exc, request_id):
    logger.warning("request=%s error=%s", request_id, type(exc).__name__)
    if isinstance(exc, RetrievalError):
        return 503, "retrieval_error", str(exc)
    if isinstance(exc, ContextTooLong):
        return 413, "context_too_long", str(exc)
    if isinstance(exc, StepLimit):
        return 422, "step_limit", str(exc)
    if isinstance(exc, PermissionError):
        return 403, "forbidden", "无权访问此会话。"
    if isinstance(exc, TimeoutError):
        return 504, "timeout", "本次请求超时，请稍后重试。"
    if isinstance(exc, LLMError):
        if exc.timed_out:
            return 504, "timeout", "模型响应超时，请稍后重试。"
        return 502, "model_error", str(exc)
    return 500, "service_error", "服务内部错误，请稍后重试。"


@app.post("/app_start/stream")
async def stream_chat(chat_input: ChatMessageInput):
    request_id = str(uuid4())

    def event(name, text, status="ok"):
        data = dict(request_id=request_id, status=status, response=text)
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    async def events():
        try:
            stream = agent.stream(**chat_input.model_dump(), request_id=request_id)
            async with aclosing(stream):
                async for name, text in stream:
                    yield event(name, text)
        except Exception as exc:
            # HTTP 响应已经开始，流内错误用独立事件通知客户端。
            _, status, message = chat_error(exc, request_id)
            yield event("error", message, status)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/documents")
def upload_document(file: UploadFile, user_id: int = Form(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in {".md", ".txt"}:
        raise HTTPException(422, "只支持 Markdown 和 TXT 文件")
    data = file.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "文档请控制在 5 MiB 以内")
    try:
        return vector_store.add_document(user_id, name, data)
    except RetrievalError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError:
        raise HTTPException(422, "请上传非空 UTF-8 文本") from None


@app.get("/documents")
def documents(user_id: int):
    return vector_store.documents(user_id)


@app.delete("/documents")
def remove_document(user_id: int, md5: str):
    vector_store.remove_document(user_id, md5)
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}
