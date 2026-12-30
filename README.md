# 单 Agent 对话与 RAG 问答服务

基于 **FastAPI + LangChain Core + Ollama (`qwen2.5:7b` / `bge-m3`) + Chroma + MySQL + Redis** 实现的轻量化多工具 ReAct 智能体后端服务，支持多用户文档隔离检索、出处溯源、SSE 流式响应与跨语言系统对接。

> 从 [agent.py](agent.py) 读起。每个请求先在会话锁内读取历史，必要时更新摘要，再循环调用模型和工具。收到最终回答后统一保存这一轮；模型失败或超时则返回明确状态码，不将半成品轮次写入历史。

## 系统架构与请求流程

```mermaid
flowchart LR
    Client["Client / Spring Boot"] -->|HTTP / SSE| API["FastAPI (app.py)"]
    API -->|POST /documents| VS["VectorStore (Chroma + bge-m3)"]
    API -->|POST /app_start & /stream| Agent["ReActAgent (agent.py)"]

    subgraph Core["单轮对话核心链路（统一 Deadline 预算）"]
        Lock["locked_session (弱引用会话锁)"] --> Store["ChatStore (MySQL 事务 + Redis 快照)"]
        Store --> Ctx["ContextManager (预算校验 / 滚动摘要 / 副本裁剪)"]
        Ctx --> Loop["ReAct 循环 (LLMClient · Ollama qwen2.5:7b)"]
        Loop -->|tool_calls| TM["ToolManager (有界信号量 + 超时隔离)"]
        TM --> Tools["search_knowledge / web_search / calculate / bmi / time"]
        Tools --> Loop
        Loop -->|最终回答| Save["短事务提交 MySQL + 覆盖刷新 Redis"]
    end

    Agent --> Lock
    Tools -.->|按 user_id + 首片标记过滤| VS
```

## 核心工程特性

- **流式交互与事件协议**：在线程池中执行同步推理并通过 `asyncio.Queue` 桥接异步 SSE；模型调工具前输出过渡语时发送 `event: reset` 通知前端清空，避免与最终回答重复。
- **并发与事务边界**：单进程内基于 `WeakValueDictionary` 按 `session_id` 串行、跨会话并行；推理和工具调用期间不占 MySQL 连接，最终回答生成后在同一短事务中原子更新摘要、标记旧消息并落库问答，提交前超时则自动回滚。
- **会话缓存一致性**：读取前用单条聚合 SQL 同时校验会话归属、`MAX(id)` 与可见消息数，防止越权访问及删除旧消息导致的脏读；命中 Redis 快照跳过摘要与正文回表，Redis 异常时自动回源 MySQL。
- **RAG 隔离与准原子入库**：按用户和文件 MD5 去重，采用 `RecursiveCharacterTextSplitter` + `bge-m3` 分批倒序写入 Chroma，以首片作为完成标记防脏读；服务端强制注入 `user_id` 防越权，模型漏标出处时自动附带检索片段编号。
- **超时控制与小模型容错**：排队、等锁、模型退避重试与工具调用共享统一 `Deadline`；有界信号量在工作线程实际退出后才释放名额，防止慢调用堆积；自动修复缺失或重复的工具调用 ID，步数耗尽切换无工具模型兜底作答。

## 快速启动

环境要求：Python 3.11、MySQL、Redis、Ollama。

1. 复制示例配置并按需修改 MySQL、Redis 与 Ollama 地址：

```bash
cp config/config.example.yaml config/config.yaml
```

2. 安装依赖、拉取本地模型并启动服务（当前会话锁为单进程实现，请使用 `--workers 1`）：

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull bge-m3
python -m uvicorn app:app --workers 1
```

启动后访问 [接口文档](http://127.0.0.1:8000/docs) 或发起测试请求：

```powershell
$body = @{ session_id = 'demo-1'; user_id = 1; question = '23*47' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/app_start -ContentType 'application/json' -Body $body
```

## 本地文档与流式回答

保留 `POST /app_start` 同步接口并新增 `POST /app_start/stream` 流式接口。模型按需调用 `search_knowledge`，普通闲聊可直接回答；涉及上传文档时建议明确提示“请查本地知识库”，避免小模型漏选工具。

程序使用请求中的 `user_id` 限定检索范围。LangChain 通过 Ollama 的 `bge-m3` 生成文档和问题的向量，Chroma 在 `memory/chroma/` 持久化文档、向量和来源信息。备份文档库时请先停服务，再保留该目录。

```python
import json
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", timeout=310, trust_env=False) as client:
    # 相同文件第二次上传会返回 duplicate=True，沿用首次上传的名称和片段。
    doc = "园区班车每天上午九点一刻在南门发车。".encode()
    print(client.post("/documents", data={"user_id": 1}, files={"file": ("demo.md", doc)}).json())

    body = {"user_id": 1, "session_id": "demo-rag", "question": "请查本地知识库，告诉我园区班车几点发车？"}
    with client.stream("POST", "/app_start/stream", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "delta":
                    print(data["response"], end="", flush=True)
                elif event == "error":
                    print(data["response"])
                else:
                    print()
```

| 接口 | 用法 |
| --- | --- |
| `POST /documents` | 表单字段 `user_id` 和 `file`，支持 UTF-8 的 `.md` 和 `.txt`，单文件最多 5 MiB |
| `GET /documents?user_id=1` | 查看文件名、MD5 和片段数 |
| `DELETE /documents?user_id=1&md5=...` | 删除指定文档和索引。文件内容变更会产生新 MD5，旧版可用这个接口清除 |
| `POST /app_start` | 同步对话接口，返回完整回答、状态码与 `request_id` |
| `POST /app_start/stream` | 流式对话接口，请求体与普通聊天一致，返回 SSE 事件流 |
| `GET /health` | 进程存活检查（不探测数据库与 Ollama） |

**文档入库**　按用户和原始文件字节的 MD5 去重。LangChain 的 `RecursiveCharacterTextSplitter` 优先按段落、换行和中文标点切分，每片最多 500 字符，目标重叠 50 字符。重复上传会在切分和调用向量模型之前返回。

**语义检索**　`Chroma.as_retriever()` 按余弦相似度检索该用户已完成入库的文档，默认最多返回 3 片，低于 0.55 的片段会被过滤。引用格式为 `[文件名#片段号]`。若模型没有标出任何匹配的片段编号，程序会在回答末尾列出本轮检索返回的片段编号，方便对照原文。库为空时跳过向量化；向量服务不可用时普通聊天返回 503，流式聊天发送错误事件。

**调参**　可先准备几条有已知出处的问题，换个说法再问。若相关资料排在后面，适当提高 `rag.top_k`；若相关片段因相似度偏低被过滤，调低 `rag.score_threshold`；若无关资料过多，则提高阈值。实际放进上下文的片段数还受字符预算限制。

**事件流**　`delta` 追加文字，`reset` 清空模型调用工具前的过渡语，`done` 给出保存成功的完整回答，客户端应以它替换临时文字，避免重复追加。`error` 表示生成或保存失败。流式推理不自动重试，生成中途断开后会在下次截止时间检查时停止，已发出的同步调用可能稍后才结束。

## 关键配置参数

修改 `config/config.yaml` 后重启服务。下面是当前默认值：

| 配置 | 默认值 | 调整效果 |
| --- | ---: | --- |
| `context.keep_ratio` | 0.35 | 超出预算后，保留的历史原文目标占可用字符数的 35%。调小通常可以减少摘要次数 |
| `context.max_context_chars` | 6000 | 总字符预算，包含系统提示和工具说明。字符数只用于估算 |
| `rag.top_k` | 3 | 单次检索最多返回的片段数 |
| `rag.score_threshold` | 0.55 | 余弦相似度下限，取值 0 到 1 |
| `agent.max_steps` | 10 | 允许使用工具的推理步数，每步可调用多个工具，整轮不设固定工具次数上限 |
| `agent.timeout_seconds` | 300 | 从进入 Agent 起的总等待秒数，含线程排队、会话锁、摘要、重试、工具、最终回答和存储 |

**最后一次回答**　模型提前回答时立即结束。如果第 10 步仍在调用工具，执行这批工具后，使用未绑定工具的模型再回答一次。这次回答共享原截止时间，不重试，也不再执行工具。

**压缩时机**　每次新提问时，`prepare()` 先判断旧摘要、历史原文和当前问题能否放下，放不下才生成新摘要。压缩时从最新一轮往前按完整轮次保留，不限轮数；最近一轮单独超过目标占比但仍有空间时也会保留。

**消息组装**　`prepare()` 会核对新摘要加上标签和转义后的实际长度。生成失败或过长时，只临时减少发给模型的历史，保留原摘要和未压缩的原文。`build()` 每次提问只调用一次，依次拼接系统提示词、可选摘要、最近完整轮次和当前问题。

**工具结果**　`after_tools()` 追加本轮模型回复和工具结果。能放下就直接发送；超出预算才移除最早的整轮历史，必要时裁短工具结果副本，保持调用 ID 和顺序。若连问题和调用参数都放不下，返回 413。知识库命中时，数据库和缓存只保存片段编号及文件名，其他工具保留原文。

**超时边界**　单个工具的超时会作为工具错误反馈给模型。整轮到期时调用方停止等待，后台任务在下一次检查时退出。已发出的网络请求或正在提交的数据库事务可能稍后才结束，超时不保证撤销外部操作。

## 聊天接口返回值

`POST /app_start` 返回 `response`、`request_id` 与 `status`。非 200 响应同样返回这三个字段，参数错误另附 `detail` 标明出错字段。

| HTTP | status | 含义 |
| --- | --- | --- |
| 200 | ok | 正常回答 |
| 403 | forbidden | 会话归属不匹配 |
| 413 | context_too_long | 问题或工具参数超过可用空间 |
| 422 | invalid_input | 输入格式错误或内容全为空白 |
| 422 | step_limit | 用尽推理步数后，无工具模型仍请求调用工具，本轮不写入历史 |
| 504 | timeout | 整轮超时、来不及重试或模型重试后仍超时 |
| 503 | retrieval_error | 文档检索失败，检查 Ollama 和 `bge-m3` |
| 502 | model_error | 其他模型错误或无效输出 |
| 500 | service_error | 内部服务异常，按请求编号排查 |

## 代码结构

| 文件 | 工作内容 |
| --- | --- |
| [app.py](app.py) | 注册接口，组装模型、工具和存储。新增工具时加入 `tool_list` |
| [agent.py](agent.py) | 系统提示、会话锁、ReAct 主循环和最后一次直接回答 |
| [llm.py](llm.py) | Ollama 聊天、临时错误退避重试、文本块归一化、分段摘要 |
| [memory/context.py](memory/context.py) | 准备历史、拼接首次输入、处理工具返回后的超长消息 |
| [memory/store.py](memory/store.py) | MySQL 事务、Redis 快照、会话归属检查 |
| [rag/vector_store.py](rag/vector_store.py) | MD5 去重、切分、倒序入库和语义检索 |
| [rag/rag_service.py](rag/rag_service.py) | 注册知识库工具、整理片段和出处 |
| [tools/manager.py](tools/manager.py) | 工具调度、有界并发限制、超时隔离与异常转换 |
| [utils/lock.py](utils/lock.py) | 进程内同一会话串行，不同会话并发，弱引用回收空闲锁 |
| [utils/deadline.py](utils/deadline.py) | 为同一请求的各阶段计算剩余秒数 |

## 数据与运行边界

- 沿用 MySQL 的 `chat_message` 和 `chat_summary` 表。要求消息 `id` 自增、`status` 默认 1、`summarized` 默认 0，摘要表 `session_id` 有唯一约束，表支持事务。工具行复用 `tool_calls` JSON 字段记录执行状态，助手行仍存调用列表。
- Redis 使用键 `chat:v3:{user_id}:{session_id}`。每次先查询 MySQL 的用户归属、最大消息 ID 和可见的未摘要消息数，再决定能否使用缓存；命中时跳过摘要与历史正文查询，Redis 不可用时回源 MySQL。
- 同一个 `session_id` 只属于一个用户；混有多个用户的旧会话返回 403。`user_id` 当前由客户端提供，公开部署前应从鉴权身份获取。当前会话锁仅单进程有效，多实例部署时可将 `utils/lock.py` 替换为 Redis 分布式锁。
- 字符预算是近似值。工具按顺序执行，超时后停止等待，工作线程结束后才释放并发名额（默认最多 8 个在途工具）。

## 离线测试与验证

未配置本地 `config/config.yaml` 时自动回退加载 `config/config.example.yaml`，克隆仓库后无需启动 MySQL、Redis 或 Ollama 即可直接运行全部离线单测：

```bash
python -B -m unittest discover -s tests
```

- **离线单元测试**：当前包含 **96 个**用例，基于 FastAPI `TestClient` 与内存 SQLite 模拟 MySQL 事务及回滚，并替换 Redis、Ollama 与网络搜索请求，全部通过（耗时约 1.4s）。
- **并发压测验证**：在模拟模型回复与内存存储条件下，10 个并发会话完成 1,000 次请求，逐次核对响应内容与 `request_id` 全部通过，接口往返耗时 P95 为 16.8 ms。
