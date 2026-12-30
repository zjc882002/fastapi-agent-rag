"""为 Agent 提供本地知识库工具。回答仍由原来的 Agent 生成。"""

from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool


def make_search_tool(vector_store):
    # 只向模型展示 query，用户编号由程序传入。
    @tool(response_format="content_and_artifact")
    def search_knowledge(query: str, user_id: Annotated[int, InjectedToolArg]):
        """查询用户上传的本地文档、知识库和内部资料。query 填要查的问题。"""
        docs = vector_store.search(user_id, query)
        if not docs:
            return "本地知识库没有找到相关资料，请明确说明。", []

        passages = []
        sources = []
        for doc in docs:
            source = f"[{doc.metadata['source']}#{doc.metadata['part']}]"
            passages.append(f"{source} {doc.page_content}")
            sources.append(source)

        # 正文交给模型，片段编号留给程序核对引用。
        return "\n\n".join(passages), sources

    return search_knowledge
