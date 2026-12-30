"""管理本地文档。切分、向量化和相似度检索交给 LangChain。"""

import hashlib
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RetrievalError(RuntimeError):
    """向量化或检索失败，不能将其当作无匹配结果。"""


class VectorStore:
    def __init__(self, path=Path(__file__).resolve().parents[1] / "memory" / "chroma", *,
                 base_url=None, embeddings=None, top_k=3, score_threshold=0.55):
        self.path = Path(path)  # 保留现有 Chroma 数据目录
        self.lock = Lock()  # 单进程内串行处理文档写入，防止同时上传时重复向量化。
        self.top_k = top_k  # 每次最多召回的片段数
        self.score_threshold = score_threshold  # 相似度太低的片段不放进上下文
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
        )
        # 文档和问题使用同一个向量模型。测试时可传入离线模型。
        embeddings = embeddings or OllamaEmbeddings(
            model="bge-m3", base_url=base_url,
            client_kwargs={"timeout": 120, "trust_env": False},
        )
        self.client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False),
        )
        self.vectors = Chroma(
            client=self.client, collection_name="documents_bge_m3",
            embedding_function=embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def add_document(self, user_id, name, data):
        # MD5 只用于文件去重。同一用户换文件名上传相同内容时，跳过切分和向量化。
        digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
        key = f"{user_id}:{digest}"
        with self.lock:
            old = self.vectors.get(ids=[f"{key}:1"], include=["metadatas"])
            if old["ids"]:
                meta = old["metadatas"][0]
                return dict(md5=digest, name=meta["source"], parts=meta["parts"], duplicate=True)

            text = data.decode("utf-8-sig").strip()
            if not text or "\0" in text:
                raise ValueError("请上传非空 UTF-8 文本")

            docs = self.splitter.create_documents([text])
            for part, doc in enumerate(docs, 1):
                doc.id = f"{key}:{part}"
                doc.metadata = dict(user_id=user_id, source=name, md5=digest,
                                    key=key, part=part, parts=len(docs))
            try:
                # 第一片是入库完成标记，最后写入。中途退出后仍可重传。
                for end in range(len(docs), 0, -32):
                    self.vectors.add_documents(docs[max(0, end - 32):end])
            except Exception as exc:
                self.vectors.delete(where={"key": key})
                raise RetrievalError("文档向量化失败，请检查 Ollama 和 bge-m3。") from exc
        return dict(md5=digest, name=name, parts=len(docs), duplicate=False)

    def search(self, user_id, question):
        if not any(c.isalnum() for c in question):
            return []
        # 只查当前用户已完成入库的文件，空库无需调用向量模型。
        keys = [item["key"] for item in self._headers(user_id)]
        if not keys:
            return []
        retriever = self.vectors.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"filter": {"key": {"$in": keys}}, "k": self.top_k,
                           "score_threshold": self.score_threshold},
        )
        try:
            docs = retriever.invoke(question)
        except Exception as exc:
            raise RetrievalError("文档检索失败，请检查 Ollama 和 bge-m3。") from exc
        return docs

    def _headers(self, user_id):
        # 每个文档只取第一片的元数据，无需再维护一份文件清单。
        where = {"$and": [{"user_id": user_id}, {"part": 1}]}
        return self.vectors.get(where=where, include=["metadatas"])["metadatas"]

    def documents(self, user_id):
        return [dict(name=m["source"], md5=m["md5"], parts=m["parts"])
                for m in self._headers(user_id)]

    def remove_document(self, user_id, digest):
        with self.lock:
            self.vectors.delete(where={"key": f"{user_id}:{digest}"})
