import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from openai import BadRequestError
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=8, ge=1, le=20)


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    inserted_chunks: int
    files: list[str]


app = FastAPI(title="LangChain RAG API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chat_llm: Optional[ChatOpenAI] = None
embeddings_model: Optional[Any] = None
vectorstore: Optional[Chroma] = None
startup_error: Optional[str] = None


@dataclass(frozen=True)
class Settings:
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    local_embedding_model: str
    use_local_embedding: bool
    chroma_dir: str


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    load_dotenv()

    llm_api_key = os.getenv("LLM_API_KEY", "").strip()
    llm_base_url = os.getenv("LLM_BASE_URL", "").strip()
    llm_model = os.getenv("LLM_MODEL", "qwen-plus").strip()

    embedding_api_key = os.getenv("EMBEDDING_API_KEY", llm_api_key).strip()
    embedding_base_url = os.getenv("EMBEDDING_BASE_URL", llm_base_url).strip()
    embedding_model = os.getenv("EMBEDDING_MODEL", "").strip()
    local_embedding_model = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5").strip()
    use_local_embedding = not embedding_model
    chroma_dir = os.getenv("CHROMA_DIR", "./chroma_db").strip()

    if not llm_api_key:
        raise ValueError("缺少 LLM_API_KEY")
    if not llm_base_url:
        raise ValueError("缺少 LLM_BASE_URL")
    if not use_local_embedding and not embedding_api_key:
        raise ValueError("缺少 EMBEDDING_API_KEY")
    if not use_local_embedding and not embedding_base_url:
        raise ValueError("缺少 EMBEDDING_BASE_URL")
    if use_local_embedding and not local_embedding_model:
        raise ValueError("缺少 LOCAL_EMBEDDING_MODEL（本地 embedding 模型名）")

    return Settings(
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        embedding_api_key=embedding_api_key,
        embedding_base_url=embedding_base_url,
        embedding_model=embedding_model,
        local_embedding_model=local_embedding_model,
        use_local_embedding=use_local_embedding,
        chroma_dir=chroma_dir,
    )


def build_core_components() -> tuple[ChatOpenAI, Any, Chroma]:
    settings = load_settings()

    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
    )

    if settings.use_local_embedding:
        embeddings = HuggingFaceEmbeddings(
            model_name=settings.local_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
            request_timeout=60,
            max_retries=2,
        )

    store = Chroma(
        collection_name="rag_docs",
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )

    return llm, embeddings, store


def ensure_ready() -> None:
    global chat_llm, embeddings_model, vectorstore, startup_error
    if chat_llm is not None and embeddings_model is not None and vectorstore is not None:
        return

    try:
        chat_llm, embeddings_model, vectorstore = build_core_components()
        startup_error = None
    except Exception as exc:  # noqa: BLE001
        startup_error = str(exc)
        raise HTTPException(
            status_code=503,
            detail=f"RAG 初始化失败，请检查 LLM/Embedding 的 Base URL、API Key、网络连通性。原始错误: {exc}",
        ) from exc


def create_retriever(top_k: int) -> VectorStoreRetriever:
    if vectorstore is None:
        raise HTTPException(status_code=500, detail="向量库未初始化")
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


def normalize_paths(input_paths: list[str]) -> list[Path]:
    if not input_paths:
        candidates = [Path("data/pdfs"), Path("data")]
        seen: set[Path] = set()
        resolved_default: list[Path] = []
        for base in candidates:
            if base.exists():
                for path in sorted(base.rglob("*.pdf")):
                    real = path.resolve()
                    if real in seen:
                        continue
                    seen.add(real)
                    resolved_default.append(path)
        return resolved_default

    resolved: list[Path] = []
    for raw in input_paths:
        path = Path(raw)
        if path.is_dir():
            resolved.extend(sorted(path.rglob("*.pdf")))
        else:
            resolved.append(path)
    return resolved


def build_sources(docs: list[Any]) -> list[str]:
    out: list[str] = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        page = meta.get("page")
        source = meta.get("source") or "unknown"
        snippet = doc.page_content[:120].replace("\n", " ")
        if page is not None:
            out.append(f"{source}#page={page}: {snippet}")
        else:
            out.append(f"{source}: {snippet}")
    return out


def _alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    alpha = sum(1 for ch in text if ch.isalpha())
    return alpha / max(len(text), 1)


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(1 for ch in text if ch.isdigit())
    return digits / max(len(text), 1)


def is_noise_chunk(text: str) -> bool:
    normalized = " ".join(text.split())
    lower = normalized.lower()

    if len(normalized) < 120:
        return True
    if _alpha_ratio(normalized) < 0.35:
        return True
    if _digit_ratio(normalized) > 0.35:
        return True
    noise_keywords = [
        "table of contents",
        "appendix",
        "glossary",
        "copyright",
        "all rights reserved",
    ]
    if any(k in lower for k in noise_keywords) and len(normalized) < 300:
        return True
    return False


def pick_relevant_docs(question: str, top_k: int) -> list[Any]:
    if vectorstore is None:
        raise HTTPException(status_code=500, detail="向量库未初始化")

    fetch_k = max(top_k * 4, 16)
    docs: list[Any] = []
    try:
        pairs = vectorstore.similarity_search_with_relevance_scores(question, k=fetch_k)
        filtered = [(doc, score) for doc, score in pairs if not is_noise_chunk(doc.page_content)]
        filtered.sort(key=lambda x: x[1], reverse=True)
        docs = [doc for doc, _ in filtered[:top_k]]
    except Exception:
        docs = []

    if not docs:
        retriever = create_retriever(fetch_k)
        fallback_docs = retriever.invoke(question)
        docs = [doc for doc in fallback_docs if not is_noise_chunk(doc.page_content)][:top_k]

    return docs


def ingest_paths(paths: list[Path]) -> IngestResponse:
    if vectorstore is None:
        raise HTTPException(status_code=500, detail="向量库未初始化")
    if not paths:
        raise HTTPException(status_code=400, detail="未找到可导入的 PDF 文件")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    all_chunks = []
    ok_files: list[str] = []

    for path in paths:
        if path.suffix.lower() != ".pdf":
            continue
        if not path.exists():
            continue

        loader = PyPDFLoader(str(path))
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        chunks = [chunk for chunk in chunks if not is_noise_chunk(chunk.page_content)]

        for idx, chunk in enumerate(chunks):
            chunk.metadata["source"] = str(path)
            chunk.metadata["chunk_id"] = idx

        all_chunks.extend(chunks)
        ok_files.append(str(path))

    if not all_chunks:
        raise HTTPException(status_code=400, detail="PDF 文件解析后没有可写入的文本")

    batch_size = 20
    total = len(all_chunks)
    print(f"[ingest] start embedding/write total_chunks={total}, files={len(ok_files)}")

    try:
        for i in range(0, total, batch_size):
            batch = all_chunks[i : i + batch_size]
            vectorstore.add_documents(batch)
            print(
                f"[ingest] progress chunks={min(i + batch_size, total)}/{total}"
            )
    except BadRequestError as exc:
        message = str(exc)
        if "Arrearage" in message:
            raise HTTPException(
                status_code=402,
                detail=(
                    "Embedding 调用被拒绝：账号状态异常（Arrearage/欠费）。"
                    "请先在对应模型平台恢复账户状态后重试。"
                ),
            ) from exc
        raise HTTPException(status_code=400, detail=f"Embedding 请求失败: {message}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"写入向量库失败: {exc}") from exc
    print("[ingest] done")
    return IngestResponse(inserted_chunks=len(all_chunks), files=ok_files)


@app.on_event("startup")
def startup_event() -> None:
    global startup_error
    try:
        ensure_ready()
        auto_ingest = os.getenv("AUTO_INGEST_ON_STARTUP", "false").lower() == "true"
        if auto_ingest:
            default_paths = normalize_paths([])
            if default_paths:
                try:
                    ingest_paths(default_paths)
                except Exception as exc:  # noqa: BLE001
                    startup_error = f"自动入库失败: {exc}"
    except HTTPException as exc:
        startup_error = str(exc.detail)


@app.get("/health")
def health() -> dict[str, str]:
    if startup_error:
        return {"status": "degraded", "error": startup_error}
    return {"status": "ok"}


@app.post("/api/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    ensure_ready()
    return ingest_paths(normalize_paths(payload.paths))


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    ensure_ready()
    if chat_llm is None:
        raise HTTPException(status_code=500, detail="模型未初始化")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    docs = pick_relevant_docs(question, payload.top_k)
    if not docs:
        return ChatResponse(answer="未检索到有效上下文，请换一个更具体的问题，或补充更高质量文档。", sources=[])
    context = "\n\n".join(doc.page_content for doc in docs)

    messages = [
        SystemMessage(
            content=(
                "你是一个RAG问答助手。请只基于给定上下文回答；"
                "如果上下文不足，请明确说不知道，不要编造。"
            )
        ),
        HumanMessage(
            content=(
                f"问题：{question}\n\n"
                f"上下文：\n{context}\n\n"
                "请给出简洁、准确的中文回答。"
            )
        ),
    ]

    try:
        resp = chat_llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc

    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    return ChatResponse(answer=answer, sources=build_sources(docs))


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    ensure_ready()
    if chat_llm is None:
        raise HTTPException(status_code=500, detail="模型未初始化")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    docs = pick_relevant_docs(question, payload.top_k)
    if not docs:
        def empty_stream():
            yield f"data: {json.dumps({'type': 'token', 'content': '未检索到有效上下文，请换一个更具体的问题，或补充更高质量文档。'}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            empty_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    context = "\n\n".join(doc.page_content for doc in docs)
    sources = build_sources(docs)

    messages = [
        SystemMessage(
            content=(
                "你是一个RAG问答助手。请只基于给定上下文回答；"
                "如果上下文不足，请明确说不知道，不要编造。"
            )
        ),
        HumanMessage(
            content=(
                f"问题：{question}\n\n"
                f"上下文：\n{context}\n\n"
                "请给出简洁、准确的中文回答。"
            )
        ),
    ]

    def _chunk_to_text(chunk: Any) -> str:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    def event_stream():
        full_text = ""
        try:
            for chunk in chat_llm.stream(messages):
                token = _chunk_to_text(chunk)
                if not token:
                    continue
                full_text += token
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            if not full_text.strip():
                fallback_msg = chat_llm.invoke(messages)
                fallback_text = fallback_msg.content if isinstance(fallback_msg.content, str) else ""
                if fallback_text.strip():
                    yield f"data: {json.dumps({'type': 'token', 'content': fallback_text}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
