import os
import json
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


def build_rag_components() -> tuple[RetrievalQA, ChatOpenAI, VectorStoreRetriever]:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("QWEN_MODEL", "qwen-plus")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")

    if not api_key:
        raise ValueError("缺少 OPENAI_API_KEY，请先配置 .env")

    loader = TextLoader("data/knowledge.txt", encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return qa_chain, llm, retriever


app = FastAPI(title="LangChain RAG API", version="0.1.0")

# Demo 阶段直接放开，方便本地前端调用。生产环境请改成白名单域名。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

qa_chain: Optional[RetrievalQA] = None
chat_llm: Optional[ChatOpenAI] = None
rag_retriever: Optional[VectorStoreRetriever] = None
startup_error: Optional[str] = None


@app.on_event("startup")
def startup_event() -> None:
    global qa_chain, chat_llm, rag_retriever, startup_error
    try:
        qa_chain, chat_llm, rag_retriever = build_rag_components()
        startup_error = None
    except Exception as exc:  # noqa: BLE001
        # 保持服务可启动，便于排障；真实请求时再返回具体错误
        qa_chain, chat_llm, rag_retriever = None, None, None
        startup_error = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    if startup_error:
        return {"status": "degraded", "error": startup_error}
    return {"status": "ok"}


def ensure_ready() -> None:
    global qa_chain, chat_llm, rag_retriever, startup_error
    if qa_chain is not None and chat_llm is not None and rag_retriever is not None:
        return
    try:
        qa_chain, chat_llm, rag_retriever = build_rag_components()
        startup_error = None
    except Exception as exc:  # noqa: BLE001
        startup_error = str(exc)
        raise HTTPException(
            status_code=503,
            detail=f"RAG 初始化失败，请检查 OPENAI_BASE_URL/API Key/网络连通性。原始错误: {exc}",
        ) from exc


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    global qa_chain

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    ensure_ready()
    if qa_chain is None:
        raise HTTPException(status_code=500, detail="服务未初始化完成")

    try:
        result: dict[str, Any] = qa_chain.invoke({"query": question})
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc

    answer = str(result.get("result", ""))
    source_docs = result.get("source_documents", [])
    sources = [doc.page_content[:200].replace("\n", " ") for doc in source_docs]

    return ChatResponse(answer=answer, sources=sources)


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    global chat_llm, rag_retriever

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    ensure_ready()
    if chat_llm is None or rag_retriever is None:
        raise HTTPException(status_code=500, detail="服务未初始化完成")

    docs = rag_retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    sources = [doc.page_content[:200].replace("\n", " ") for doc in docs]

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

            # 某些兼容实现可能流式阶段不返回可见文本，这里做一次非流式兜底
            if not full_text.strip():
                fallback_msg = chat_llm.invoke(messages)
                fallback_text = ""
                if isinstance(getattr(fallback_msg, "content", ""), str):
                    fallback_text = fallback_msg.content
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
