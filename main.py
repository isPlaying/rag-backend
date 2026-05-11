import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA


def build_qa_chain() -> RetrievalQA:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("QWEN_MODEL", "qwen-plus")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")

    if not api_key:
        raise ValueError("缺少 OPENAI_API_KEY，请先配置 .env")

    # 1) 加载文档
    loader = TextLoader("data/knowledge.txt", encoding="utf-8")
    docs = loader.load()

    # 2) 切分文档
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)

    # 3) 向量化（使用 OpenAI 兼容 Embeddings 接口）
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=api_key,
        base_url=base_url,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )

    # 4) 构建向量库
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 5) 初始化 Qwen 聊天模型
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )

    # 6) 构建检索问答链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    return qa_chain


def main() -> None:
    qa_chain = build_qa_chain()

    print("RAG demo 已启动。输入问题，输入 quit 退出。")
    while True:
        question = input("\n你问: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            print("已退出。")
            break
        if not question:
            continue

        result = qa_chain.invoke({"query": question})
        print("\n回答:")
        print(result["result"])

        print("\n参考片段:")
        for i, doc in enumerate(result["source_documents"], start=1):
            snippet = doc.page_content.replace("\n", " ")
            print(f"{i}. {snippet[:120]}...")


if __name__ == "__main__":
    main()
