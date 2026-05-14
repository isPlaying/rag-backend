# LangChain + Chroma + PDF RAG (Streaming API)

这是一个可直接联调前端的 RAG 后端：
- `POST /api/ingest`：解析 PDF 并写入 Chroma
- `POST /api/chat`：普通问答
- `POST /api/chat/stream`：SSE 流式问答（`text/event-stream`）

核心实现见 [app.py](/Users/user/Desktop/rag-be/app.py)。

## 1. 安装与启动

```bash
cd /Users/user/Desktop/rag-be
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 9000 --reload
```

健康检查：

```bash
curl http://127.0.0.1:9000/health
```

## 2. 环境变量说明

`.env` 示例见 [.env.example](/Users/user/Desktop/rag-be/.env.example)。

- `LLM_*`：负责生成回答（Qwen / DeepSeek / 其他 OpenAI 兼容）
- `EMBEDDING_*`：负责向量化
- `EMBEDDING_MODEL` 留空：自动使用本地免费 embedding（`LOCAL_EMBEDDING_MODEL`）
- `CHROMA_DIR`：向量库存储目录
- `AUTO_INGEST_ON_STARTUP=true`：启动时自动扫描 `data/` 并入库

## 3. 导入 PDF

把 PDF 放在 `data/`（支持递归子目录），然后调用：

```bash
curl -X POST http://127.0.0.1:9000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths":["data"]}'
```

也可以不传路径（默认扫描 `data/` 和 `data/pdfs/`）：

```bash
curl -X POST http://127.0.0.1:9000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{}'
```

## 4. 问答接口

普通问答：

```bash
curl -X POST http://127.0.0.1:9000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"这个 PDF 的主要内容是什么？","top_k":8}'
```

流式问答：

```bash
curl -N -X POST http://127.0.0.1:9000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"请总结第 4 章","top_k":8}'
```

说明：
- `top_k` 默认是 `8`，不传也可用
- 前端字段名是 `top_k`，不是 `topK`

## 5. 前端流式调用（React/Fetch）

`/api/chat/stream` 是 `POST + SSE`，建议使用 `fetch + ReadableStream`：

```ts
const res = await fetch("http://127.0.0.1:9000/api/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "总结文档", top_k: 8 }),
});

const reader = res.body!.getReader();
const decoder = new TextDecoder("utf-8");
let buffer = "";

while (true) {
  const { value, done } = await reader.read();
  if (done) break;

  buffer += decoder.decode(value, { stream: true });
  const events = buffer.split(/\r?\n\r?\n/);
  buffer = events.pop() || "";

  for (const event of events) {
    const line = event.split(/\r?\n/).find((l) => l.startsWith("data: "));
    if (!line) continue;
    const payload = line.slice(6).trim();
    if (!payload || payload === "[DONE]") continue;
    const data = JSON.parse(payload);
    // data.type: token | sources | error
  }
}
```

## 6. 什么时候要重建向量库

只需重启（无需清库）：
- 只改 `top_k`
- 只改 prompt、流式返回、检索后处理逻辑

需要重建（清空旧库或切换 `CHROMA_DIR`）：
- 改了 embedding 模型
- 从云端 embedding 切到本地 embedding（或反过来）
- 改了切片参数并希望新规则真正生效到历史数据

常见错误：
- `Collection expecting embedding with dimension ...`：旧库维度与新 embedding 不一致，换新 `CHROMA_DIR` 后重新 ingest。

## 7. Docker（可选）

```bash
docker build -t rag-be:latest .
docker run --rm -p 9000:9000 --env-file .env rag-be:latest
```
