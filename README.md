# LangChain + RAG + Qwen 最小 Demo

## 1. 创建虚拟环境（推荐）

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

> 本示例按 OpenAI 兼容接口调用 Qwen（DashScope 兼容端点）

## 4. 运行

### 4.1 命令行模式（CLI）

```bash
python main.py
```

输入问题测试，例如：
- `RAG 的最小链路包括哪些步骤？`
- `LangChain 一般如何组织 RAG 流程？`

### 4.2 API 模式（给前端调用）

```bash
uvicorn app:app --host 0.0.0.0 --port 9000 --reload
```

接口：
- `GET /health`
- `POST /api/chat`
- `POST /api/chat/stream`（SSE 流式）

请求体示例：

```json
{
  "question": "RAG 的最小链路包括哪些步骤？"
}
```

返回示例：

```json
{
  "answer": "......",
  "sources": ["片段1...", "片段2..."]
}
```

前端 `fetch` 示例：

```js
const res = await fetch("http://127.0.0.1:9000/api/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "什么是RAG？" }),
});
const data = await res.json();
console.log(data);
```

前端流式示例（`/api/chat/stream`）：

```js
const res = await fetch("http://127.0.0.1:9000/api/chat/stream", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "什么是RAG？" }),
});

const reader = res.body.getReader();
const decoder = new TextDecoder("utf-8");
let buffer = "";
let fullText = "";

while (true) {
  const { value, done } = await reader.read();
  if (done) break;

  buffer += decoder.decode(value, { stream: true });
  const events = buffer.split("\n\n");
  buffer = events.pop() || "";

  for (const event of events) {
    if (!event.startsWith("data: ")) continue;
    const payload = event.slice(6).trim();

    if (payload === "[DONE]") {
      console.log("done", fullText);
      continue;
    }

    const data = JSON.parse(payload);
    if (data.type === "token") {
      fullText += data.content;
      // 这里把 fullText 渲染到页面
    } else if (data.type === "sources") {
      console.log("sources", data.sources);
    } else if (data.type === "error") {
      console.error(data.message);
    }
  }
}
```

## 5. 业界主流实践

- 开发：`venv`/`uv` 做依赖隔离
- 协作：锁定依赖版本（requirements 或 lockfile）
- 生产：Docker 容器化部署

## 6. Docker 部署

### 6.1 构建镜像

```bash
docker build -t rag-be:latest .
```

### 6.2 启动容器

```bash
docker run --rm -p 9000:9000 --env-file .env rag-be:latest
```

启动后访问：
- `http://127.0.0.1:9000/health`
- `http://127.0.0.1:9000/api/chat`
- `http://127.0.0.1:9000/api/chat/stream`
