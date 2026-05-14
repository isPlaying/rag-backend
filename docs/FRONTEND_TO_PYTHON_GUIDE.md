# 前端开发者指南：当前 RAG 项目链路与 Python 学习地图

## 1. 先建立一张“现在版本”的心智图

- 向量库：`Chroma`（持久化目录由 `CHROMA_DIR` 控制）
- 文档输入：`PDF`（`/api/ingest` 导入）
- 生成模型：`LLM_*`（可配 Qwen / DeepSeek / 其他 OpenAI 兼容）
- 向量模型：`EMBEDDING_*`（可独立配置）
- 免费测试模式：当 `EMBEDDING_MODEL` 为空时，自动回退到本地 `HuggingFaceEmbeddings`
- 流式接口：`POST /api/chat/stream`，返回 `text/event-stream`

核心代码入口：
- API 服务：[app.py](/Users/user/Desktop/rag-be/app.py)
- 说明文档：[README.md](/Users/user/Desktop/rag-be/README.md)

---

## 2. 真实请求链路（前端最关心）

## 2.1 启动链路

`uvicorn app:app --port 9000` 启动后：
1. `startup_event()` 触发。
2. `ensure_ready()` 初始化核心组件。
3. `build_core_components()` 完成：
   - 加载 `.env`（`load_settings()`）
   - 创建 `ChatOpenAI`（LLM）
   - 创建 Embedding（云端或本地回退）
   - 创建 `Chroma` 向量库对象

如果初始化失败，`/health` 返回 `degraded`。

## 2.2 入库链路：`POST /api/ingest`

1. 前端传 `paths`（可选；不传则默认递归扫描 `data/`）。
2. `normalize_paths()` 解析目录与文件路径。
3. `ingest_paths()` 处理每个 PDF：
   - `PyPDFLoader` 读取文档
   - `RecursiveCharacterTextSplitter` 切块
   - `is_noise_chunk()` 过滤噪声块
   - 分批写入 Chroma（带进度日志）
4. 返回：
   - `inserted_chunks`
   - `files`

## 2.3 普通问答：`POST /api/chat`

1. 前端传 `question`，可选 `top_k`（默认 8）。
2. `pick_relevant_docs()` 先多召回，再过滤噪声并截断。
3. 拼接上下文到 prompt，调用 LLM。
4. 返回：
   - `answer`
   - `sources`（含 `source#page` 片段）

## 2.4 流式问答：`POST /api/chat/stream`

1. 同样先检索 `docs`。
2. `chat_llm.stream(messages)` 持续输出 token。
3. 服务端以 SSE 格式返回：
   - `type=token`
   - `type=sources`
   - `[DONE]`

注意：
- 这是 `POST + text/event-stream`，前端应使用 `fetch + ReadableStream`。
- 不是浏览器原生 `EventSource`（原生 `EventSource` 只支持 `GET`）。

---

## 3. 前端联调最常见误区

## 3.1 “curl 有数据，Chrome EventStream 面板为空”

这是你已经遇到过的典型问题。排查顺序：
1. 先看控制台用 `reader.read()` 是否收到 chunk。
2. 再看 Network Response 是否有 `data: ...`。
3. 最后再看 EventStream 面板（它不是唯一真相）。

结论：业务判断以“前端代码是否读到 chunk”为准。

## 3.2 向量维度冲突

报错示例：`Collection expecting embedding with dimension of 1024, got 512`

原因：你切换了 embedding 模型，但复用了旧向量库目录。  
解决：切换 `CHROMA_DIR` 或清空旧库后重建。

## 3.3 模型不支持

报错示例：`Unsupported model ... for OpenAI compatibility mode`

原因：把 rerank/vl 模型当成 embedding 用了。  
解决：换成真正的文本 embedding 模型，或直接用本地 embedding 回退模式。

---

## 4. 前端可直接复用的接口契约

## 4.1 导入 PDF

```http
POST /api/ingest
Content-Type: application/json

{
  "paths": ["data"]
}
```

## 4.2 普通问答

```http
POST /api/chat
Content-Type: application/json

{
  "question": "这个 PDF 的核心内容是什么？",
  "top_k": 8
}
```

## 4.3 流式问答

```http
POST /api/chat/stream
Content-Type: application/json

{
  "question": "请总结文档第 4 章",
  "top_k": 8
}
```

---

## 5. 通过这个项目学 Python（前端映射版）

## 5.1 类型与模型（像 TypeScript 接口）

看这里：
- `class ChatRequest(BaseModel)`
- `class ChatResponse(BaseModel)`
- `class IngestRequest(BaseModel)`

这和前端里定义 `type`/`interface` 的作用很像：约束输入输出结构。

## 5.2 模块级状态（像单例服务）

```python
chat_llm: Optional[ChatOpenAI] = None
vectorstore: Optional[Chroma] = None
```

这相当于 Node 服务里把连接池挂在模块级变量，避免每次请求重建。

## 5.3 异常路径设计（像后端错误中间件）

项目里大量用 `HTTPException(status_code=..., detail=...)`。  
你可以把它理解为“明确地把业务错误转成 HTTP 协议层语义”。

## 5.4 生成器与流式（前端最值钱的知识点）

```python
def event_stream():
    yield f"data: ...\n\n"
```

`yield` 的体验可以类比 JS 的 async iterator：每次产出一段，就被前端流式消费一段。

## 5.5 列表推导（高频语法）

```python
docs = [doc for doc in fallback_docs if not is_noise_chunk(doc.page_content)][:top_k]
```

等价 JS：
```ts
const docs = fallbackDocs.filter(doc => !isNoiseChunk(doc.page_content)).slice(0, topK);
```

---

## 6. 建议的学习与改造顺序

1. 先把链路跑熟：
   - `ingest -> chat -> chat/stream`
2. 读这几个函数：
   - `load_settings`
   - `build_core_components`
   - `ingest_paths`
   - `pick_relevant_docs`
   - `chat_stream`
3. 做三次低风险改动练手：
   - 把默认 `top_k` 从 8 改 10
   - 调整 `chunk_size/chunk_overlap`
   - 调整 `is_noise_chunk` 策略

---

## 7. 本地联调清单（每次排障按这个来）

1. `GET /health` 是否 `ok`
2. `/api/ingest` 是否 `inserted_chunks > 0`
3. `/api/chat` 是否有 `answer + sources`
4. `/api/chat/stream` 是否有 `token -> sources -> [DONE]`

---

## 8. 什么时候要清空向量库，什么时候只重启

这是最容易混淆、但最关键的运维知识点。

## 8.1 只重启即可生效（通常不需要清库）

下面这些改动，重启后会立即影响“查询行为”，一般不需要清空 `CHROMA_DIR`：
- `top_k` 默认值调整（如 8 改 10）
- 检索后处理逻辑调整（如 `pick_relevant_docs` 过滤策略）
- LLM prompt 文案调整
- 流式输出格式、前端解析逻辑调整

原因：这些属于“检索/生成阶段”的逻辑，不改已有向量本身。

## 8.2 必须重建库（清空或换新目录）

下面这些改动会影响“向量本体”，必须重新 ingest：
- Embedding 模型切换（最典型）
- 从云端 embedding 切到本地 embedding，或反过来
- 向量维度变化（如从 1024 维到 512 维）
- 你希望新的切片规则真正作用于库（`chunk_size/chunk_overlap` 变化）
- 文档清洗策略发生较大变化（例如新增噪声页过滤并希望历史数据也应用）

原因：向量库里存的是“旧切片 + 旧模型”生成的向量；只重启不会重算它们。

## 8.3 推荐操作方式（比直接删库更稳）

与其每次都 `rm -rf`，更推荐切换新目录做版本化：
1. 修改 `.env`：`CHROMA_DIR=./chroma_db_v2`
2. 重启服务
3. 执行 `/api/ingest` 重建
4. 验证通过后再决定是否删除旧目录

这样可以随时回滚到旧库。

## 8.4 快速判断口诀

- 你改的是“问法/检索策略/输出格式” => 只重启。
- 你改的是“embedding/切片/文档清洗” => 重建库。

如果你想继续升级，我们下一步最值得做的是：给前端补一个“导入进度 UI”，把后端的 ingest 分批进度显示出来。
