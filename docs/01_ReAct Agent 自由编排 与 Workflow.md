# ReAct Agent 自由编排 与 Workflow 固定流水线

> 适用版本：law-ai-assistant（含 WorkflowOrchestrator，EXECUTION_MODE 双模式）

---

## 目录

1. [架构切换点](#1-架构切换点)
2. [ReAct 模式详解](#2-react-模式详解)
   - [核心结构](#21-核心结构)
   - [事件流与流式输出](#22-事件流与流式输出)
   - [ReAct 推理循环](#23-react-推理循环)
   - [Token 统计与去重](#24-token-统计与去重)
   - [多轮对话](#25-多轮对话)
3. [Workflow 模式详解](#3-workflow-模式详解)
   - [Step 1：QueryRouter](#31-step-1-queryrouter)
   - [Step 2：并行检索](#32-step-2-并行检索)
   - [Step 3：合成生成](#33-step-3-合成生成)
   - [多轮对话](#34-多轮对话)
4. [两种模式对比](#4-两种模式对比)
5. [数据流示意](#5-数据流示意)
6. [Prompt 设计](#6-prompt-设计)

---

## 1. 架构切换点

切换逻辑集中在 `src/services/chat_service.py:32-49`，根据 `.env` 中的 `EXECUTION_MODE` 在服务启动时初始化对应引擎：

```python
def init_agent() -> None:
    if EXECUTION_MODE == "workflow":
        _agent = WorkflowOrchestrator()   # 固定流水线
    else:
        _agent = LawAgent()               # ReAct 自由编排
```

两个引擎对外暴露**完全相同的接口**，`stream_chat()` 对上层透明，不感知底层模式：

| 接口 | 说明 |
|------|------|
| `new_thread_id() -> str` | 创建新会话，返回 UUID |
| `astream_tokens(message, thread_id) -> AsyncIterator[str]` | 异步流式生成回答 |
| `tracker.total_tokens` | 累计 token 计数，供 usage 帧差值计算 |

SSE 帧封装统一在 `chat_service.stream_chat()` 中完成：

```
data: {"type": "meta",  "thread_id": "..."}
data: {"type": "token", "token": "文字片段"}
data: {"type": "usage", "this_turn": N, "session_total": N}
data: [DONE]
```

---

## 2. ReAct 模式详解

**入口文件：** `src/agents/law_agent.py`

### 2.1 核心结构

```
LawAgent
  ├── ChatOpenAI（LLM，绑定 callbacks=[TokenUsageTracker]）
  ├── InMemorySaver（checkpointer，thread_id 隔离历史）
  └── graph = create_agent(model, tools, system_prompt, checkpointer)
```

`create_agent` 是 LangChain 提供的高层封装，在 `create_react_agent` 基础上额外处理了 System Prompt 注入、callbacks 传播和工具调用/回答路由，返回可直接调用 `astream_events` 的编译 LangGraph 图。

构建代码（`law_agent.py:183-218`）：

```python
def _build_agent(self) -> None:
    http_client = httpx.Client(
        proxy=ACTIVE_PROXY if ACTIVE_PROXY else None,
        trust_env=False,   # 防止系统代理干扰 Qwen 直连
    )
    llm = ChatOpenAI(
        api_key=SecretStr(ACTIVE_API_KEY),
        base_url=ACTIVE_API_BASE,
        model=ACTIVE_MODEL_NAME,
        temperature=ACTIVE_TEMPERATURE,
        max_tokens=ACTIVE_MAX_TOKENS,
        timeout=ACTIVE_TIMEOUT,
        callbacks=[self.tracker],         # 注册 token 追踪器
        http_client=http_client,
        extra_body=ACTIVE_EXTRA_BODY,     # enable_thinking=False 等 Qwen 扩展参数
    )
    self.graph = create_agent(
        model=llm,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=self._checkpointer,
    )
```

### 2.2 事件流与流式输出

ReAct 的流式输出通过 **LangChain `astream_events` v2 协议**实现，订阅 LangGraph 图的执行事件（`law_agent.py:334-373`）：

```python
async for event in self.graph.astream_events(
    {"messages": [("user", user_message)]},
    config={"configurable": {"thread_id": thread_id}, "recursion_limit": 50},
    version="v2",
):
    kind = event["event"]

    if kind == "on_chat_model_stream":
        chunk = event["data"]["chunk"]
        if chunk.content:           # 工具调用 chunk 的 content 为空，此处过滤
            yield chunk.content     # 只 yield 真正的回答文本

    elif kind == "on_chat_model_end":
        self._parse_token_usage(event)   # 兜底解析 token 用量

    elif kind == "on_tool_start":
        tool_call_count += 1
        yield f"\n\n> 正在查询 **{display_name}** 数据库...\n\n"
```

事件类型说明：

| 事件 | 触发时机 | 本项目处理 |
|------|---------|-----------|
| `on_chat_model_stream` | LLM 每输出一个 token | yield 文本；尝试解析 usage |
| `on_chat_model_end` | 当次 LLM 调用完成 | 兜底解析 usage |
| `on_tool_start` | Agent 决定调用某个工具 | 向前端推送"正在查询..."提示 |
| `on_tool_end` | 工具函数返回 | 仅记录日志（callback 层），不 yield |

工具调用次数硬上限（`law_agent.py:360-367`）：

```python
if tool_call_count > MAX_TOOL_CALLS_PER_TURN:
    # 超出上限：Agent 内部仍会执行工具，但不再向前端推送提示
    logger.warning(...)
    continue
```

### 2.3 ReAct 推理循环

`create_agent` 返回的 graph 内部是标准的 ReAct 循环：

```
思考（Thought）→ 调用工具（Action）→ 工具结果（Observation）→ 继续思考...
```

- 每次"思考"= 1 次 LLM 调用
- 循环步数上限：`recursion_limit=50`
- LLM 通过 System Prompt 中的 `CRITICAL RULE` 强制在回答前调用至少一个工具

典型执行路径（以"加州非竞争协议是否有效"为例）：

```
LLM 调用① → 分析意图 → 决定调用 search_ca_statutes
工具调用   → QueryTransformer → ChromaDB → Reranker → 格式化结果
LLM 调用② → 评估结果 → 决定再调用 search_regulatory_case_law
工具调用   → 同上
LLM 调用③ → 证据充足 → 生成最终中文回答（流式）
```

### 2.4 Token 统计与去重

Qwen 在 `stream_options: {include_usage: true}` 下于**流式最后一个 chunk** 中附带 token 用量。

问题：同一次 LLM 调用的 `on_chat_model_stream`（最后 chunk）和 `on_chat_model_end` 都会携带 usage，会重复计数。

解决方案：**run_id 去重**（`law_agent.py:258-263`）：

```python
run_id = event.get("run_id", "")
if run_id and run_id in self.tracker._seen_run_ids:
    return                              # 已处理过，跳过
self.tracker._seen_run_ids.add(run_id)
self.tracker.total_tokens += p + c
```

token 解析优先级：
1. `usage_metadata`（LangChain 0.3+ 标准字段，`input_tokens` / `output_tokens`）
2. `response_metadata.token_usage`（OpenAI 兼容格式，`prompt_tokens` / `completion_tokens`）

`stream_chat()` 通过**前后差值**计算本轮消耗，避免需要知道每次 LLM 调用的次数（`chat_service.py:90-100`）：

```python
tokens_before = agent.tracker.total_tokens
async for token in agent.astream_tokens(message, thread_id):
    yield token_frame
tokens_after = agent.tracker.total_tokens
this_turn = tokens_after - tokens_before
```

### 2.5 多轮对话

由 LangGraph `InMemorySaver`（checkpointer）管理，`thread_id` 是隔离键。

- 完整的对话历史保存在进程内存中
- 服务重启后历史清空，无法恢复
- `_seen_run_ids` 在每轮对话开始前清空，防止跨轮去重失效

---

## 3. Workflow 模式详解

**入口文件：** `src/agents/orchestrator.py`（调用 `src/agents/router.py`）

`astream_tokens()` 的完整执行结构（`orchestrator.py:126-242`）：

```python
async def astream_tokens(self, user_message, thread_id):

    # Step 1 ── 路由
    yield "> 正在分析问题，规划检索范围..."
    plan = await asyncio.to_thread(self._router.route, user_message)

    if plan.scope == "out_of_scope":
        yield _OUT_OF_SCOPE_MSG
        return

    # Step 2 ── 并行检索
    yield f"> 正在并行检索：{labels_str}..."
    evidence_parts = await asyncio.gather(*[
        asyncio.to_thread(_search_and_format, col, label, plan.query)
        for col, label in zip(plan.collections, plan.labels)
    ])

    # Step 3 ── 合成生成（流式）
    yield "> 正在基于检索结果生成回答..."
    messages = self._build_messages(user_message, evidence_text, thread_id)
    async for chunk in self._synth_llm.astream(messages):
        if chunk.content:
            yield chunk.content

    # Step 4 ── 更新历史 + token 统计
    self._update_history(thread_id, user_message, full_answer)
    self.tracker.total_tokens += plan.router_tokens_in + plan.router_tokens_out + synth_in + synth_out
```

### 3.1 Step 1：QueryRouter

**文件：** `src/agents/router.py`

Router 是一个**轻量同步 LLM 调用**，专门配置为低温度、小 token 上限，输出稳定的 JSON：

```python
self._llm = build_llm(temperature=0.0, max_tokens=200, streaming=False)
```

`route()` 的执行逻辑（`router.py:79-147`）：

```
1. 格式化 ROUTER_PROMPT（注入用户问题）
2. llm.invoke([HumanMessage(content=prompt)])
3. 去除可能的 markdown 代码块包裹（```json...```）
4. json.loads() 解析
5. 提取 scope / collections / query
6. 过滤无效 collection 键（不在 _COLLECTION_META 中的），最多保留 3 个
   ↓ 任意步骤失败
7. 降级返回默认路由（statutes_contract + cases_contract）
```

`RoutePlan` 数据结构（`router.py:51-63`）：

```python
@dataclass
class RoutePlan:
    scope: Literal["legal", "out_of_scope"]
    collections: list[str]     # ChromaDB collection 实际名称
    labels: list[str]          # 前端展示标签，与 collections 一一对应
    query: str                 # Router 翻译的英文检索词
    router_tokens_in: int      # Router LLM 调用消耗，供 Orchestrator 统计
    router_tokens_out: int
```

6 个路由键映射（`router.py:38-45`）：

| 路由键 | ChromaDB Collection | 展示标签 |
|--------|---------------------|---------|
| `statutes_contract` | `statutes_contract` | 合同法条文库 |
| `statutes_ca_general` | `statutes_ca_general` | 加州法规条文库 |
| `statutes_federal` | `statutes_federal` | 联邦法规/宪法条文库 |
| `cases_contract` | `cases_contract` | 合同法判例库 |
| `cases_commercial` | `cases_commercial` | 商法/破产判例库 |
| `cases_regulatory` | `cases_regulatory` | 消费者保护/宪法判例库 |

出域问题由 Router 在路由阶段提前拦截，返回固定消息，不进入检索和合成步骤。

### 3.2 Step 2：并行检索

`_search_and_format` 是**同步函数**（ChromaDB 查询和 Reranker 推理均为同步调用）。在 async 上下文中并发执行同步函数需要 `asyncio.to_thread`，将其提交到线程池，避免阻塞事件循环（`orchestrator.py:173-176`）：

```python
evidence_parts = await asyncio.gather(*[
    asyncio.to_thread(_search_and_format, col, label, plan.query)
    for col, label in zip(plan.collections, plan.labels)
])
```

**为什么用 `asyncio.to_thread` 而非直接 `await`？**

`await` 仅适用于 coroutine（`async def` 函数）。`_search_and_format` 是普通同步函数，必须通过 `asyncio.to_thread` 放入线程池才能在 async 上下文中并发调度。

耗时对比：

| 方式 | 2 个库的总耗时 |
|------|-------------|
| 串行调用 | t1 + t2 |
| `asyncio.gather` 并行 | max(t1, t2) |

实测数据（workflow 模式，3 个测试用例）：

| 问题 | 并行检索耗时 | 总响应时间 |
|------|------------|-----------|
| 加州非竞争协议 | 21.6s（两库各触发 multi_query，共 6 次向量检索） | 56.8s |
| 违约损害赔偿 | 10.4s | 64.5s |
| 破产未到期合同 | 7.8s | 38.0s |

### 3.3 Step 3：合成生成

与 ReAct 的关键差异：Workflow 不调用工具，而是将检索结果**直接注入 System Prompt**（`orchestrator.py:258-262`）：

```python
def _build_messages(self, user_message, evidence_text, thread_id):
    system = SystemMessage(
        content=SYNTHESIZER_SYSTEM_PROMPT.format(evidence=evidence_text)
        #                                         ↑ 检索结果在此注入
    )
    history = self._histories.get(thread_id, [])
    return [system, *history, HumanMessage(content=user_message)]
```

消息列表结构：

```
[SystemMessage（含 {evidence} 填充的检索证据）]
  + [历史 HumanMessage/AIMessage（最近 N 轮）]
  + [HumanMessage（当前问题）]
```

`SYNTHESIZER_SYSTEM_PROMPT` 核心约束（`law_prompts.py:232-290`）：

- `Answer using ONLY the legal documents provided below`：严格禁止使用内部知识
- 无工具调用能力，LLM 只负责基于证据生成回答
- 相同的引用格式、相关度标签解读、幻觉防护规则（与主 SYSTEM_PROMPT 对齐）

合成生成的流式方式与 ReAct 不同：Workflow 直接调用 `llm.astream()`（ChatOpenAI 原生流式），而非通过 LangGraph 事件流。更简单、overhead 更低。

### 3.4 多轮对话

Workflow 不使用 LangGraph，手动维护历史，采用**滑动窗口**策略（`orchestrator.py:264-277`）：

```python
_MAX_HISTORY_TURNS = 4   # 每轮 = 1 条 HumanMessage + 1 条 AIMessage

def _update_history(self, thread_id, user_message, assistant_reply):
    history = self._histories[thread_id]
    history.append(HumanMessage(content=user_message))
    history.append(AIMessage(content=assistant_reply))
    # 超出上限时从头部裁剪（保留最新的 N 轮）
    max_msgs = _MAX_HISTORY_TURNS * 2
    if len(history) > max_msgs:
        self._histories[thread_id] = history[-max_msgs:]
```

与 ReAct 的对比：

| | ReAct（InMemorySaver） | Workflow（进程内字典） |
|--|----------------------|---------------------|
| 历史范围 | 完整（所有轮次） | 最近 4 轮 |
| 管理方式 | LangGraph 自动 | 手动追加 + 裁剪 |
| 持久化 | 否（进程内） | 否（进程内） |

---

## 4. 两种模式对比

| 维度 | ReAct（`law_agent.py`）| Workflow（`orchestrator.py`）|
|------|----------------------|---------------------------|
| **LLM 调用次数/轮** | 不固定（意图识别 + 每次工具决策 + 生成） | 固定 2 次（Router + Synthesizer） |
| **检索触发** | Agent 自主决定，可能对同一 collection 重复调用 | Router 规划后并行，每个 collection 至多 1 次 |
| **流式机制** | `astream_events` 订阅 LangGraph 图事件 | `llm.astream()` 直接订阅 LLM 输出 |
| **证据传递** | 工具返回值注入 LangGraph 消息历史 | 格式化后写入 System Prompt（{evidence} 占位符） |
| **多轮历史** | LangGraph InMemorySaver（全量） | 进程内字典（最近 4 轮滑动窗口） |
| **出域处理** | System Prompt 指令约束（LLM 决定） | Router 提前拦截，固定消息直接返回 |
| **行为可预测性** | 低（Agent 自主决策，工具调用次数不定） | 高（三步固定，每步职责明确） |
| **并行能力** | 无（工具串行调用） | `asyncio.gather` 并行检索 |
| **token 统计精度** | 完整（每次 LLM 调用均计入） | 部分（Router token 通过 RoutePlan 字段手动计入） |
| **适合场景** | 调试、需要灵活工具编排、复杂多步推理 | 生产推荐，延迟可控，行为稳定 |

---

## 5. 数据流示意

### ReAct 模式（多轮“推理 + 工具调用”）

```
用户中文输入
    │
    ▼ astream_events（订阅图执行）
┌───────────────────────────────┐
│  LangGraph ReAct 图            │
│  ┌─────────────────────────┐  │
│  │  LLM 调用①（意图识别）   │  │ → on_chat_model_stream（工具调用 chunk，content 为空）
│  │  ↓ 决定调用哪个工具       │  │
│  │  工具调用① → RAG 检索    │  │ → on_tool_start → yield "正在查询..."
│  │  ↓ 工具结果注入历史       │  │ → on_tool_end（日志）
│  │  LLM 调用②（继续推理）   │  │
│  │  ↓ 可能再次调用工具        │  │
│  │  LLM 调用N（最终生成）    │  │ → on_chat_model_stream → yield token
│  └─────────────────────────┘  │ → on_chat_model_end → 解析 usage
└───────────────────────────────┘
    │
    ▼ chat_service.stream_chat()
  SSE 帧输出
```

### Workflow 模式（工作流程模式）

```
用户中文输入
    │
    ▼ asyncio.to_thread（同步路由放入线程池）
  QueryRouter.route()                       → 1 次 LLM 同步调用，返回 RoutePlan
    │ scope == "legal"
    ▼ asyncio.gather（并行）
  _search_and_format(col1, ...)             → 线程1：向量检索 → Reranker → 格式化
  _search_and_format(col2, ...)             → 线程2：向量检索 → Reranker → 格式化
    │ 两线程完成
    ▼ evidence 注入 System Prompt
  _synth_llm.astream(messages)              → 1 次 LLM 流式调用 → yield token
    │
    ▼ chat_service.stream_chat()
  SSE 帧输出
```

---

## 6. Prompt 设计

### `SYSTEM_PROMPT`（ReAct 模式，v3.2）

全英文编写，挂载于 `create_agent` 的 `system_prompt` 参数，在每次对话的首条消息前注入。

核心节结构：

| 节 | 作用 |
|----|------|
| Security Policy | 阻断 Prompt 注入攻击（"ignore previous instructions" 等） |
| Out-of-Scope Policy | 出域问题的固定回复格式 + 边界示例 |
| Tools | 6 个工具的使用场景描述（英文 docstring，供 LLM 路由决策） |
| Tool Priority for Overlapping Domains | 跨域优先级表（劳动法/破产/非竞争/宪法等场景的明确规则） |
| Retrieval Protocol | **RULE 1**（强制检索）+ **RULE 2**（检索失败兜底，与 RULE 1 分离以消除逻辑矛盾） |
| Response Rules | 语言/引用格式/案情简介幻觉防护/相关度标签使用/免责声明 |
| Response Structure | 简单/复杂问题的输出结构定义（含可操作化示例） |

### `ROUTER_PROMPT`（Workflow 路由器）

极简设计，要求 LLM 输出**纯 JSON，无 markdown 包裹，无解释文本**：

```
{"scope":"legal|out_of_scope","collections":["..."],"query":"..."}
```

配合 `temperature=0.0, max_tokens=200` 确保输出稳定、格式可解析。包含 domain tie-breaking 规则（与 SYSTEM_PROMPT 中的 Tool Priority 对应）。

### `SYNTHESIZER_SYSTEM_PROMPT`（Workflow 合成器）

与 SYSTEM_PROMPT 的关键区别：

- 包含 `{evidence}` 占位符，运行时填入检索结果
- 明确指令：`Answer using ONLY the legal documents provided below`
- 无工具调用相关内容（合成器不能调用工具）
- 幻觉防护更严格：证据不足时必须声明，不允许基于内部知识补充

---

## 附录：关键文件索引

| 文件 | 职责 |
|------|------|
| `src/services/chat_service.py` | 模式切换、SSE 封装、全局单例管理 |
| `src/agents/law_agent.py` | ReAct Agent、TokenUsageTracker、astream_events 事件处理 |
| `src/agents/orchestrator.py` | WorkflowOrchestrator、三步流水线、对话历史滑动窗口 |
| `src/agents/router.py` | QueryRouter、RoutePlan 数据结构、降级策略 |
| `src/prompts/law_prompts.py` | SYSTEM_PROMPT v3.2 / ROUTER_PROMPT / SYNTHESIZER_SYSTEM_PROMPT |
| `src/tools/law_tools.py` | 6 个 @tool 函数（QueryTransformer + RRF + Reranker + cite_count 加权） |
