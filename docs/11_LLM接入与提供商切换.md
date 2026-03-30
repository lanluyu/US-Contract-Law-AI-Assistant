# LLM 接入与提供商切换

> 模块位置：`src/config/config.py`、`src/core/llm.py`、`src/agents/law_agent.py`、`src/agents/orchestrator.py`、`src/agents/router.py`、`src/rag/query_transformer.py`

## 概述

项目支持 **Qwen（通义千问）** 和 **Gemini** 两个 LLM 提供商，通过统一的 OpenAI 兼容接口接入。切换提供商只需修改 `.env` 中的 `ACTIVE_LLM_PROVIDER` 值并重启服务，业务层代码无需任何改动。

### 架构设计原则

```
.env (ACTIVE_LLM_PROVIDER=qwen|gemini)
  ↓
config.py (ACTIVE_* 统一接口)
  ↓
core/llm.py (build_llm 工厂) ← 轻量调用（Router / QueryTransformer）
  ↓
agents/ (ChatOpenAI 直构建)   ← 主生成调用（LawAgent / Orchestrator）
```

**核心设计**：`config.py` 中的 `ACTIVE_*` 系列常量是唯一的提供商抽象层。上层模块只导入 `ACTIVE_*`，永远不直接引用 `QWEN_*` 或 `GEMINI_*` 常量。

---

## 提供商配置

### Qwen（默认）

| 配置项 | 值 | 说明 |
|-------|---|------|
| `QWEN_API_BASE` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 阿里云 DashScope OpenAI 兼容端点 |
| `QWEN_MODEL_NAME` | `qwen3.5-plus` | 当前使用的 Qwen 模型 |
| `QWEN_TEMPERATURE` | `0.3` | 较低温度，保证法律回答的稳定性 |
| `QWEN_MAX_TOKENS` | `8000` | 足够容纳复杂法律问答的长回答 |
| `QWEN_TIMEOUT` | `60` | 超时秒数 |
| 代理 | 不需要 | 直连阿里云，`ACTIVE_PROXY=""` |

Qwen 特有的 `extra_body` 参数：

```python
# src/config/config.py:47-50
QWEN_EXTRA_BODY = {
    "enable_thinking": False,        # 关闭推理链，减少无效输出
    "stream_options": {"include_usage": True},  # 流式返回 token 用量
}
```

### Gemini（中转）

| 配置项 | 值 | 说明 |
|-------|---|------|
| `GEMINI_API_BASE` | `https://new.wuxuai.com/v1` | 第三方中转服务的 OpenAI 兼容端点 |
| `GEMINI_MODEL_NAME` | `[渠道2]满血gemini-2.5-pro-preview-06-05` | 中转渠道的模型标识 |
| `GEMINI_TEMPERATURE` | `0.3` | 与 Qwen 保持一致 |
| `GEMINI_MAX_TOKENS` | `8000` | 与 Qwen 保持一致 |
| `GEMINI_TIMEOUT` | `60` | 与 Qwen 保持一致 |
| 代理 | 需要 | 通过 `LLM_PROXY` 配置本地代理访问中转服务 |

Gemini 的 `extra_body` 参数：

```python
# src/config/config.py:60-62
GEMINI_EXTRA_BODY = {
    "stream_options": {"include_usage": True},  # 流式返回 token 用量
}
# 注意：Gemini 中转无 enable_thinking 参数
```

---

## ACTIVE_* 统一接口

`config.py` 中根据 `ACTIVE_LLM_PROVIDER` 的值将对应提供商的配置映射到统一名称（`src/config/config.py:69-94`）：

```python
ACTIVE_LLM_PROVIDER = os.getenv("ACTIVE_LLM_PROVIDER", "qwen").lower().strip()

if ACTIVE_LLM_PROVIDER == "gemini":
    ACTIVE_API_KEY     = GEMINI_API_KEY
    ACTIVE_API_BASE    = GEMINI_API_BASE
    ACTIVE_MODEL_NAME  = GEMINI_MODEL_NAME
    ACTIVE_TEMPERATURE = GEMINI_TEMPERATURE
    ACTIVE_MAX_TOKENS  = GEMINI_MAX_TOKENS
    ACTIVE_TIMEOUT     = GEMINI_TIMEOUT
    ACTIVE_EXTRA_BODY  = GEMINI_EXTRA_BODY
    ACTIVE_PROXY       = LLM_PROXY       # Gemini 需要代理
else:
    ACTIVE_API_KEY     = QWEN_API_KEY
    ACTIVE_API_BASE    = QWEN_API_BASE
    ACTIVE_MODEL_NAME  = QWEN_MODEL_NAME
    ACTIVE_TEMPERATURE = QWEN_TEMPERATURE
    ACTIVE_MAX_TOKENS  = QWEN_MAX_TOKENS
    ACTIVE_TIMEOUT     = QWEN_TIMEOUT
    ACTIVE_EXTRA_BODY  = QWEN_EXTRA_BODY
    ACTIVE_PROXY       = ""              # Qwen 直连
```

### 统一接口列表

| 常量 | 说明 |
|------|------|
| `ACTIVE_API_KEY` | API 密钥 |
| `ACTIVE_API_BASE` | 端点 URL |
| `ACTIVE_MODEL_NAME` | 模型名称 |
| `ACTIVE_TEMPERATURE` | 生成温度 |
| `ACTIVE_MAX_TOKENS` | 最大输出 token |
| `ACTIVE_TIMEOUT` | 超时时间（秒） |
| `ACTIVE_EXTRA_BODY` | 提供商特有参数（OpenAI SDK `extra_body`） |
| `ACTIVE_PROXY` | HTTP 代理地址（空字符串 = 不使用） |

---

## 两种 LLM 构建路径

项目中存在两种 LLM 客户端构建方式，分别服务于不同的调用场景。

### 路径一：build_llm() 工厂函数

位于 `src/core/llm.py:65-97`，用于**轻量级、同步的辅助调用**。

```python
def build_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or QWEN_MODEL_NAME,
        api_key=QWEN_API_KEY,
        base_url=QWEN_API_BASE,
        temperature=temperature if temperature is not None else QWEN_TEMPERATURE,
        max_tokens=max_tokens or QWEN_MAX_TOKENS,
        timeout=QWEN_TIMEOUT,
        streaming=streaming,
        extra_body={"enable_thinking": False},
    )
```

**使用场景**：

| 调用方 | 参数覆盖 | 说明 |
|-------|---------|------|
| `QueryRouter.__init__()` | `temperature=0.0, max_tokens=200` | 路由决策，要求输出稳定的 JSON |
| `QueryTransformer._call_llm()` | `temperature=0.0, max_tokens=400` | 查询变换，要求输出稳定的 JSON |

**当前局限**：`build_llm()` 硬编码使用 `QWEN_*` 配置，未走 `ACTIVE_*` 统一接口。这意味着即使 `ACTIVE_LLM_PROVIDER=gemini`，Router 和 QueryTransformer 仍然使用 Qwen。这是有意为之的设计选择——轻量辅助调用对稳定性要求高，Qwen 的 JSON 输出能力经过充分验证。

### 路径二：直接构建 ChatOpenAI

位于 `src/agents/law_agent.py:183-218` 和 `src/agents/orchestrator.py:94-109`，用于**主生成调用**（流式回答生成）。

```python
# src/agents/law_agent.py:196-209
http_client = httpx.Client(
    proxy=ACTIVE_PROXY if ACTIVE_PROXY else None,
    trust_env=False,
)
llm = ChatOpenAI(
    api_key=SecretStr(ACTIVE_API_KEY),
    base_url=ACTIVE_API_BASE,
    model=ACTIVE_MODEL_NAME,
    temperature=ACTIVE_TEMPERATURE,
    max_tokens=ACTIVE_MAX_TOKENS,
    timeout=ACTIVE_TIMEOUT,
    callbacks=[self.tracker],          # Token 追踪器
    http_client=http_client,           # 自定义 httpx 客户端
    extra_body=ACTIVE_EXTRA_BODY,
)
```

**使用场景**：

| 调用方 | 说明 |
|-------|------|
| `LawAgent._build_agent()` | ReAct Agent 的主 LLM（工具调用 + 回答生成） |
| `WorkflowOrchestrator._build_llm()` | Workflow 模式的合成生成 LLM |

---

## 网络代理与 httpx 配置

### 问题背景

开发环境中系统级代理（`http_proxy=127.0.0.1:7890`）可能干扰对阿里云 Qwen API 的直连请求。同时，Gemini 中转服务又需要通过代理才能访问。

### 解决方案

通过自定义 `httpx.Client` 精确控制每个 LLM 客户端的代理行为：

```python
# src/agents/law_agent.py:196-199
http_client = httpx.Client(
    proxy=ACTIVE_PROXY if ACTIVE_PROXY else None,  # Gemini 有代理，Qwen 无
    trust_env=False,                                 # 不读取系统环境变量中的代理设置
)
```

| 配置 | Qwen | Gemini |
|------|------|--------|
| `ACTIVE_PROXY` | `""`（空字符串） | `"http://127.0.0.1:7890"` |
| `trust_env` | `False` | `False` |
| 实际行为 | 直连阿里云 | 通过本地代理访问中转 |

**关键点**：`trust_env=False` 是防御性设置。即使系统环境变量中存在 `http_proxy`，httpx 也不会自动使用它。代理行为完全由 `proxy` 参数显式控制。

---

## Token 统计体系

项目在两个层面追踪 Token 消耗。

### 层面一：core/llm.py 的 LLMStats

全局统计器，记录所有通过 `astream_chat()` 的调用（当前未被主流程使用，保留为扩展点）：

```python
# src/core/llm.py:33-45
class LLMStats:
    total_calls: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_errors: int = 0
```

### 层面二：Agent 级别的精细追踪

#### ReAct 模式 — TokenUsageTracker

`src/agents/law_agent.py:77-143`，通过 LangChain Callback 机制追踪：

- 注册为 `ChatOpenAI` 的 callback handler
- `on_llm_start`：记录调用次数
- `on_llm_end`：记录日志（不累加 token，避免双计数）
- Token 累加统一由 `_parse_token_usage()` 通过 astream_events 事件流处理

```python
# src/agents/law_agent.py:220-274
def _parse_token_usage(self, event: dict) -> None:
    # 路径一：usage_metadata（LangChain 0.3+）
    um = getattr(obj, "usage_metadata", None)
    if um:
        p = um.get("input_tokens", 0)
        c = um.get("output_tokens", 0)

    # 路径二：response_metadata.token_usage（OpenAI 兼容）
    if not p and not c:
        rm = getattr(obj, "response_metadata", {}) or {}
        tu = rm.get("token_usage") or rm.get("usage", {})
```

- 通过 `run_id` 去重，确保同一次 LLM 调用的 stream 和 end 事件只计一次
- 兼容两种 token 报告路径（LangChain 标准 / OpenAI 兼容格式）

#### Workflow 模式 — _TokenTracker

`src/agents/orchestrator.py:59-72`，轻量计数器：

```python
class _TokenTracker:
    total_tokens: int = 0
    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
```

Token 来源：
- **Router**：从 `RoutePlan.router_tokens_in / router_tokens_out` 获取
- **Synthesizer**：从 `chunk.usage_metadata` 获取（Qwen 在最后一个 stream chunk 附带）
- **合计**：`turn_in = router_in + synth_in`，`turn_out = router_out + synth_out`

### Token 统计传递给前端

`chat_service.py` 在每轮对话前后取快照计算差值（`src/services/chat_service.py:90-110`）：

```python
tokens_before = agent.tracker.total_tokens
# ... 流式输出 ...
tokens_after = agent.tracker.total_tokens
this_turn = tokens_after - tokens_before
```

通过 SSE usage 帧推送给前端：

```json
{"type": "usage", "this_turn": 1234, "session_total": 5678,
 "prompt_tokens": 800, "completion_tokens": 434}
```

---

## enable_thinking 参数

Qwen 系列模型支持 `enable_thinking` 参数控制推理链（思考过程）输出：

```python
# src/config/config.py:48
"enable_thinking": False  # 关闭推理链
```

### 为什么关闭？

| 维度 | 开启 | 关闭 |
|------|------|------|
| 输出 | 先输出推理过程，再输出最终回答 | 直接输出最终回答 |
| Token 消耗 | 约 2-3x | 1x |
| 延迟 | 显著增加 | 正常 |
| 适用性 | 数学推理、代码生成 | 法律问答（System Prompt 已包含充分的指令引导） |

对于本项目的法律问答场景，System Prompt v3.2 已经提供了详细的推理指引（工具选择优先级、回答结构模板等），无需模型额外输出推理过程。

---

## stream_options.include_usage

```python
"stream_options": {"include_usage": True}
```

该参数要求 API 在流式输出的**最后一个 chunk** 中附带 token 用量数据。两个提供商均支持此参数（通过 OpenAI 兼容接口）。

没有此参数时，流式模式下无法获取 token 统计，只能通过非流式 `invoke()` 的 response 获取。

---

## 提供商切换操作

### 切换步骤

1. 修改 `.env` 文件：
   ```env
   ACTIVE_LLM_PROVIDER=gemini
   # 确保 GEMINI_API_KEY 和 LLM_PROXY 已配置
   ```

2. 重启服务（配置在启动时加载，运行时不可热切换）

### 注意事项

| 事项 | 说明 |
|------|------|
| Router / QueryTransformer | 始终使用 Qwen（`build_llm()` 硬编码），不受 `ACTIVE_LLM_PROVIDER` 影响 |
| 代理配置 | 切换到 Gemini 时确保 `LLM_PROXY` 已配置且代理服务可用 |
| `extra_body` 差异 | Qwen 有 `enable_thinking`，Gemini 没有；由 `ACTIVE_EXTRA_BODY` 自动处理 |
| 未知 provider 值 | 回退到 Qwen（`else` 分支处理） |

---

## 各调用点 LLM 参数汇总

| 调用点 | 模块 | temperature | max_tokens | streaming | 提供商 |
|-------|------|------------|-----------|-----------|-------|
| ReAct Agent 主 LLM | `law_agent.py` | ACTIVE_TEMPERATURE (0.3) | ACTIVE_MAX_TOKENS (8000) | 是（astream_events） | ACTIVE |
| Workflow Synthesizer | `orchestrator.py` | ACTIVE_TEMPERATURE (0.3) | ACTIVE_MAX_TOKENS (8000) | 是（astream） | ACTIVE |
| QueryRouter | `router.py` | 0.0 | 200 | 否 | Qwen (build_llm) |
| QueryTransformer | `query_transformer.py` | 0.0 | 400 | 否 | Qwen (build_llm) |

### 设计意图

- **主生成**（Agent / Synthesizer）：temperature=0.3 平衡创造性与稳定性，max_tokens=8000 容纳长回答，走 ACTIVE 配置支持切换
- **辅助调用**（Router / Transformer）：temperature=0.0 确保 JSON 输出确定性，小 max_tokens 减少开销，固定 Qwen 保证稳定性

---

## 扩展新提供商

如需接入第三个 LLM 提供商，只需：

1. 在 `config.py` 中添加 `NEW_PROVIDER_*` 系列配置常量
2. 在 `ACTIVE_*` 映射逻辑中增加 `elif ACTIVE_LLM_PROVIDER == "new_provider":` 分支
3. 确保新提供商的 API 端点兼容 OpenAI Chat Completion 接口格式

不需要修改 `agents/`、`services/`、`tools/` 等业务层代码。
