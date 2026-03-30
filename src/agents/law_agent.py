# coding: utf-8
"""
美国法律对话 Agent 模块

核心职责：
  1. 封装 LangChain ReAct Agent，驱动 LLM 完成意图识别和工具调用
  2. 通过 LangGraph InMemorySaver 实现多会话、多轮对话记忆隔离
  3. 以异步生成器形式流式输出 token，供 SSE 端点实时推送
  4. 通过 TokenUsageTracker 追踪每轮对话的 token 消耗

设计选型说明：
  - 使用 langchain.agents.create_agent（而非 langgraph.prebuilt.create_react_agent）
    原因：create_agent 是 LangChain 提供的高层封装，在 create_react_agent 基础上
    额外处理了 system prompt 注入、callbacks 传播和工具调用/回答路由，
    与 medicine-ai-assistant 项目保持一致的架构风格。
  - 使用 httpx.Client(trust_env=False) 绕过系统代理，
    防止本机代理设置干扰对 Qwen API 的直连请求。
  - 开启 stream_options.include_usage，使 Qwen 在流式最后一个 chunk 中
    附带 token 用量数据（input_tokens / output_tokens）。

对话流程：
  用户中文输入
    → Agent 分析意图，决定调用哪个法律工具
    → 工具返回上下文（当前为占位，未来接 RAG）
    → LLM 生成中文回答（含英文法律原文引用）
    → 逐 token 流式推送给调用方
    → 流结束后，token 用量写入 TokenUsageTracker
"""
import logging
import time
import uuid
from typing import AsyncIterator

import httpx
from pydantic import SecretStr
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver

from src.config.config import (
    ACTIVE_API_KEY,
    ACTIVE_API_BASE,
    ACTIVE_MODEL_NAME,
    ACTIVE_TEMPERATURE,
    ACTIVE_MAX_TOKENS,
    ACTIVE_TIMEOUT,
    ACTIVE_EXTRA_BODY,
    ACTIVE_PROXY,
    ACTIVE_LLM_PROVIDER,
    MAX_TOOL_CALLS_PER_TURN,
)
from src.prompts.law_prompts import SYSTEM_PROMPT
from src.tools.law_tools import ALL_TOOLS

logger = logging.getLogger(__name__)

# 工具英文名 → 前端中文显示名称映射
_TOOL_DISPLAY_NAMES: dict[str, str] = {
    "search_contract_case_law": "合同法判例",
    "search_commercial_case_law": "商法/破产判例",
    "search_regulatory_case_law": "消费者保护/宪法判例",
    "search_contract_statutes": "合同法条文",
    "search_ca_statutes": "加州法规条文",
    "search_federal_statutes": "联邦法规/美国宪法",
}


def _preview(text: str, limit: int = 100) -> str:
    """将长文本截断为指定长度的单行预览，用于日志记录，避免日志刷屏。"""
    text = str(text).replace("\n", " ").strip()
    return text if len(text) <= limit else f"{text[:limit]}..."


# ─── Token 消耗追踪器 ──────────────────────────────────────────────────────────

class TokenUsageTracker(BaseCallbackHandler):
    """
    LLM 调用 token 消耗追踪器（LangChain Callback 实现）。

    通过继承 BaseCallbackHandler 并实现 on_llm_start / on_llm_end 等钩子，
    在每次 LLM 调用前后自动触发，记录 token 消耗数据。

    token 统计统一由 _parse_token_usage() 通过事件流处理，
    on_llm_end 仅记录日志，不累加 token，避免双计数。

    Attributes:
        call_count:            本次服务启动以来的 LLM 调用总次数
        total_tokens:          累计消耗的 token 总数（输入 + 输出）
        last_prompt_tokens:    最近一次 LLM 调用的输入 token 数
        last_completion_tokens:最近一次 LLM 调用的输出 token 数
        _seen_run_ids:         已处理过 usage 的 run_id 集合（用于事件流去重）
    """

    def __init__(self) -> None:
        self.call_count: int = 0
        self.total_tokens: int = 0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self._seen_run_ids: set[str] = set()

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        """LLM 调用开始时触发，记录调用次数和 prompt 预览日志。"""
        self.call_count += 1
        logger.info(
            "[LLM] 第%d次调用开始 | 提示词数=%d | 预览=%s",
            self.call_count,
            len(prompts or []),
            _preview(prompts[0] if prompts else ""),
        )

    def on_llm_end(self, response, **kwargs) -> None:
        """
        LLM 调用结束时触发，仅记录日志，不累加 token。
        token 统计统一由 _parse_token_usage() 通过事件流处理，
        避免 callback 路径和事件流路径双重累加。
        """
        logger.info("[LLM] 第%d次调用结束", self.call_count)

    def on_tool_start(self, serialized, input_str, **kwargs) -> None:
        """工具调用开始时触发，记录工具名称和输入内容。"""
        logger.info(
            "[工具] 开始调用: %s | 输入: %s",
            serialized.get("name", ""),
            _preview(input_str),
        )

    def on_tool_end(self, output, **kwargs) -> None:
        """工具调用结束时触发，记录输出长度和内容预览。"""
        logger.info("[工具] 调用完成 | 输出长度=%d | 预览=%s", len(str(output)), _preview(output))

    def get_usage(self) -> dict:
        """
        返回当前追踪器的 token 用量快照。

        Returns:
            包含 prompt_tokens / completion_tokens / session_total 的字典
        """
        return {
            "prompt_tokens": self.last_prompt_tokens,
            "completion_tokens": self.last_completion_tokens,
            "session_total": self.total_tokens,
        }


# ─── LawAgent ─────────────────────────────────────────────────────────────────

class LawAgent:
    """
    美国法律对话 Agent。

    对外提供两个主要接口：
      - new_thread_id()：创建新会话，返回 UUID 字符串
      - astream_tokens()：异步流式生成回答 token

    内部依赖：
      - create_agent：构建 ReAct Agent 图（含工具调用能力）
      - InMemorySaver：为每个 thread_id 独立维护对话历史
      - TokenUsageTracker：追踪 token 消耗，供服务层计算本轮用量差值
    """

    def __init__(self) -> None:
        """初始化 Agent，构建 LLM 客户端、token 追踪器和 LangGraph 图。"""
        t0 = time.perf_counter()
        logger.info("[LawAgent] 初始化中...")

        # 初始化 token 追踪器（全局单例，服务生命周期内持续累计）
        self.tracker = TokenUsageTracker()
        # 初始化多轮记忆存储（进程内存，服务重启后清空）
        self._checkpointer = InMemorySaver()
        # 构建 LangChain Agent 图
        self._build_agent()

        logger.info(
            "[LawAgent] 就绪 | 提供商=%s | 模型=%s | 代理=%s | 工具=%s | 耗时=%.2fs",
            ACTIVE_LLM_PROVIDER,
            ACTIVE_MODEL_NAME,
            ACTIVE_PROXY or "无",
            [t.name for t in ALL_TOOLS],
            time.perf_counter() - t0,
        )

    def _build_agent(self) -> None:
        """
        构建 ChatOpenAI 客户端并创建 ReAct Agent 图。

        关键配置：
          - callbacks=[self.tracker]：将 token 追踪器注册为回调
          - trust_env=False：httpx 不读取系统代理环境变量，直连 Qwen API
          - enable_thinking=False：关闭 Qwen 的推理链，减少无效输出
          - include_usage=True：要求 API 在流式最后一个 chunk 返回 token 用量
        """
        # 根据代理配置决定 httpx 客户端参数：
        #   - Gemini 中转需要走本地代理（ACTIVE_PROXY 有值）
        #   - Qwen 直连阿里云，trust_env=False 防止系统代理干扰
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
            callbacks=[self.tracker],
            http_client=http_client,
            extra_body=ACTIVE_EXTRA_BODY,
        )
        # create_agent：LangChain 高层封装，在 ReAct 基础上处理 system prompt 注入
        # 和 checkpointer 绑定，返回可直接调用 astream_events 的编译图
        self.graph = create_agent(
            model=llm,
            tools=ALL_TOOLS,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self._checkpointer,
        )

    def _parse_token_usage(self, event: dict) -> None:
        """
        从 astream_events 的事件中解析 token 用量，更新 tracker。

        通过 run_id 去重，确保同一次 LLM 调用只计数一次
        （on_chat_model_stream 和 on_chat_model_end 可能都携带 usage）。

        优先尝试 usage_metadata（LangChain 0.3+ 标准字段），
        失败后回退到 response_metadata.token_usage（OpenAI 兼容格式）。

        Args:
            event: astream_events 返回的单个事件字典
        """
        try:
            data = event.get("data", {})
            obj = data.get("output") or data.get("chunk")
            if obj is None:
                return

            p = c = 0

            # 路径一：usage_metadata（LangChain 0.3+）
            um = getattr(obj, "usage_metadata", None)
            if um:
                p = um.get("input_tokens", 0)
                c = um.get("output_tokens", 0)

            # 路径二：response_metadata.token_usage（OpenAI 兼容格式）
            if not p and not c:
                rm = getattr(obj, "response_metadata", {}) or {}
                tu = rm.get("token_usage") or rm.get("usage", {})
                if tu:
                    p = tu.get("prompt_tokens", 0)
                    c = tu.get("completion_tokens", 0)

            if not (p or c):
                return

            # 用 run_id 去重：同一次 LLM 调用的 stream 和 end 事件只计一次
            run_id = event.get("run_id", "")
            if run_id and run_id in self.tracker._seen_run_ids:
                return
            if run_id:
                self.tracker._seen_run_ids.add(run_id)

            self.tracker.last_prompt_tokens = p
            self.tracker.last_completion_tokens = c
            self.tracker.total_tokens += p + c
            logger.info(
                "[LawAgent] Token用量 | run_id=%s | 输入=%d 输出=%d 累计=%d",
                run_id[:8] if run_id else "n/a",
                p, c, self.tracker.total_tokens,
            )
        except Exception as exc:
            logger.debug("[LawAgent] Token用量解析失败: %s", exc)

    def new_thread_id(self) -> str:
        """
        生成并返回一个新的会话 ID（UUID4 格式字符串）。
        每个会话 ID 对应 InMemorySaver 中独立的对话历史存储。
        """
        tid = str(uuid.uuid4())
        logger.info("[LawAgent] 新会话 | thread_id=%s", tid)
        return tid

    @property
    def tool_names(self) -> list[str]:
        """返回当前 Agent 已注册的所有工具名称列表。"""
        return [t.name for t in ALL_TOOLS]

    def get_token_usage(self) -> dict:
        """返回 tracker 当前的 token 用量快照（委托给 TokenUsageTracker）。"""
        return self.tracker.get_usage()

    async def astream_tokens(
        self,
        user_message: str,
        thread_id: str,
    ) -> AsyncIterator[str]:
        """
        异步流式生成用户问题的回答 token。

        通过 astream_events（LangChain v2 事件流）监听图的执行过程：
          - on_chat_model_stream：捕获 LLM 输出的文本 chunk，逐个 yield
          - on_chat_model_end：解析 token 用量
          - on_tool_start：向前端推送"正在查询数据库"的提示文本

        工具调用的 chunk（tool call JSON）content 为空字符串，
        通过 `if chunk.content` 过滤，不会被错误推送到前端。

        Args:
            user_message: 用户输入的中文问题
            thread_id:    会话 ID，InMemorySaver 依此隔离对话历史

        Yields:
            LLM 回答的文本 token 或工具调用提示字符串
        """
        # recursion_limit 限制 LangGraph 图的最大执行步数
        # 设为较大的固定值（50），给予 Agent 充分的推理和工具调用空间，
        # 避免复杂问题因步数不足而中断。实际 token 消耗由 LLM 自身控制。
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 50,
        }
        t0 = time.perf_counter()
        chunk_count = 0      # 累计推送的文本 chunk 数量
        tool_call_count = 0  # 本轮工具调用次数

        logger.info(
            "[LawAgent] 流式开始 | thread_id=%s | 消息长度=%d | 预览=%s",
            thread_id, len(user_message), _preview(user_message, 80),
        )

        try:
            async for event in self.graph.astream_events(
                {"messages": [("user", user_message)]},
                config=config,
                version="v2",  # 使用 LangChain astream_events v2 协议
            ):
                kind = event.get("event", "")

                if kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    if chunk:
                        # 每个 chunk 都尝试解析 token 用量（Qwen 在最后一个 chunk 附带）
                        self._parse_token_usage(event)
                        # 只有非空 content 才是真正的回答文本（工具调用 chunk 的 content 为空）
                        if hasattr(chunk, "content") and chunk.content:
                            chunk_count += 1
                            yield chunk.content

                elif kind == "on_chat_model_end":
                    # 流结束事件，再次尝试解析 token 用量作为兜底
                    self._parse_token_usage(event)

                elif kind == "on_tool_start":
                    tool_call_count += 1
                    tool_name = event.get("name", "")
                    display_name = _TOOL_DISPLAY_NAMES.get(tool_name, tool_name)

                    if tool_call_count > MAX_TOOL_CALLS_PER_TURN:
                        # 超出硬上限，记录警告但不阻断流（Agent 内部仍会执行，
                        # 但不再向前端推送"正在查询"提示，减少用户等待感知）
                        logger.warning(
                            "[LawAgent] 工具调用 #%d 超出限制 %d | %s | thread_id=%s",
                            tool_call_count, MAX_TOOL_CALLS_PER_TURN, tool_name, thread_id,
                        )
                        continue

                    logger.info(
                        "[LawAgent] 工具调用 #%d/%d | %s | thread_id=%s",
                        tool_call_count, MAX_TOOL_CALLS_PER_TURN, tool_name, thread_id,
                    )
                    yield f"\n\n> 正在查询 **{display_name}** 数据库...\n\n"

        except Exception as exc:
            logger.error(
                "[LawAgent] 流式错误 | thread_id=%s | %s",
                thread_id, exc, exc_info=True,
            )
            # 向前端推送错误提示，避免前端一直等待
            yield "\n\n[系统错误，请重试]"
        finally:
            # 无论是否出错，都记录本轮流式输出的统计信息
            logger.info(
                "[LawAgent] 流式完成 | thread_id=%s | 文本块=%d | 工具调用=%d | 耗时=%.2fs",
                thread_id, chunk_count, tool_call_count, time.perf_counter() - t0,
            )
