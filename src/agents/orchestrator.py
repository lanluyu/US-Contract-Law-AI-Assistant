# coding: utf-8
"""
工作流编排器（WorkflowOrchestrator）

替代自由 ReAct 的固定三步工作流：
  Step 1  QueryRouter   —— 一次轻量 LLM 调用，确定检索哪些 collection
  Step 2  并行检索       —— asyncio.gather 同时检索所有目标 collection
  Step 3  AnswerSynthesizer —— 一次主生成，基于检索结果输出最终中文回答

与 LawAgent（ReAct 模式）的接口完全兼容：
  - new_thread_id() → str
  - astream_tokens(user_message, thread_id) → AsyncIterator[str]
  - tracker.total_tokens（供 chat_service 计算本轮 token 差值）

对话历史管理：
  使用进程内字典存储每个会话的最近 N 轮消息（HumanMessage / AIMessage），
  在合成阶段作为上下文传入 LLM，维持多轮对话能力。
"""
import asyncio
import logging
import time
import uuid
from collections import defaultdict
from typing import AsyncIterator, Optional

import httpx
from pydantic import SecretStr
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI

from src.agents.router import RoutePlan, get_router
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
)
from src.prompts.law_prompts import SYNTHESIZER_SYSTEM_PROMPT
from src.tools.law_tools import _search_and_format

logger = logging.getLogger(__name__)

# 出域固定回复（与 System Prompt v3.2 保持一致）
_OUT_OF_SCOPE_MSG = (
    "抱歉，我是美国法律专业助手，目前仅能回答与美国法律相关的问题"
    "（合同法、商法、消费者保护法、宪法、破产法等）。"
    "您的问题超出了我的专业范围，建议咨询相关领域的专家。"
)

# 每个会话最多保留的历史轮数（每轮 = 1条用户消息 + 1条助手消息）
_MAX_HISTORY_TURNS = 4


class _TokenTracker:
    """
    Token 计数器，供 chat_service 计算本轮差值和分项用量。

    与 LawAgent.TokenUsageTracker 接口兼容：
      - total_tokens：累计消耗（router + synthesis 合计）
      - last_prompt_tokens：最近一轮的输入 token（router in + synthesis in）
      - last_completion_tokens：最近一轮的输出 token（router out + synthesis out）
    """

    def __init__(self) -> None:
        self.total_tokens: int = 0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0


class WorkflowOrchestrator:
    """
    固定工作流编排器：Router → 并行检索 → Synthesizer。

    对外接口与 LawAgent 完全一致，可通过 EXECUTION_MODE 开关切换。
    """

    def __init__(self) -> None:
        t0 = time.perf_counter()
        logger.info("[编排器] 初始化中 | 模式=workflow | 提供商=%s | 模型=%s",
                    ACTIVE_LLM_PROVIDER, ACTIVE_MODEL_NAME)

        self._router = get_router()
        self._synth_llm = self._build_llm()
        self._histories: dict[str, list[BaseMessage]] = defaultdict(list)
        self.tracker = _TokenTracker()

        logger.info("[编排器] 初始化完成 | 耗时=%.2fs", time.perf_counter() - t0)

    def _build_llm(self) -> ChatOpenAI:
        """构建合成生成 LLM（与 LawAgent 使用相同的 ACTIVE_* 配置）。"""
        http_client = httpx.Client(
            proxy=ACTIVE_PROXY if ACTIVE_PROXY else None,
            trust_env=False,
        )
        return ChatOpenAI(
            api_key=SecretStr(ACTIVE_API_KEY),
            base_url=ACTIVE_API_BASE,
            model=ACTIVE_MODEL_NAME,
            temperature=ACTIVE_TEMPERATURE,
            max_tokens=ACTIVE_MAX_TOKENS,
            timeout=ACTIVE_TIMEOUT,
            http_client=http_client,
            extra_body=ACTIVE_EXTRA_BODY,
        )

    def new_thread_id(self) -> str:
        """生成新会话 ID（UUID4），与 LawAgent 接口一致。"""
        tid = str(uuid.uuid4())
        logger.info("[编排器] 新会话 | thread_id=%s", tid)
        return tid

    @property
    def tool_names(self) -> list[str]:
        """兼容 LawAgent 接口，workflow 模式不使用 ReAct 工具。"""
        return []

    def get_token_usage(self) -> dict:
        """返回当前 token 用量快照。"""
        return {"session_total": self.tracker.total_tokens}

    async def astream_tokens(
        self,
        user_message: str,
        thread_id: str,
    ) -> AsyncIterator[str]:
        """
        固定工作流的异步流式生成接口，与 LawAgent.astream_tokens() 完全兼容。

        流程：
          1. QueryRouter 路由（~2s）
          2. asyncio.gather 并行检索所有目标 collection
          3. 构建包含 evidence 的 synthesis prompt
          4. LLM 流式生成最终回答
          5. 更新会话历史 + token 统计

        向前端推送的状态提示格式与 LawAgent 保持一致（markdown blockquote）。
        """
        t0 = time.perf_counter()
        logger.info(
            "[编排器] 流式开始 | thread_id=%s | 消息长度=%d | 预览=%s",
            thread_id, len(user_message), user_message[:80],
        )

        # ── Step 1: 路由 ──────────────────────────────────────────────────────
        yield "\n\n> 正在分析问题，规划检索范围...\n\n"
        try:
            plan: RoutePlan = await asyncio.to_thread(self._router.route, user_message)
        except Exception as exc:
            logger.error("[编排器] 路由失败: %s", exc, exc_info=True)
            yield "\n\n[系统错误：路由失败，请重试]"
            return

        if plan.scope == "out_of_scope":
            logger.info("[编排器] 域外问题，直接返回提示 | thread_id=%s", thread_id)
            yield _OUT_OF_SCOPE_MSG
            return

        # ── Step 2: 并行检索 ─────────────────────────────────────────────────
        labels_str = "、".join(plan.labels)
        yield f"\n\n> 正在并行检索：**{labels_str}**...\n\n"
        logger.info(
            "[编排器] 开始并行检索 | collections=%s | 查询=%s | thread_id=%s",
            plan.labels, plan.query, thread_id,
        )

        try:
            t_search = time.perf_counter()
            evidence_parts: list[str] = await asyncio.gather(*[
                asyncio.to_thread(_search_and_format, col, label, plan.query)
                for col, label in zip(plan.collections, plan.labels)
            ])
            logger.info(
                "[编排器] 并行检索完成 | %d 个库 | 耗时=%.2fs | thread_id=%s",
                len(plan.collections), time.perf_counter() - t_search, thread_id,
            )
        except Exception as exc:
            logger.error("[编排器] 检索失败: %s", exc, exc_info=True)
            yield "\n\n[系统错误：检索失败，请重试]"
            return

        # 合并所有检索结果
        evidence_text = "\n\n".join(
            f"### 来源：{label}\n{part}"
            for label, part in zip(plan.labels, evidence_parts)
            if part.strip()
        )
        if not evidence_text.strip():
            evidence_text = "（未检索到相关法律文档，请基于通用法律知识作答并注明）"

        # ── Step 3: 合成生成 ─────────────────────────────────────────────────
        yield "\n\n> 正在基于检索结果生成回答...\n\n"
        messages = self._build_messages(user_message, evidence_text, thread_id)

        full_answer_parts: list[str] = []
        synth_in: int = 0
        synth_out: int = 0

        try:
            t_synth = time.perf_counter()
            async for chunk in self._synth_llm.astream(messages):
                content = chunk.content
                if content:
                    full_answer_parts.append(content)
                    yield content
                # 尝试从最后一个 chunk 读取 token 用量（覆写，取最新值）
                um = getattr(chunk, "usage_metadata", None)
                if um:
                    synth_in = um.get("input_tokens", 0)
                    synth_out = um.get("output_tokens", 0)
            logger.info(
                "[编排器] 合成完成 | 输入token=%d | 输出token=%d | 耗时=%.2fs | thread_id=%s",
                synth_in, synth_out, time.perf_counter() - t_synth, thread_id,
            )
        except Exception as exc:
            logger.error("[编排器] 合成生成失败: %s", exc, exc_info=True)
            yield "\n\n[系统错误：生成失败，请重试]"
            return

        # ── Step 4: 更新历史 + token 统计 ────────────────────────────────────
        full_answer = "".join(full_answer_parts)
        self._update_history(thread_id, user_message, full_answer)

        # 本轮 prompt = router 输入 + 合成输入；completion = router 输出 + 合成输出
        turn_in = plan.router_tokens_in + synth_in
        turn_out = plan.router_tokens_out + synth_out
        self.tracker.last_prompt_tokens = turn_in
        self.tracker.last_completion_tokens = turn_out
        self.tracker.total_tokens += turn_in + turn_out

        logger.info(
            "[编排器] 流式完成 | thread_id=%s | router(%d+%d) synth(%d+%d) 本轮=%d | 总耗时=%.2fs",
            thread_id,
            plan.router_tokens_in, plan.router_tokens_out,
            synth_in, synth_out,
            turn_in + turn_out,
            time.perf_counter() - t0,
        )

    def _build_messages(
        self,
        user_message: str,
        evidence_text: str,
        thread_id: str,
    ) -> list[BaseMessage]:
        """
        构建发给合成 LLM 的消息列表。

        结构：
          [SystemMessage（含检索证据）]
          + [历史消息（最近 N 轮）]
          + [HumanMessage（当前问题）]
        """
        system = SystemMessage(
            content=SYNTHESIZER_SYSTEM_PROMPT.format(evidence=evidence_text)
        )
        history = self._histories.get(thread_id, [])
        return [system, *history, HumanMessage(content=user_message)]

    def _update_history(
        self,
        thread_id: str,
        user_message: str,
        assistant_reply: str,
    ) -> None:
        """更新指定会话的对话历史，超出轮数上限时从头部裁剪。"""
        history = self._histories[thread_id]
        history.append(HumanMessage(content=user_message))
        history.append(AIMessage(content=assistant_reply))
        # 保留最近 N 轮（每轮 2 条消息）
        max_msgs = _MAX_HISTORY_TURNS * 2
        if len(history) > max_msgs:
            self._histories[thread_id] = history[-max_msgs:]


# ─── 模块级单例 ───────────────────────────────────────────────────────────────

_orchestrator: Optional[WorkflowOrchestrator] = None


def get_orchestrator() -> WorkflowOrchestrator:
    """获取 WorkflowOrchestrator 全局单例（惰性初始化）。"""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = WorkflowOrchestrator()
    return _orchestrator
