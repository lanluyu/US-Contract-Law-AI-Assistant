# coding: utf-8
"""
对话服务层（Chat Service）

在 API 路由层（main.py）和 Agent 层之间承担桥接职责：
  - 根据 EXECUTION_MODE 配置选择执行引擎：
      react    → LawAgent（ReAct 自由编排）
      workflow → WorkflowOrchestrator（Router + 并行检索 + 单次合成）
  - 管理 Agent / Orchestrator 全局单例的生命周期
  - 封装会话创建逻辑
  - 将 Agent 的 token 流转换为符合 SSE 协议的数据帧序列

SSE 帧格式约定（供前端解析）：
  - meta 帧：{"type": "meta",  "thread_id": "uuid"}
  - token 帧：{"type": "token", "token": "文字片段"}
  - usage 帧：{"type": "usage", "this_turn": N, "session_total": N}
  - done 标记：[DONE]
"""
import json
import logging
from typing import AsyncIterator

from src.config.config import EXECUTION_MODE
from src.rag.index_manager import get_index_manager

logger = logging.getLogger(__name__)

# 全局执行引擎单例（LawAgent 或 WorkflowOrchestrator）
_agent = None


def init_agent() -> None:
    """
    初始化全局执行引擎单例，在 FastAPI 启动（lifespan）时调用一次。
    根据 EXECUTION_MODE 决定使用哪个引擎。
    """
    global _agent
    logger.info("ChatService: 预加载 RAG 索引管理器...")
    get_index_manager()
    logger.info("ChatService: RAG 索引管理器就绪")

    if EXECUTION_MODE == "workflow":
        from src.agents.orchestrator import WorkflowOrchestrator
        _agent = WorkflowOrchestrator()
        logger.info("ChatService: 工作流编排器就绪（模式=workflow）")
    else:
        from src.agents.law_agent import LawAgent
        _agent = LawAgent()
        logger.info("ChatService: ReAct Agent 就绪（模式=react）")


def get_agent():
    """
    获取全局执行引擎单例。

    Raises:
        RuntimeError: 如果 init_agent() 尚未被调用
    """
    if _agent is None:
        raise RuntimeError("执行引擎未初始化，请先调用 init_agent()")
    return _agent


def create_session() -> str:
    """创建新的对话会话，返回唯一会话 ID（UUID 格式）。"""
    return get_agent().new_thread_id()


async def stream_chat(
    message: str,
    thread_id: str,
) -> AsyncIterator[str]:
    """
    将用户消息发送给执行引擎，以 SSE 数据帧格式流式返回回答。

    执行顺序：
      1. 发送 meta 帧（携带 thread_id）
      2. 记录本轮开始前的累计 token 快照
      3. 迭代 Agent / Orchestrator 的 token 流，逐帧转发
      4. 流结束后计算本轮 token 差值，发送 usage 帧
      5. 发送 [DONE] 标记
    """
    agent = get_agent()

    yield f"data: {json.dumps({'type': 'meta', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"

    logger.info("对话请求 | thread_id=%s | 消息长度=%d", thread_id, len(message))

    # 记录流开始前的累计 token 快照
    tokens_before = agent.tracker.total_tokens
    # 清除 run_id 去重集合（仅 LawAgent 有此属性，workflow 模式无需操作）
    if hasattr(agent.tracker, "_seen_run_ids"):
        agent.tracker._seen_run_ids.clear()

    async for token in agent.astream_tokens(message, thread_id):
        payload = json.dumps({"type": "token", "token": token}, ensure_ascii=False)
        yield f"data: {payload}\n\n"

    tokens_after = agent.tracker.total_tokens
    this_turn = tokens_after - tokens_before
    usage = {
        "type": "usage",
        "this_turn": this_turn,
        "session_total": tokens_after,
    }
    # LawAgent 有更细的 prompt/completion 分项，补充输出
    if hasattr(agent.tracker, "last_prompt_tokens"):
        usage["prompt_tokens"] = agent.tracker.last_prompt_tokens
        usage["completion_tokens"] = agent.tracker.last_completion_tokens

    yield f"data: {json.dumps(usage, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"

    logger.info(
        "对话完成 | thread_id=%s | 本轮token=%d | 会话累计=%d",
        thread_id, this_turn, tokens_after,
    )
