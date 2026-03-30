# coding: utf-8
"""
LLM 统一封装层

项目中所有 LLM 调用必须通过此模块进行，禁止在业务层直接调用 OpenAI / 第三方模型 API。
封装目标：
  - 统一模型切换入口（修改此处即可全局切换模型）
  - 统一超时与错误处理
  - 统一调用日志与 token 统计
  - 提供异步流式输出接口，供 SSE 端点使用
"""
import logging
import time
from typing import AsyncIterator

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage

from src.config.config import (
    QWEN_API_KEY,
    QWEN_API_BASE,
    QWEN_MODEL_NAME,
    QWEN_TEMPERATURE,
    QWEN_MAX_TOKENS,
    QWEN_TIMEOUT,
)

logger = logging.getLogger(__name__)


# ─── LLM 调用统计 ──────────────────────────────────────────────────────────────

class LLMStats:
    """
    进程级 LLM 调用统计，记录累计调用次数、输入/输出 token 数和错误次数。
    通过模块级单例 _stats 访问，无需实例化。
    """
    total_calls: int = 0       # 累计调用次数
    total_tokens_in: int = 0   # 累计输入 token 数
    total_tokens_out: int = 0  # 累计输出 token 数
    total_errors: int = 0      # 累计异常次数


# 模块级单例，整个进程共享同一个统计对象
_stats = LLMStats()


def get_stats() -> dict[str, int]:
    """
    返回当前进程的 LLM 调用统计快照。

    Returns:
        包含 total_calls / total_tokens_in / total_tokens_out / total_errors 的字典
    """
    return {
        "total_calls": _stats.total_calls,
        "total_tokens_in": _stats.total_tokens_in,
        "total_tokens_out": _stats.total_tokens_out,
        "total_errors": _stats.total_errors,
    }


# ─── LLM 工厂函数 ──────────────────────────────────────────────────────────────

def build_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """
    构建并返回一个兼容 OpenAI 接口的 LLM 客户端实例。

    所有参数均为可选，未指定时回退到 config/.env 中的默认值。
    通过关键字参数调用（*），防止位置参数误用。

    Args:
        model:       模型名称，默认使用 QWEN_MODEL_NAME
        temperature: 生成温度，默认使用 QWEN_TEMPERATURE
        max_tokens:  最大输出 token 数，默认使用 QWEN_MAX_TOKENS
        streaming:   是否启用流式输出，默认 False

    Returns:
        配置好的 ChatOpenAI 实例
    """
    return ChatOpenAI(
        model=model or QWEN_MODEL_NAME,
        api_key=QWEN_API_KEY,
        base_url=QWEN_API_BASE,
        temperature=temperature if temperature is not None else QWEN_TEMPERATURE,
        max_tokens=max_tokens or QWEN_MAX_TOKENS,
        timeout=QWEN_TIMEOUT,
        streaming=streaming,
        # 关闭 Qwen 的思考链功能，直接输出最终回答
        extra_body={"enable_thinking": False},
    )


# ─── 异步流式调用封装 ───────────────────────────────────────────────────────────

async def astream_chat(
    llm: ChatOpenAI,
    messages: list[BaseMessage],
) -> AsyncIterator[str]:
    """
    对 LLM 进行异步流式调用，逐个 yield 文本 token。

    在流式传输过程中：
      - 记录调用开始和结束日志
      - 捕获异常并更新错误计数，异常后继续上抛
      - 通过 finally 块保证日志记录即使出错也能执行

    Args:
        llm:      已构建的 ChatOpenAI 客户端
        messages: 对话消息列表（包含 SystemMessage / HumanMessage 等）

    Yields:
        LLM 逐步返回的文本 token 字符串
    """
    _stats.total_calls += 1
    start = time.monotonic()
    token_count = 0

    logger.info("LLM 流式调用开始 | 模型=%s | 消息数=%d", llm.model_name, len(messages))

    try:
        async for chunk in llm.astream(messages):
            content = chunk.content
            if content:
                token_count += 1
                yield content
    except Exception as exc:
        # 记录错误计数，并将异常继续上抛给调用方处理
        _stats.total_errors += 1
        logger.error("LLM 流式调用错误: %s", exc, exc_info=True)
        raise
    finally:
        elapsed = time.monotonic() - start
        logger.info(
            "LLM 流式调用完成 | 文本块=%d | 耗时=%.2fs",
            token_count,
            elapsed,
        )
