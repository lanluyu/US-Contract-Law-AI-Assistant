# coding: utf-8
"""
数据模型（Schema）定义模块

使用 Pydantic BaseModel 定义 API 的请求体与响应体结构。
FastAPI 依赖这些模型完成自动参数校验、序列化和 OpenAPI 文档生成。

原则：
  - 所有对外接口的数据结构必须在此定义，禁止使用裸字典（dict）传递接口数据
  - 字段约束（min_length / max_length）在模型层统一声明，路由层无需重复校验
"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """
    对话接口（POST /api/chat）的请求体。

    Fields:
        message:   用户输入的中文问题，长度限制 1~12000 字符
        thread_id: 会话 ID，由前端维护；传空字符串时服务端自动创建新会话
    """
    message: str = Field(..., min_length=1, max_length=12000, description="用户的中文问题")
    thread_id: str = Field(default="", description="会话 ID；传空字符串则自动创建新会话")


class SessionResponse(BaseModel):
    """
    创建会话接口（POST /api/session）的响应体。

    Fields:
        thread_id: 新创建的会话唯一标识（UUID 格式）
        message:   固定提示文本
    """
    thread_id: str
    message: str = "Session created"


class HealthResponse(BaseModel):
    """
    健康检查接口（GET /health）的响应体。

    仅返回服务状态，不暴露模型名称等内部信息。

    Fields:
        status: 服务状态，正常时固定为 "ok"
    """
    status: str = "ok"
