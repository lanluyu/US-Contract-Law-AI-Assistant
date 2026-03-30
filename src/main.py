# coding: utf-8
"""
FastAPI 应用入口模块

职责严格限定为：
  1. 日志系统初始化（启动时最先执行）
  2. 应用生命周期管理（lifespan：启动初始化 / 关闭清理）
  3. 中间件注册（CORS 跨域）
  4. 静态资源挂载（前端 HTML / CSS / JS）
  5. API 路由注册（路由处理函数应尽量简洁，业务逻辑委托给 services 层）

禁止在此文件中：
  - 编写任何业务逻辑
  - 直接调用 LLM 或数据库
  - 导入 Agent 或工具模块（应通过 services 层间接调用）
"""
import logging
import logging.config
import os
import warnings
from contextlib import asynccontextmanager

# 屏蔽 Pydantic v2 对第三方库（langchain/llama-index）的字段属性兼容性警告
warnings.filterwarnings("ignore", category=UserWarning, module=r"pydantic\._internal")
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config.config import FASTAPI_HOST, FASTAPI_PORT, STATIC_DIR, LOGS_DIR
from src.schemas.chat import ChatRequest, SessionResponse, HealthResponse
from src.services.chat_service import init_agent, create_session, stream_chat

# ─── 日志系统初始化 ────────────────────────────────────────────────────────────
# 同时输出到控制台和文件，方便开发调试和生产排查
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),  # 控制台输出
        logging.FileHandler(os.path.join(LOGS_DIR, "app.log"), encoding="utf-8"),  # 文件输出
    ],
)
logger = logging.getLogger(__name__)


# ─── 应用生命周期管理 ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期上下文管理器。

    yield 之前的代码在服务启动时执行（等价于旧版的 @app.on_event("startup")）：
      - 初始化 LawAgent 单例，预加载模型连接，避免首个请求的冷启动延迟

    yield 之后的代码在服务关闭时执行（等价于 @app.on_event("shutdown")）：
      - 当前无需显式清理资源，InMemorySaver 随进程退出自动释放
    """
    logger.info("Starting US Law AI Assistant...")
    # 预初始化 Agent，建立与 Qwen API 的连接配置
    init_agent()
    logger.info("Application ready | host=%s | port=%d", FASTAPI_HOST, FASTAPI_PORT)
    yield  # 服务正常运行期间挂起于此
    logger.info("Application shutting down")


# ─── FastAPI 应用实例 ──────────────────────────────────────────────────────────
app = FastAPI(
    title="US Law AI Assistant",
    description="美国法律智能助手 - 合同法 / 美国宪法 / 加州宪法",
    version="1.0.0",
    lifespan=lifespan,
)

# 注册 CORS 中间件，允许前端跨域请求（开发阶段开放全部来源）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 生产环境建议替换为具体的前端域名
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态资源目录，前端文件通过 /static/ 路径访问
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ─── API 路由 ──────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def index():
    """返回前端单页应用入口文件（index.html）。"""
    return FileResponse(Path(STATIC_DIR) / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health():
    """
    健康检查接口，供负载均衡器或监控系统探活使用。
    仅返回 {"status": "ok"}，不暴露模型名称等内部信息。
    """
    return HealthResponse(status="ok")


@app.post("/api/session", response_model=SessionResponse)
async def new_session():
    """
    创建新的对话会话。

    Returns:
        SessionResponse：包含新生成的 thread_id（UUID 格式）
    """
    thread_id = create_session()
    return SessionResponse(thread_id=thread_id)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    流式对话接口（SSE）。

    若请求中 thread_id 为空，则自动创建新会话；
    若提供了 thread_id，则基于该会话的历史上下文继续对话。

    响应格式为 text/event-stream，前端通过 ReadableStream 逐帧读取：
      data: {"type":"meta","thread_id":"..."}
      data: {"type":"token","token":"合同..."}
      data: {"type":"usage","this_turn":N,"session_total":N}
      data: [DONE]

    响应头说明：
      Cache-Control: no-cache  — 禁止中间代理缓存 SSE 流
      X-Accel-Buffering: no    — 禁止 Nginx 对 SSE 响应进行缓冲（保证实时性）
    """
    # thread_id 为空时自动创建新会话，方便客户端省略会话创建步骤
    thread_id = req.thread_id or create_session()
    return StreamingResponse(
        stream_chat(req.message, thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── 开发模式直接运行入口 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # 仅用于开发调试，生产环境请使用 scripts/run.sh 或 scripts/run.ps1 启动
    # python -m uvicorn src.main:app --host 127.0.0.1 --port 8010
    # python -m uvicorn src.main:app --host 0.0.0.0 --port 8020 --log-level info
    import uvicorn
    uvicorn.run("src.main:app", host=FASTAPI_HOST, port=FASTAPI_PORT, reload=False)

