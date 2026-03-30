# coding: utf-8
"""
全局配置模块

从项目根目录的 .env 文件中读取所有配置项，并以模块级常量的形式对外暴露。
其他模块统一从此处导入配置，禁止直接读取环境变量或硬编码配置值。

配置分组：
  - 路径配置：项目根目录、静态资源目录、日志目录
  - LLM 配置：支持 Qwen 和 Gemini 两个提供商，通过 ACTIVE_LLM_PROVIDER 切换
  - FastAPI 配置：服务监听地址与端口

提供商切换方式：
  修改 .env 中的 ACTIVE_LLM_PROVIDER 值（qwen / gemini），重启服务即可生效。
  Agent 层只需导入 ACTIVE_* 常量，无需感知具体提供商。
"""
import os
from dotenv import load_dotenv

# 加载项目根目录下的 .env 文件，将其中的键值对写入环境变量
load_dotenv()

# ─── 路径配置 ──────────────────────────────────────────────────────────────────
# 项目根目录（config.py 向上两级：src/config/ → src/ → 项目根）
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 前端静态资源目录（HTML / CSS / JS）
STATIC_DIR = os.path.join(BASE_DIR, "static")
# 日志文件输出目录
LOGS_DIR   = os.path.join(BASE_DIR, "logs")

# 确保日志目录存在，不存在则自动创建
os.makedirs(LOGS_DIR, exist_ok=True)

# ─── LLM 提供商切换 ────────────────────────────────────────────────────────────
# 当前激活的 LLM 提供商，从 .env 读取，默认使用 qwen
# 可选值：qwen | gemini
ACTIVE_LLM_PROVIDER = os.getenv("ACTIVE_LLM_PROVIDER", "qwen").lower().strip()

# ─── Qwen（通义千问）原始配置 ──────────────────────────────────────────────────
QWEN_API_KEY     = os.getenv("QWEN_API_KEY", "")
QWEN_API_BASE    = os.getenv("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_MODEL_NAME  = os.getenv("QWEN_MODEL_NAME", "qwen3.5-plus")
QWEN_TEMPERATURE = float(os.getenv("QWEN_TEMPERATURE", "0.3"))
QWEN_MAX_TOKENS  = int(os.getenv("QWEN_MAX_TOKENS", "8000"))
QWEN_TIMEOUT     = int(os.getenv("QWEN_TIMEOUT", "60"))
# Qwen 特有参数：关闭推理链 + 流式返回 token 用量
QWEN_EXTRA_BODY  = {
    "enable_thinking": False,                    # 关闭 Qwen 思考链，减少无效输出
    "stream_options": {"include_usage": True},   # 流式模式下返回 token 用量
}

# ─── Gemini 中转配置 ───────────────────────────────────────────────────────────
GEMINI_API_KEY     = os.getenv("GEMINI_API_KEY", "")
GEMINI_API_BASE    = os.getenv("GEMINI_API_BASE", "https://new.wuxuai.com/v1")
GEMINI_MODEL_NAME  = os.getenv("GEMINI_MODEL_NAME", "[渠道2]满血gemini-2.5-pro-preview-06-05")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.3"))
GEMINI_MAX_TOKENS  = int(os.getenv("GEMINI_MAX_TOKENS", "8000"))
GEMINI_TIMEOUT     = int(os.getenv("GEMINI_TIMEOUT", "60"))
# Gemini 中转使用 OpenAI 兼容接口，只需开启流式 usage（无 enable_thinking 参数）
GEMINI_EXTRA_BODY  = {
    "stream_options": {"include_usage": True},   # 流式模式下返回 token 用量
}

# ─── 代理配置 ─────────────────────────────────────────────────────────────────
# 本地 HTTP 代理地址，供需要代理的提供商使用
# 空字符串表示不使用代理
LLM_PROXY = os.getenv("LLM_PROXY", "")

# ─── ACTIVE_* 统一接口 ─────────────────────────────────────────────────────────
# Agent 层只需导入 ACTIVE_* 系列常量，无需关心底层是哪个提供商
# 此处根据 ACTIVE_LLM_PROVIDER 将对应提供商的配置映射到统一名称

if ACTIVE_LLM_PROVIDER == "gemini":
    ACTIVE_API_KEY     = GEMINI_API_KEY
    ACTIVE_API_BASE    = GEMINI_API_BASE
    ACTIVE_MODEL_NAME  = GEMINI_MODEL_NAME
    ACTIVE_TEMPERATURE = GEMINI_TEMPERATURE
    ACTIVE_MAX_TOKENS  = GEMINI_MAX_TOKENS
    ACTIVE_TIMEOUT     = GEMINI_TIMEOUT
    ACTIVE_EXTRA_BODY  = GEMINI_EXTRA_BODY
    # Gemini 中转需要走本地代理才能访问
    ACTIVE_PROXY       = LLM_PROXY
else:
    # 默认使用 Qwen（包含未知 provider 的回退情形）
    ACTIVE_API_KEY     = QWEN_API_KEY
    ACTIVE_API_BASE    = QWEN_API_BASE
    ACTIVE_MODEL_NAME  = QWEN_MODEL_NAME
    ACTIVE_TEMPERATURE = QWEN_TEMPERATURE
    ACTIVE_MAX_TOKENS  = QWEN_MAX_TOKENS
    ACTIVE_TIMEOUT     = QWEN_TIMEOUT
    ACTIVE_EXTRA_BODY  = QWEN_EXTRA_BODY
    # Qwen 直连阿里云，不需要代理
    ACTIVE_PROXY       = ""

# ─── FastAPI 服务配置 ──────────────────────────────────────────────────────────
# 监听地址：0.0.0.0 表示允许局域网访问；127.0.0.1 仅允许本机访问
FASTAPI_HOST = os.getenv("FASTAPI_HOST", "127.0.0.1")
# 监听端口
FASTAPI_PORT = int(os.getenv("FASTAPI_PORT", "8001"))

# ─── RAG 配置 ────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(STATIC_DIR, "data")
# 法律数据根目录（条文 TXT + 判例 JSONL）
LAW_DATA_DIR = os.getenv(
    "LAW_DATA_DIR",
    os.path.join(BASE_DIR, "data"),
)

# ChromaDB 持久化存储目录
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    os.path.join(BASE_DIR, "chroma_law_db"),
)

# BGE-M3 本地模型路径（多语言嵌入模型，1024 维）
EMBEDDING_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "bge-m3"),
)



# BGE-M3 查询端指令前缀（按来源类型区分，提升检索精度）
# 条文检索使用 "legal provisions"，判例检索使用 "court opinions"
EMBEDDING_QUERY_INSTRUCTION_STATUTE = "Represent this sentence for searching relevant legal provisions: "
EMBEDDING_QUERY_INSTRUCTION_CASE = "Represent this sentence for searching relevant court opinions: "
EMBEDDING_TEXT_INSTRUCTION = ""

# 向量维度（BGE-M3 固定 1024）
EMBEDDING_DIM = 1024

# ─── Chunk 参数 ───────────────────────────────────────────────────────────────
# 判例全文切块：1500 tokens / chunk，150 tokens overlap
CASE_CHUNK_SIZE = 1500
CASE_CHUNK_OVERLAP = 150
# 条文文件切块：800 tokens / chunk，100 tokens overlap
STATUTE_CHUNK_SIZE = 800
STATUTE_CHUNK_OVERLAP = 100
# 小型条文文件阈值：低于此字符数的条文文件整文件作 1 个 chunk，不再切分
STATUTE_SMALL_FILE_THRESHOLD = 3000

# ─── 检索参数 ─────────────────────────────────────────────────────────────────
# 单轮对话最大工具调用次数（超限后不再向前端推送"正在查询"提示）
MAX_TOOL_CALLS_PER_TURN = 20
# ChromaDB 初检数量（reranker 启用时从中精排；未启用时直接作为最终结果）
RETRIEVAL_INITIAL_TOP_K = 20
# Reranker 精排后保留的结果数量
RETRIEVAL_RERANK_TOP_N = 6
# 无 reranker 时的回退 top-K
RETRIEVAL_TOP_K = 8
# 按 collection 类型设定独立相似度阈值（条文语义集中偏高，判例语义分散偏低）
RETRIEVAL_THRESHOLD_STATUTE = 0.48
RETRIEVAL_THRESHOLD_CASE = 0.43
# 通用兜底阈值
RETRIEVAL_SIMILARITY_THRESHOLD = 0.45

# 各 collection 独立相似度阈值（优先级高于通用类型阈值，可通过 .env 单独调整）
# statutes_federal chunk 数少（2514）、语义覆盖稀疏，使用与判例相同的 0.43 避免过度过滤
RETRIEVAL_THRESHOLD_CASES_CONTRACT   = float(os.getenv("RETRIEVAL_THRESHOLD_CASES_CONTRACT",   "0.43"))
RETRIEVAL_THRESHOLD_CASES_COMMERCIAL = float(os.getenv("RETRIEVAL_THRESHOLD_CASES_COMMERCIAL", "0.43"))
RETRIEVAL_THRESHOLD_CASES_REGULATORY = float(os.getenv("RETRIEVAL_THRESHOLD_CASES_REGULATORY", "0.43"))
RETRIEVAL_THRESHOLD_STATUTES_CONTRACT   = float(os.getenv("RETRIEVAL_THRESHOLD_STATUTES_CONTRACT",   "0.48"))
RETRIEVAL_THRESHOLD_STATUTES_CA_GENERAL = float(os.getenv("RETRIEVAL_THRESHOLD_STATUTES_CA_GENERAL", "0.48"))
RETRIEVAL_THRESHOLD_STATUTES_FEDERAL    = float(os.getenv("RETRIEVAL_THRESHOLD_STATUTES_FEDERAL",    "0.43"))

# ─── Reranker 配置 ──────────────────────────────────────────────────────────
# Cross-Encoder 精排模型（BGE-Reranker-v2-m3，与 BGE-M3 同系列）
# 模型不可用时自动降级为无 reranker 模式
RERANKER_MODEL_PATH = os.getenv(
    "RERANKER_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "bge-reranker-v2-m3"),
)
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
# Reranker 推理设备：与 BGE-M3 分离到 cuda:1，避免显存竞争
RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cuda:0")
# RERANKER_DEVICE = os.getenv("RERANKER_DEVICE", "cuda:1")
# Reranker 最低分过滤阈值：低于此分数视为不相关，不进入 LLM context
# BGE-Reranker-v2-m3 输出为 logit（sigmoid 激活前），0.05 对应约 51% 相关概率
RERANKER_MIN_SCORE = float(os.getenv("RERANKER_MIN_SCORE", "0.05"))
# 按 collection 类型区分的 Reranker 最低分阈值
# 条文 chunk 短且措辞精确，Cross-Encoder 打分普遍低于判例，需更宽松的阈值
RERANKER_MIN_SCORE_CASE = float(os.getenv("RERANKER_MIN_SCORE_CASE", "0.05"))
RERANKER_MIN_SCORE_STATUTE = float(os.getenv("RERANKER_MIN_SCORE_STATUTE", "-2.0"))

# ─── 查询变换配置 ─────────────────────────────────────────────────────────────
# 是否启用查询变换（关闭后直接使用原始查询，无额外 LLM 调用）
QUERY_TRANSFORM_ENABLED = os.getenv("QUERY_TRANSFORM_ENABLED", "true").lower() == "true"
# 多重查询 / 子查询最大条数（multi_query / sub_query 方法的上限）
QUERY_TRANSFORM_MAX_QUERIES = int(os.getenv("QUERY_TRANSFORM_MAX_QUERIES", "3"))

# ─── 索引构建参数 ─────────────────────────────────────────────────────────────
# Embedding 批处理大小（GPU 显存 16GB，bge-m3 约 2GB，双卡并行时每卡需留足余量）
# 48 在大 chunk 批次（如破产法判例）会 OOM，降至 32
EMBEDDING_BATCH_SIZE = 32
# GPU 设备列表（双卡并行）
EMBEDDING_DEVICES = ["cuda:0"]
# EMBEDDING_DEVICES = ["cuda:0", "cuda:1"]

# ─── 执行模式 ────────────────────────────────────────────────────────────────
# react    : 原有 ReAct 自由编排（LawAgent，工具调用次数不受控）
# workflow : 固定工作流（WorkflowOrchestrator：Router → 并行检索 → 单次合成）
EXECUTION_MODE = os.getenv("EXECUTION_MODE", "react").lower().strip()

# ─── 6 个 ChromaDB Collection 名称 ────────────────────────────────────────────
COLLECTION_CASES_CONTRACT = "cases_contract"
COLLECTION_CASES_COMMERCIAL = "cases_commercial"
COLLECTION_CASES_REGULATORY = "cases_regulatory"
COLLECTION_STATUTES_CONTRACT = "statutes_contract"
COLLECTION_STATUTES_CA_GENERAL = "statutes_ca_general"
COLLECTION_STATUTES_FEDERAL = "statutes_federal"
