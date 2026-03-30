# coding: utf-8
"""
离线索引构建入口脚本

职责：
  1. 从法律数据目录加载全量条文和判例数据
  2. 对所有文本进行 BGE-M3 向量化（双 GPU 并行）
  3. 写入 6 个 ChromaDB collection
  4. 输出构建统计报告

使用方式（通过 scripts/build_index.* 脚本调用）：
  conda run -n lang python -m src.rag.build_index

注意事项：
  - 首次构建预计约 40 分钟（15,827 条判例 + 3,374 条条文，双卡并行）
  - 重复构建会覆盖已有 collection（先删除再重建）
  - 构建过程中不影响 FastAPI 服务运行（使用独立 ChromaDB 客户端）
"""
import logging
import sys
import time

# ── 日志初始化（脚本模式，输出到控制台）──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def build_all(
    only_cases: bool = False,
    only_statutes: bool = False,
) -> None:
    """构建 ChromaDB collection 的向量索引。"""
    # 延迟导入，避免脚本启动时立即加载模型
    from src.config.config import (
        COLLECTION_CASES_COMMERCIAL,
        COLLECTION_CASES_CONTRACT,
        COLLECTION_CASES_REGULATORY,
        COLLECTION_STATUTES_CA_GENERAL,
        COLLECTION_STATUTES_CONTRACT,
        COLLECTION_STATUTES_FEDERAL,
    )
    from src.rag.data_loader import (
        load_all_cases_commercial,
        load_all_cases_contract,
        load_all_cases_regulatory,
        load_all_statutes_ca_general,
        load_all_statutes_contract,
        load_all_statutes_federal,
    )
    from src.rag.index_manager import LawIndexManager

    t_total = time.perf_counter()

    logger.info("=" * 60)
    logger.info("法律知识库索引构建 — 开始")
    logger.info("=" * 60)

    # 初始化索引管理器（加载 BGE-M3 模型 + ChromaDB 客户端）
    mgr = LawIndexManager()

    # 构建任务清单：(collection_name, 数据加载函数, 描述, 类别)
    all_tasks = [
        (COLLECTION_STATUTES_CONTRACT, load_all_statutes_contract, "合同法条文", "statute"),
        (COLLECTION_STATUTES_CA_GENERAL, load_all_statutes_ca_general, "加州通用法规条文", "statute"),
        (COLLECTION_STATUTES_FEDERAL, load_all_statutes_federal, "联邦法规/美国宪法", "statute"),
        (COLLECTION_CASES_CONTRACT, load_all_cases_contract, "合同法判例", "case"),
        (COLLECTION_CASES_COMMERCIAL, load_all_cases_commercial, "商法/破产判例", "case"),
        (COLLECTION_CASES_REGULATORY, load_all_cases_regulatory, "消费者保护/宪法判例", "case"),
    ]

    # 根据参数过滤任务
    if only_cases:
        tasks = [(n, f, d, t) for n, f, d, t in all_tasks if t == "case"]
        logger.info("仅重建判例库（%d 个 collection）", len(tasks))
    elif only_statutes:
        tasks = [(n, f, d, t) for n, f, d, t in all_tasks if t == "statute"]
        logger.info("仅重建条文库（%d 个 collection）", len(tasks))
    else:
        tasks = all_tasks

    stats: dict[str, int] = {}

    for col_name, loader_fn, desc, _category in tasks:
        logger.info("-" * 40)
        logger.info("[%s] %s — 开始加载数据...", col_name, desc)

        # 注意：旧 collection 的删除已移至 build_collection() 内部，
        # 在向量化完成后才执行 delete，服务不可用窗口从 ~40 分钟压缩到秒级。

        # 加载数据（文本切块 + metadata 构建）
        t_load = time.perf_counter()
        nodes = loader_fn()
        logger.info(
            "[%s] 数据加载完成 | nodes=%d | elapsed=%.1fs",
            col_name, len(nodes), time.perf_counter() - t_load,
        )

        if not nodes:
            logger.warning("[%s] 无数据，跳过构建", col_name)
            stats[col_name] = 0
            continue

        # 构建向量索引（双 GPU 并行编码 + ChromaDB 写入）
        count = mgr.build_collection(col_name, nodes, use_multi_gpu=True)
        stats[col_name] = count

    # ── 输出构建统计报告 ──
    logger.info("=" * 60)
    logger.info("法律知识库索引构建 — 完成")
    logger.info("-" * 40)
    total_nodes = 0
    for col_name, count in stats.items():
        logger.info("  %-30s : %d nodes", col_name, count)
        total_nodes += count
    logger.info("-" * 40)
    logger.info("  %-30s : %d nodes", "TOTAL", total_nodes)
    logger.info("  总耗时: %.1f 分钟", (time.perf_counter() - t_total) / 60)
    logger.info("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="法律知识库索引构建")
    parser.add_argument(
        "--only-cases", action="store_true",
        help="仅重建判例库（跳过已完成的条文库）",
    )
    parser.add_argument(
        "--only-statutes", action="store_true",
        help="仅重建条文库（跳过判例库）",
    )
    args = parser.parse_args()
    build_all(only_cases=args.only_cases, only_statutes=args.only_statutes)
