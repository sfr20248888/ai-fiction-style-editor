import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import jieba
import numpy as np
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector
from psycopg2.extras import Json, RealDictCursor
from psycopg2.pool import ThreadedConnectionPool

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "core_assets"

# 本模块可能被 app.py / train_ensemble.py / 迁移脚本直接导入，
# 这里自行加载 .env，避免依赖调用方的加载顺序。
load_dotenv(BASE_DIR / ".env")


def _require_env(name: str) -> str:
    """读取必填环境变量，缺失时抛出明确的启动错误。"""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"启动失败：未配置数据库密码环境变量 {name}。\n"
            f"请在项目根目录的 .env 文件中补充 {name}=<数据库密码>（可参考 .env.example），"
            "或在当前终端设置该环境变量后重试。"
        )
    return value


# 本地开发/脚本默认连接 Docker Compose 映射到本机 5433 的数据库；
# 容器内由 docker-compose 显式覆盖为 db:5432，CI 显式覆盖为 127.0.0.1:5432。
DB_HOST = os.getenv("NOVEL_DB_HOST", "127.0.0.1")
DB_PORT = int(os.getenv("NOVEL_DB_PORT", "5433"))
DB_NAME = os.getenv("NOVEL_DB_NAME", "novel_polisher")
DB_USER = os.getenv("NOVEL_DB_USER", "postgres")
DB_PASSWORD = _require_env("NOVEL_DB_PASSWORD")  # 必填，不再提供硬编码默认值
DB_POOL_MIN = int(os.getenv("NOVEL_DB_POOL_MIN", "1"))
DB_POOL_MAX = int(os.getenv("NOVEL_DB_POOL_MAX", "10"))

LEGACY_SQLITE_PATH = ASSETS_DIR / "style_library.db"
LEGACY_JSONL_PATH = ASSETS_DIR / "final_style_library.jsonl"
VECTOR_DIM = 512

# 仅写操作争用该锁；读查询交给连接池与 PostgreSQL 自身并发处理
_lock = threading.RLock()
FULLTEXT_CONFIG = "simple"
_ALLOWED_FULLTEXT_CONFIGS = {"simple", "chinese"}


def _fulltext_config() -> str:
    """返回可用于 SQL 字面量的全文检索配置名（白名单校验，避免注入）。"""
    return FULLTEXT_CONFIG if FULLTEXT_CONFIG in _ALLOWED_FULLTEXT_CONFIGS else "simple"


def _word_tsv_expr(config: str) -> str:
    """词级 tsvector 表达式，必须与 idx_styles_excerpt_tsv 索引表达式一致。"""
    return f"to_tsvector('{config}', excerpt)"


def _char_tsv_expr(config: str) -> str:
    """单字级 tsvector 表达式，必须与 idx_styles_excerpt_char_tsv 索引表达式一致。"""
    return f"to_tsvector('{config}', regexp_replace(excerpt, '([一-龥])', '\\1 ', 'g'))"


class _VectorConnectionPool(ThreadedConnectionPool):
    """池内新建连接时自动注册 pgvector 类型适配。"""

    def _connect(self, key=None):
        connection = super()._connect(key)
        register_vector(connection)
        return connection


_pool: Optional[ThreadedConnectionPool] = None
_pool_lock = threading.Lock()


def _ensure_vector_extension() -> None:
    """在连接池创建前先安装 pgvector 扩展，避免新库首次连接注册类型失败。"""
    connection = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    finally:
        connection.close()


def _get_pool() -> ThreadedConnectionPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _ensure_vector_extension()
                _pool = _VectorConnectionPool(
                    DB_POOL_MIN,
                    DB_POOL_MAX,
                    host=DB_HOST,
                    port=DB_PORT,
                    dbname=DB_NAME,
                    user=DB_USER,
                    password=DB_PASSWORD,
                )
    return _pool


@contextmanager
def _connection(cursor_factory=RealDictCursor):
    pool = _get_pool()
    connection = pool.getconn()
    broken = False
    try:
        connection.cursor_factory = cursor_factory
        with connection:
            yield connection
    except psycopg2.Error:
        broken = True
        raise
    finally:
        pool.putconn(connection, close=broken)


def ping(timeout: int = 3) -> bool:
    """健康检查：用短超时直连数据库执行 SELECT 1，避免连接池卡住。"""
    connection = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=timeout,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return True
    finally:
        connection.close()


def _ensure_schema():
    global FULLTEXT_CONFIG

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")

            preferred = "chinese"
            cursor.execute("SELECT 1 FROM pg_ts_config WHERE cfgname = %s", (preferred,))
            FULLTEXT_CONFIG = preferred if cursor.fetchone() else "simple"

            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS styles (
                    id SERIAL PRIMARY KEY,
                    excerpt TEXT NOT NULL,
                    style_tag TEXT NOT NULL,
                    source TEXT,
                    embedding vector({VECTOR_DIM}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    manual_review TEXT,
                    upload_time TEXT,
                    source_file TEXT,
                    batch_id TEXT,
                    added_by TEXT
                )
            """)

            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_styles_style_tag ON styles (style_tag)
            """)
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_styles_excerpt_tsv
                ON styles USING GIN ({_word_tsv_expr(FULLTEXT_CONFIG)})
            """)
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_styles_excerpt_char_tsv
                ON styles USING GIN ({_char_tsv_expr(FULLTEXT_CONFIG)})
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_libraries (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    count INTEGER DEFAULT 0,
                    last_context TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS memory_items (
                    id SERIAL PRIMARY KEY,
                    mem_id TEXT NOT NULL,
                    chapter_id INTEGER,
                    excerpt TEXT NOT NULL,
                    embedding vector({VECTOR_DIM}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS chapter_id INTEGER
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_items_mem_id ON memory_items (mem_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_items_chapter_id ON memory_items (chapter_id)
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS memory_chapters (
                    id SERIAL PRIMARY KEY,
                    mem_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    word_count INTEGER DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    sort_order INTEGER DEFAULT 0
                )
            """)
            cursor.execute("""
                ALTER TABLE memory_chapters ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            """)
            cursor.execute("""
                ALTER TABLE memory_chapters ADD COLUMN IF NOT EXISTS sort_order INTEGER DEFAULT 0
            """)
            cursor.execute("""
                UPDATE memory_chapters SET sort_order = id WHERE sort_order IS NULL OR sort_order = 0
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS polish_history (
                    id SERIAL PRIMARY KEY,
                    work_id TEXT,
                    work_name TEXT NOT NULL DEFAULT '',
                    style TEXT NOT NULL DEFAULT '',
                    polish_mode TEXT NOT NULL DEFAULT 'normal',
                    status TEXT NOT NULL DEFAULT 'success',
                    total_paragraphs INTEGER NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    paragraphs JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_polish_history_work_created
                ON polish_history (work_id, created_at DESC)
            """)

            # 作品结构化记忆：人物、地点、关系、时间线、章节摘要与作者补充设定
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS work_memory_profiles (
                    mem_id TEXT PRIMARY KEY,
                    data JSONB NOT NULL DEFAULT '{}'::jsonb,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)

            # 后台任务持久化：整本导入、智能筛选、助手润色任务等，服务重启后可显示中断状态
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS background_jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_background_jobs_kind_updated
                ON background_jobs (kind, updated_at DESC)
            """)

            # 创作助手待确认操作与润色任务（重启后可恢复或安全失效）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS assistant_pending (
                    session_id TEXT PRIMARY KEY,
                    payload JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    expires_at TIMESTAMPTZ NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS assistant_polish_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    payload JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_assistant_polish_jobs_session
                ON assistant_polish_jobs (session_id, updated_at DESC)
            """)

            # schema 版本标记：当前版本 2（含作品记忆、后台任务持久化等表）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                INSERT INTO schema_meta (key, value) VALUES ('schema_version', '2')
                ON CONFLICT (key) DO UPDATE SET value = '2', updated_at = NOW()
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS style_cards (
                    style_tag TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    source_hash TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS style_keywords (
                    style_tag TEXT PRIMARY KEY,
                    keywords JSONB NOT NULL DEFAULT '[]'::jsonb,
                    source_hash TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_chapters_mem_id
                ON memory_chapters (mem_id, id DESC)
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS llm_usage_logs (
                    id BIGSERIAL PRIMARY KEY,
                    trace_id TEXT,
                    task_type TEXT NOT NULL,
                    model TEXT,
                    temperature DOUBLE PRECISION,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    latency_ms INTEGER DEFAULT 0,
                    retry_count INTEGER DEFAULT 0,
                    success BOOLEAN DEFAULT TRUE,
                    error TEXT,
                    cost_usd NUMERIC(18, 8) DEFAULT 0,
                    metadata JSONB DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_llm_usage_task_type ON llm_usage_logs (task_type)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_llm_usage_created_at ON llm_usage_logs (created_at DESC)
            """)


_ensure_schema()


def _row_to_dict(row) -> Dict[str, Any]:
    data = dict(row)
    data.pop("embedding", None)
    data["source"] = data.get("source") or ""
    data["created_at"] = str(data.get("created_at") or "")
    for key in ("manual_review", "upload_time", "source_file", "batch_id", "added_by"):
        data[key] = data.get(key) or ""
    return data


def count_records() -> int:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS total FROM styles")
            return int(cursor.fetchone()["total"])


def get_all_records() -> List[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT * FROM styles ORDER BY id ASC")
            return [_row_to_dict(row) for row in cursor.fetchall()]


def get_styles() -> List[str]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT DISTINCT style_tag FROM styles ORDER BY style_tag ASC")
            return [row["style_tag"] for row in cursor.fetchall()]


def list_records(
    style_tag: str,
    batch_id: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """按风格（可选批次）查询文段明细；过滤条件在 SQL 层完成并命中 style_tag 索引。"""
    sql = "SELECT * FROM styles WHERE style_tag = %s"
    params: List[Any] = [style_tag]
    if batch_id:
        sql += " AND batch_id = %s"
        params.append(batch_id)
    sql += " ORDER BY id ASC"
    if limit is not None:
        sql += " LIMIT %s OFFSET %s"
        params.extend([max(int(limit), 1), max(int(offset), 0)])

    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            return [_row_to_dict(row) for row in cursor.fetchall()]


def count_records_by_style(style_tag: str, batch_id: Optional[str] = None) -> int:
    """统计某个风格（可选批次）的文段数量，供风格详情分页使用。"""
    sql = "SELECT COUNT(*) AS total FROM styles WHERE style_tag = %s"
    params: List[Any] = [style_tag]
    if batch_id:
        sql += " AND batch_id = %s"
        params.append(batch_id)
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            return int(cursor.fetchone()["total"])


def log_llm_usage(
    task_type: str,
    model: str,
    temperature: float,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    latency_ms: int,
    retry_count: int,
    success: bool,
    error: Optional[str] = None,
    cost_usd: float = 0.0,
    trace_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """写入一条 LLM 调用观测记录，返回自增 id。"""
    sql = """
        INSERT INTO llm_usage_logs (
            trace_id, task_type, model, temperature,
            prompt_tokens, completion_tokens, total_tokens,
            latency_ms, retry_count, success, error, cost_usd, metadata
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
    """
    params = (
        trace_id,
        task_type,
        model,
        temperature,
        int(prompt_tokens or 0),
        int(completion_tokens or 0),
        int(total_tokens or 0),
        int(latency_ms or 0),
        int(retry_count or 0),
        bool(success),
        error,
        float(cost_usd or 0),
        Json(metadata or {}),
    )

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone()
            return int(row["id"]) if row else None


def update_llm_usage_metadata(log_id: Optional[int], metadata_patch: Dict[str, Any]) -> None:
    """把后续产生的字段（如质量指标）合并进已写入的观测记录。"""
    if not log_id or not metadata_patch:
        return

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE llm_usage_logs SET metadata = metadata || %s::jsonb WHERE id = %s",
                (Json(metadata_patch), int(log_id)),
            )


def summarize_llm_usage(task_type: Optional[str] = None) -> Dict[str, Any]:
    """汇总 LLM 调用观测数据；task_type 为空时统计全部。"""
    where = "WHERE task_type = %s" if task_type else ""
    params = (task_type,) if task_type else ()
    sql = f"""
        SELECT
            COUNT(*) AS total_requests,
            COUNT(*) FILTER (WHERE success) AS success_requests,
            COUNT(*) FILTER (WHERE NOT success) AS failed_requests,
            COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
            COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
            COALESCE(SUM(total_tokens), 0) AS total_tokens,
            COALESCE(AVG(total_tokens), 0) AS avg_total_tokens,
            COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
            COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
            COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms,
            COUNT(*) FILTER (WHERE retry_count > 0) AS retried_requests,
            COALESCE(SUM(retry_count), 0) AS total_retries
        FROM llm_usage_logs
        {where}
    """

    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone() or {}

    total_requests = int(row.get("total_requests") or 0)
    retried_requests = int(row.get("retried_requests") or 0)

    return {
        "task_type": task_type,
        "total_requests": total_requests,
        "success_requests": int(row.get("success_requests") or 0),
        "failed_requests": int(row.get("failed_requests") or 0),
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "total_tokens": int(row.get("total_tokens") or 0),
        "avg_total_tokens": float(row.get("avg_total_tokens") or 0),
        "total_cost_usd": float(row.get("total_cost_usd") or 0),
        "avg_latency_ms": float(row.get("avg_latency_ms") or 0),
        "p95_latency_ms": float(row.get("p95_latency_ms") or 0),
        "retried_requests": retried_requests,
        "total_retries": int(row.get("total_retries") or 0),
        "retry_rate": (retried_requests / total_requests) if total_requests else 0.0,
    }


def summarize_llm_usage_today() -> Dict[str, Any]:
    """统计今天（服务器本地自然日）的 Token 用量，只返回数量，不计算金额。"""
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM llm_usage_logs
                WHERE created_at >= date_trunc('day', now())
            """)
            row = cursor.fetchone() or {}
    return {
        "total_requests": int(row.get("total_requests") or 0),
        "prompt_tokens": int(row.get("prompt_tokens") or 0),
        "completion_tokens": int(row.get("completion_tokens") or 0),
        "total_tokens": int(row.get("total_tokens") or 0),
    }


def _normalize_embedding(value):
    if value is None:
        return None
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    elif hasattr(value, "to_list"):
        value = value.to_list()
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size != VECTOR_DIM:
        raise ValueError(f"向量维度错误：期望 {VECTOR_DIM}，实际 {vector.size}")
    return vector


def add_records(records_list: Iterable[Dict[str, Any]]) -> int:
    payload = []
    for record in records_list or []:
        excerpt = str(record.get("excerpt") or "").strip()
        style_tag = str(record.get("style_tag") or "").strip()
        if not excerpt or not style_tag:
            continue
        payload.append((
            excerpt,
            style_tag,
            record.get("source") or "custom_upload",
            _normalize_embedding(record.get("embedding")),
            record.get("manual_review") or "",
            record.get("upload_time") or "",
            record.get("source_file") or "",
            record.get("batch_id") or "",
            record.get("added_by") or "",
        ))

    if not payload:
        return 0

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO styles (
                    excerpt, style_tag, source, embedding,
                    manual_review, upload_time, source_file, batch_id, added_by
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, payload)
    return len(payload)


def ensure_style_visibility_table() -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS style_visibility (
                    style_tag TEXT PRIMARY KEY,
                    hidden BOOLEAN NOT NULL DEFAULT TRUE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )


def get_hidden_styles() -> set:
    try:
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT style_tag FROM style_visibility WHERE hidden = TRUE")
                return {row["style_tag"] for row in cursor.fetchall()}
    except Exception:  # noqa: BLE001 表未建时视为没有停用风格
        return set()


def set_style_hidden(style_tag: str, hidden: bool) -> None:
    ensure_style_visibility_table()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            if hidden:
                cursor.execute(
                    """
                    INSERT INTO style_visibility (style_tag, hidden, updated_at)
                    VALUES (%s, TRUE, NOW())
                    ON CONFLICT (style_tag) DO UPDATE SET hidden = TRUE, updated_at = NOW()
                    """,
                    (style_tag,),
                )
            else:
                cursor.execute("DELETE FROM style_visibility WHERE style_tag = %s", (style_tag,))


def is_style_hidden(style_tag: str) -> bool:
    try:
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT hidden FROM style_visibility WHERE style_tag = %s",
                    (style_tag,),
                )
                row = cursor.fetchone()
                return bool(row and row["hidden"])
    except Exception:  # noqa: BLE001
        return False


def delete_style(style_tag: str) -> int:
    ensure_style_visibility_table()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM styles WHERE style_tag = %s", (style_tag,))
            deleted = int(cursor.rowcount or 0)
            cursor.execute("DELETE FROM style_visibility WHERE style_tag = %s", (style_tag,))
            return deleted


def rename_style(old_tag: str, new_tag: str) -> int:
    if not old_tag or not new_tag:
        return 0
    ensure_style_visibility_table()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE styles SET style_tag = %s WHERE style_tag = %s",
                (new_tag, old_tag),
            )
            cursor.execute(
                "UPDATE style_visibility SET style_tag = %s, updated_at = NOW() WHERE style_tag = %s",
                (new_tag, old_tag),
            )
            return cursor.rowcount


def get_style_embeddings(style_tag: str) -> Dict[int, np.ndarray]:
    """直接读取某个风格已入库的向量，避免文风画像首次构建时重新编码全部片段。"""
    with _connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, embedding FROM styles WHERE style_tag = %s AND embedding IS NOT NULL",
                (style_tag,),
            )
            rows = cursor.fetchall()
    result: Dict[int, np.ndarray] = {}
    for row in rows:
        vector = _normalize_embedding(row.get("embedding"))
        if vector is not None:
            result[int(row["id"])] = vector
    return result


def update_record_excerpt(record_id: int, excerpt: str, embedding=None) -> int:
    """只改文段正文（可选同步更新向量），用于清洗编码残渣。

    清洗会改动标点，向量理论上会变；传 embedding 时一并重算，检索口径才不会漂。
    """
    if embedding is None:
        sql = "UPDATE styles SET excerpt = %s WHERE id = %s"
        params: tuple = (excerpt, int(record_id))
    else:
        sql = "UPDATE styles SET excerpt = %s, embedding = %s WHERE id = %s"
        params = (excerpt, embedding, int(record_id))

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            return cursor.rowcount


def delete_records_by_ids(ids: Iterable[int]) -> int:
    normalized = []
    for value in ids or []:
        try:
            normalized.append(int(value))
        except (TypeError, ValueError):
            continue
    if not normalized:
        return 0

    placeholders = ",".join("%s" for _ in normalized)
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM styles WHERE id IN ({placeholders})",
                normalized,
            )
            return cursor.rowcount


def dense_search(query_vector, style_tag: str, limit: int = 50):
    vector = _normalize_embedding(query_vector)
    if vector is None:
        return []
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, excerpt, embedding <-> %s::vector AS distance
                FROM styles
                WHERE style_tag = %s AND embedding IS NOT NULL
                ORDER BY distance ASC
                LIMIT %s
            """, (vector, style_tag, max(int(limit), 1)))
            return cursor.fetchall()


_FULLTEXT_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "就", "都", "而", "及", "与", "也",
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那", "这个", "那个",
    "一个", "没有", "自己", "什么", "怎么", "时候", "现在", "可以", "因为", "所以",
    "但是", "如果", "已经", "还是", "只是", "这样", "那样", "一下", "一点", "然后",
}


def _quote_tsquery_token(token: str) -> str:
    return "'" + token.replace("'", "''") + "'"


def _clean_jieba_tokens(query: str) -> List[str]:
    """用 jieba 分词，过滤标点/停用词，保留长度 >= 1 的词。"""
    cleaned = []
    for token in jieba.cut(str(query or "")):
        token = re.sub(r"[^\w\u4e00-\u9fff]+", "", str(token).strip())
        if not token or token in _FULLTEXT_STOPWORDS:
            continue
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", token):
            continue
        if token not in cleaned:
            cleaned.append(token)
    return cleaned


def _build_tsquery(query: str) -> str:
    """词级 tsquery：分词结果用 OR 拼接，长段落查询不会因 AND 过严而零命中。"""
    tokens = _clean_jieba_tokens(query)
    if not tokens:
        return ""
    return " | ".join(_quote_tsquery_token(token) for token in tokens)


def _build_character_tsquery(query: str) -> str:
    """simple 配置不会切分中文，构造单字 OR tsquery 作为兜底（已剔除停用词）。"""
    chars = []
    for char in str(query or ""):
        if char in chars or char in _FULLTEXT_STOPWORDS:
            continue
        if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", char):
            chars.append(char)
    if not chars:
        return ""
    return " | ".join(_quote_tsquery_token(char) for char in chars)


def fulltext_search(query: str, style_tag: str, limit: int = 50):
    """Python 端 jieba 分词 + PostgreSQL 全文检索。

    词级与单字级 tsquery 均使用 OR 拼接，避免长段落查询因 AND 条件过严而零命中；
    检索表达式中的配置名以字面量拼接，与 GIN 索引表达式完全一致，保证索引可被使用。
    """
    tsquery = _build_tsquery(query)
    if not tsquery:
        return []

    char_tsquery = _build_character_tsquery(query)
    config = _fulltext_config()
    word_expr = _word_tsv_expr(config)
    char_expr = _char_tsv_expr(config)

    sql = f"""
        SELECT id, excerpt,
               GREATEST(
                 ts_rank({word_expr}, to_tsquery('{config}', %s)),
                 ts_rank({char_expr}, to_tsquery('{config}', %s))
               ) AS rank
        FROM styles
        WHERE style_tag = %s
          AND (
                {word_expr} @@ to_tsquery('{config}', %s)
             OR (
                    %s <> ''
                AND {char_expr} @@ to_tsquery('{config}', %s)
              )
          )
        ORDER BY rank DESC
        LIMIT %s
    """
    params = (
        tsquery,
        char_tsquery or tsquery,
        style_tag,
        tsquery,
        char_tsquery,
        char_tsquery or tsquery,
        max(int(limit), 1),
    )

    try:
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, params)
                return cursor.fetchall()
    except psycopg2.Error:
        fallback_sql = f"""
            SELECT id, excerpt,
                   ts_rank({word_expr}, plainto_tsquery('{config}', %s)) AS rank
            FROM styles
            WHERE style_tag = %s
              AND {word_expr} @@ plainto_tsquery('{config}', %s)
            ORDER BY rank DESC
            LIMIT %s
        """
        fallback_params = (
            query,
            style_tag,
            query,
            max(int(limit), 1),
        )
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(fallback_sql, fallback_params)
                return cursor.fetchall()


def get_memory_list() -> List[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT m.id, m.name, m.count, m.last_context, m.created_at,
                       (SELECT COUNT(*) FROM memory_chapters c WHERE c.mem_id = m.id) AS chapter_count,
                       (SELECT c.title FROM memory_chapters c WHERE c.mem_id = m.id ORDER BY c.id DESC LIMIT 1) AS latest_chapter_title,
                       (SELECT MAX(c.created_at) FROM memory_chapters c WHERE c.mem_id = m.id) AS latest_chapter_at
                FROM memory_libraries m
                ORDER BY m.id ASC
            """)
            return [dict(row) for row in cursor.fetchall()]


def get_memory_record(mem_id: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, name, count, last_context
                FROM memory_libraries
                WHERE id = %s
            """, (mem_id,))
            row = cursor.fetchone()
            return dict(row) if row else None


def create_memory(name: str) -> Dict[str, Any]:
    name = str(name or "").strip()
    if not name:
        raise ValueError("记忆库名称不能为空")

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT COALESCE(MAX(CAST(SUBSTRING(id FROM 5) AS INTEGER)), 0) + 1 AS next_num
                FROM memory_libraries
                WHERE id ~ '^mem_[0-9]+$'
            """)
            next_num = int(cursor.fetchone()["next_num"])
            mem_id = f"mem_{next_num}"
            cursor.execute("""
                INSERT INTO memory_libraries (id, name, count, last_context)
                VALUES (%s, %s, 0, '')
                RETURNING id, name, count, last_context
            """, (mem_id, name))
            return dict(cursor.fetchone())


def rename_memory(mem_id: str, name: str) -> bool:
    name = str(name or "").strip()
    if not name:
        raise ValueError("作品名称不能为空")
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("UPDATE memory_libraries SET name = %s WHERE id = %s", (name, mem_id))
            return cursor.rowcount > 0


def delete_memory(mem_id: str) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM memory_items WHERE mem_id = %s", (mem_id,))
            cursor.execute("DELETE FROM memory_chapters WHERE mem_id = %s", (mem_id,))
            cursor.execute("DELETE FROM work_memory_profiles WHERE mem_id = %s", (mem_id,))
            cursor.execute("DELETE FROM memory_libraries WHERE id = %s", (mem_id,))
            return cursor.rowcount > 0


def add_memory_items(mem_id: str, texts: List[str], embeddings, chapter_id: Optional[int] = None) -> int:
    texts = list(texts or [])
    embeddings = list(embeddings) if embeddings is not None else []
    payload = []
    for text, embedding in zip(texts, embeddings):
        text = str(text or "").strip()
        if not text:
            continue
        payload.append((mem_id, chapter_id, text, _normalize_embedding(embedding)))
    if not payload:
        return 0

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO memory_items (mem_id, chapter_id, excerpt, embedding)
                VALUES (%s, %s, %s, %s)
            """, payload)
            cursor.execute("""
                UPDATE memory_libraries
                SET count = (SELECT COUNT(*) FROM memory_items WHERE mem_id = %s),
                    last_context = %s
                WHERE id = %s
            """, (mem_id, str(texts[-1])[-200:], mem_id))
    return len(payload)


def create_memory_chapter(mem_id: str, title: str, content: str) -> Dict[str, Any]:
    title = str(title or "").strip() or "未命名章节"
    content = str(content or "").strip()
    if not content:
        raise ValueError("章节内容不能为空")
    word_count = len("".join(content.split()))
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COALESCE(MAX(sort_order), 0) + 1 AS next_order FROM memory_chapters WHERE mem_id = %s",
                (mem_id,),
            )
            next_order = int(cursor.fetchone()["next_order"])
            cursor.execute("""
                INSERT INTO memory_chapters (mem_id, title, content, word_count, sort_order)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, mem_id, title, word_count, created_at, updated_at, sort_order
            """, (mem_id, title, content, word_count, next_order))
            return dict(cursor.fetchone())


def list_memory_chapters(mem_id: str) -> List[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, mem_id, title, word_count, created_at, updated_at, sort_order,
                       LEFT(REGEXP_REPLACE(content, '\\s+', ' ', 'g'), 90) AS preview
                FROM memory_chapters
                WHERE mem_id = %s
                ORDER BY sort_order ASC, id ASC
            """, (mem_id,))
            return [dict(row) for row in cursor.fetchall()]


def list_memory_chapters_for_export(mem_id: str) -> List[Dict[str, Any]]:
    """按用户调整后的章节顺序返回作品全部章节正文，用于整本导出。"""
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, mem_id, title, content, word_count, created_at, updated_at, sort_order
                FROM memory_chapters
                WHERE mem_id = %s
                ORDER BY sort_order ASC, id ASC
            """, (mem_id,))
            return [dict(row) for row in cursor.fetchall()]


def reorder_memory_chapters(mem_id: str, chapter_ids: List[int]) -> List[Dict[str, Any]]:
    """按传入的章节 ID 顺序重排作品章节；未传入的章节保持在末尾。"""
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT id FROM memory_chapters WHERE mem_id = %s ORDER BY sort_order ASC, id ASC", (mem_id,))
            existing = [int(row["id"]) for row in cursor.fetchall()]
            wanted = []
            for raw in chapter_ids or []:
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    continue
                if value in existing and value not in wanted:
                    wanted.append(value)
            ordered = wanted + [value for value in existing if value not in wanted]
            for position, chapter_id in enumerate(ordered, start=1):
                cursor.execute(
                    "UPDATE memory_chapters SET sort_order = %s WHERE id = %s AND mem_id = %s",
                    (position, chapter_id, mem_id),
                )
    return list_memory_chapters(mem_id)


def get_memory_chapter(chapter_id: int) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, mem_id, title, content, word_count, created_at, updated_at, sort_order
                FROM memory_chapters
                WHERE id = %s
            """, (chapter_id,))
            row = cursor.fetchone()
            return dict(row) if row else None


def delete_memory_chapter(chapter_id: int) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT mem_id FROM memory_chapters WHERE id = %s", (chapter_id,))
            row = cursor.fetchone()
            if not row:
                return False
            mem_id = row["mem_id"]
            cursor.execute("DELETE FROM memory_items WHERE chapter_id = %s", (chapter_id,))
            cursor.execute("DELETE FROM memory_chapters WHERE id = %s", (chapter_id,))
            cursor.execute(
                "SELECT excerpt FROM memory_items WHERE mem_id = %s ORDER BY id DESC LIMIT 1",
                (mem_id,),
            )
            latest = cursor.fetchone()
            last_context = latest["excerpt"][-200:] if latest else ""
            cursor.execute("""
                UPDATE memory_libraries
                SET count = (SELECT COUNT(*) FROM memory_items WHERE mem_id = %s),
                    last_context = %s
                WHERE id = %s
            """, (mem_id, last_context, mem_id))
            return True


def update_memory_chapter(
    chapter_id: int,
    title: Optional[str] = None,
    content: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """更新已保存章节的标题和/或正文，返回更新后的章节摘要。"""
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, mem_id, title, content FROM memory_chapters WHERE id = %s",
                (chapter_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            new_title = str(title).strip() if title is not None else row["title"]
            new_title = new_title or "未命名章节"
            new_content = str(content).strip() if content is not None else row["content"]
            if not new_content:
                raise ValueError("章节内容不能为空")
            word_count = len("".join(new_content.split()))
            cursor.execute("""
                UPDATE memory_chapters
                SET title = %s, content = %s, word_count = %s, updated_at = NOW()
                WHERE id = %s
                RETURNING id, mem_id, title, word_count, created_at, updated_at, sort_order
            """, (new_title, new_content, word_count, chapter_id))
            return dict(cursor.fetchone())


def delete_memory_items_by_chapter(chapter_id: int) -> int:
    """删除某章节关联的记忆片段，用于章节正文更新后重新切片入库。"""
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM memory_items WHERE chapter_id = %s", (chapter_id,))
            return int(cursor.rowcount or 0)


def refresh_memory_library_stats(mem_id: str) -> None:
    """重新统计作品记忆片段数量与最新上下文。"""
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT excerpt FROM memory_items WHERE mem_id = %s ORDER BY id DESC LIMIT 1",
                (mem_id,),
            )
            latest = cursor.fetchone()
            last_context = latest["excerpt"][-200:] if latest else ""
            cursor.execute("""
                UPDATE memory_libraries
                SET count = (SELECT COUNT(*) FROM memory_items WHERE mem_id = %s),
                    last_context = %s
                WHERE id = %s
            """, (mem_id, last_context, mem_id))


def get_work_memory_profile(mem_id: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT mem_id, data, updated_at FROM work_memory_profiles WHERE mem_id = %s",
                (mem_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            data = row["data"] if isinstance(row["data"], dict) else {}
            data = dict(data)
            data["updated_at"] = str(row.get("updated_at") or "")
            return data


def save_work_memory_profile(mem_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    payload = Json(data or {})
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO work_memory_profiles (mem_id, data, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (mem_id) DO UPDATE
                SET data = EXCLUDED.data, updated_at = NOW()
                RETURNING mem_id, data, updated_at
            """, (mem_id, payload))
            row = dict(cursor.fetchone())
            result = dict(row.get("data") or {})
            result["updated_at"] = str(row.get("updated_at") or "")
            return result


# ------------------------------------------------------------------ 后台任务与助手状态持久化

def upsert_background_job(job_id: str, kind: str, status: str, payload: Dict[str, Any]) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO background_jobs (job_id, kind, status, payload, created_at, updated_at)
                VALUES (%s, %s, %s, %s, NOW(), NOW())
                ON CONFLICT (job_id) DO UPDATE
                SET status = EXCLUDED.status, payload = EXCLUDED.payload, updated_at = NOW()
            """, (job_id, kind, status, Json(payload or {})))


def get_background_job(job_id: str, kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            if kind:
                cursor.execute(
                    "SELECT job_id, kind, status, payload, created_at, updated_at FROM background_jobs WHERE job_id = %s AND kind = %s",
                    (job_id, kind),
                )
            else:
                cursor.execute(
                    "SELECT job_id, kind, status, payload, created_at, updated_at FROM background_jobs WHERE job_id = %s",
                    (job_id,),
                )
            row = cursor.fetchone()
            if not row:
                return None
            payload = dict(row.get("payload") or {})
            payload.setdefault("job_id", row["job_id"])
            payload["status"] = row["status"]
            return payload


def mark_background_jobs_interrupted(kind: str, message: str) -> int:
    """服务重启后把遗留的 queued/running 任务标记为已中断，避免页面一直转圈。"""
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT job_id, payload FROM background_jobs
                WHERE kind = %s AND status IN ('queued', 'running')
            """, (kind,))
            rows = cursor.fetchall()
            for row in rows:
                payload = dict(row.get("payload") or {})
                payload["status"] = "interrupted"
                payload["stage"] = "已中断"
                payload["message"] = message
                payload["error"] = message
                payload["retryable"] = True
                cursor.execute("""
                    UPDATE background_jobs
                    SET status = 'interrupted', payload = %s, updated_at = NOW()
                    WHERE job_id = %s
                """, (Json(payload), row["job_id"]))
            return len(rows)


def delete_background_job(job_id: str) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM background_jobs WHERE job_id = %s", (job_id,))
            return cursor.rowcount > 0


def delete_assistant_polish_job(job_id: str) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM assistant_polish_jobs WHERE job_id = %s", (job_id,))
            return cursor.rowcount > 0


def list_background_jobs(kind: str, limit: int = 20) -> List[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT job_id, status, payload, created_at, updated_at FROM background_jobs
                WHERE kind = %s ORDER BY updated_at DESC LIMIT %s
            """, (kind, max(1, int(limit))))
            results = []
            for row in cursor.fetchall():
                payload = dict(row.get("payload") or {})
                payload.setdefault("job_id", row["job_id"])
                payload["status"] = row["status"]
                results.append(payload)
            return results


def save_assistant_pending(session_id: str, payload: Dict[str, Any], ttl_seconds: int = 1800) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO assistant_pending (session_id, payload, created_at, expires_at)
                VALUES (%s, %s, NOW(), NOW() + (%s || ' seconds')::interval)
                ON CONFLICT (session_id) DO UPDATE
                SET payload = EXCLUDED.payload, created_at = NOW(), expires_at = EXCLUDED.expires_at
            """, (session_id, Json(payload or {}), int(ttl_seconds)))


def get_assistant_pending(session_id: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT payload FROM assistant_pending
                WHERE session_id = %s AND expires_at > NOW()
            """, (session_id,))
            row = cursor.fetchone()
            return dict(row.get("payload") or {}) if row else None


def delete_assistant_pending(session_id: str) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM assistant_pending WHERE session_id = %s", (session_id,))


def cleanup_expired_assistant_pending() -> int:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM assistant_pending WHERE expires_at <= NOW()")
            return int(cursor.rowcount or 0)


def save_assistant_polish_job(job_id: str, session_id: str, payload: Dict[str, Any]) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO assistant_polish_jobs (job_id, session_id, payload, created_at, updated_at)
                VALUES (%s, %s, %s, NOW(), NOW())
                ON CONFLICT (job_id) DO UPDATE
                SET session_id = EXCLUDED.session_id, payload = EXCLUDED.payload, updated_at = NOW()
            """, (job_id, session_id or "", Json(payload or {})))


def get_assistant_polish_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT session_id, payload FROM assistant_polish_jobs WHERE job_id = %s",
                (job_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            payload = dict(row.get("payload") or {})
            payload["session_id"] = row.get("session_id") or ""
            return payload


def get_latest_assistant_polish_job(session_id: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT session_id, payload FROM assistant_polish_jobs
                WHERE session_id = %s ORDER BY updated_at DESC LIMIT 1
            """, (session_id or "default",))
            row = cursor.fetchone()
            if not row:
                return None
            payload = dict(row.get("payload") or {})
            payload["session_id"] = row.get("session_id") or ""
            return payload


def get_schema_version() -> str:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'")
            row = cursor.fetchone()
            return str(row["value"]) if row else "0"


def update_record_excerpt(record_id: int, style_tag: str, text: str, embedding) -> int:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                UPDATE styles
                SET excerpt = %s, embedding = %s, manual_review = 'accepted'
                WHERE id = %s AND style_tag = %s
            """, (text, _normalize_embedding(embedding), int(record_id), style_tag))
            return cursor.rowcount


def memory_search_candidates(
    mem_id: str,
    query_vector,
    keywords: Optional[List[str]] = None,
    dense_limit: int = 20,
    keyword_limit: int = 20,
    recent_limit: int = 8,
) -> List[Dict[str, Any]]:
    """记忆库候选召回：语义相近 + 命中人名/设定词 + 最近章节，三路合并去重。"""
    vector = _normalize_embedding(query_vector)
    if vector is None:
        return []
    words = [str(word).strip() for word in (keywords or []) if str(word).strip()][:6]
    combined: Dict[int, Dict[str, Any]] = {}
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, chapter_id, excerpt, embedding <-> %s::vector AS distance
                FROM memory_items
                WHERE mem_id = %s AND embedding IS NOT NULL
                ORDER BY distance ASC
                LIMIT %s
            """, (vector, mem_id, max(int(dense_limit), 1)))
            for row in cursor.fetchall():
                combined[int(row["id"])] = dict(row)

            if words:
                conditions = " OR ".join(["STRPOS(excerpt, %s) > 0"] * len(words))
                params = [vector, mem_id, *words, max(int(keyword_limit), 1)]
                cursor.execute(f"""
                    SELECT id, chapter_id, excerpt, embedding <-> %s::vector AS distance
                    FROM memory_items
                    WHERE mem_id = %s AND embedding IS NOT NULL AND ({conditions})
                    ORDER BY chapter_id DESC NULLS LAST, id DESC
                    LIMIT %s
                """, params)
                for row in cursor.fetchall():
                    combined.setdefault(int(row["id"]), dict(row))

            cursor.execute("""
                SELECT id, chapter_id, excerpt, embedding <-> %s::vector AS distance
                FROM memory_items
                WHERE mem_id = %s AND embedding IS NOT NULL
                ORDER BY chapter_id DESC NULLS LAST, id DESC
                LIMIT %s
            """, (vector, mem_id, max(int(recent_limit), 1)))
            for row in cursor.fetchall():
                combined.setdefault(int(row["id"]), dict(row))
    return list(combined.values())


def get_style_card(style_tag: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT style_tag, content, source_hash, updated_at FROM style_cards WHERE style_tag = %s",
                (style_tag,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None


def save_style_card(style_tag: str, content: str, source_hash: str) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO style_cards (style_tag, content, source_hash, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (style_tag) DO UPDATE
                SET content = EXCLUDED.content,
                    source_hash = EXCLUDED.source_hash,
                    updated_at = NOW()
            """, (style_tag, content, source_hash))


def rename_style_card(old_tag: str, new_tag: str) -> None:
    if not old_tag or not new_tag or old_tag == new_tag:
        return
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE style_cards SET style_tag = %s, updated_at = NOW() WHERE style_tag = %s",
                (new_tag, old_tag),
            )
            cursor.execute(
                "UPDATE style_keywords SET style_tag = %s, updated_at = NOW() WHERE style_tag = %s",
                (new_tag, old_tag),
            )


def delete_style_card(style_tag: str) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM style_cards WHERE style_tag = %s", (style_tag,))
            cursor.execute("DELETE FROM style_keywords WHERE style_tag = %s", (style_tag,))


def get_style_keywords(style_tag: str) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT style_tag, keywords, source_hash, updated_at FROM style_keywords WHERE style_tag = %s",
                (style_tag,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            if not isinstance(data.get("keywords"), list):
                data["keywords"] = []
            return data


def save_style_keywords(style_tag: str, keywords: List[str], source_hash: str) -> None:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO style_keywords (style_tag, keywords, source_hash, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (style_tag) DO UPDATE
                SET keywords = EXCLUDED.keywords,
                    source_hash = EXCLUDED.source_hash,
                    updated_at = NOW()
            """, (style_tag, Json(list(keywords or [])), source_hash))


def memory_dense_search(mem_id: str, query_vector, limit: int = 2):
    vector = _normalize_embedding(query_vector)
    if vector is None:
        return []
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT excerpt, embedding <-> %s::vector AS distance
                FROM memory_items
                WHERE mem_id = %s AND embedding IS NOT NULL
                ORDER BY distance ASC
                LIMIT %s
            """, (vector, mem_id, max(int(limit), 1)))
            return [row["excerpt"] for row in cursor.fetchall()]


def migrate_legacy_library(model_embed, force: bool = False) -> int:
    """一次性迁移 SQLite 或 JSONL 旧语料到 PostgreSQL，并写入 BGE 向量。"""
    if count_records() > 0 and not force:
        return 0

    records = []

    if LEGACY_SQLITE_PATH.exists():
        sqlite_conn = sqlite3.connect(str(LEGACY_SQLITE_PATH))
        sqlite_conn.row_factory = sqlite3.Row
        rows = sqlite_conn.execute("SELECT * FROM styles ORDER BY id ASC").fetchall()
        sqlite_conn.close()
        for row in rows:
            data = dict(row)
            records.append({
                "excerpt": data.get("excerpt") or "",
                "style_tag": data.get("style_tag") or "未分类",
                "source": data.get("source") or "legacy_sqlite",
                "manual_review": data.get("manual_review") or "",
                "upload_time": data.get("upload_time") or "",
                "source_file": data.get("source_file") or "",
                "batch_id": data.get("batch_id") or "",
                "added_by": data.get("added_by") or "",
            })
    elif LEGACY_JSONL_PATH.exists():
        with LEGACY_JSONL_PATH.open("r", encoding="utf-8") as file_in:
            for line in file_in:
                if not line.strip():
                    continue
                data = json.loads(line)
                records.append({
                    "excerpt": data.get("excerpt") or "",
                    "style_tag": data.get("style_tag") or "未分类",
                    "source": data.get("source") or "legacy_jsonl",
                    "manual_review": data.get("manual_review") or "",
                    "upload_time": data.get("upload_time") or "",
                    "source_file": data.get("source_file") or "",
                    "batch_id": data.get("batch_id") or "",
                    "added_by": data.get("added_by") or "",
                })

    records = [item for item in records if item["excerpt"].strip()]
    if not records:
        return 0

    texts = [item["excerpt"] for item in records]
    vectors = []
    for start in range(0, len(texts), 50):
        batch = texts[start:start + 50]
        vectors.append(model_embed.encode(batch, normalize_embeddings=True))
    embeddings = np.vstack(vectors).astype("float32")

    for record, embedding in zip(records, embeddings):
        record["embedding"] = embedding

    if force:
        with _lock, _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("TRUNCATE TABLE styles RESTART IDENTITY")

    return add_records(records)


# ------------------------------------------------------------------ 润色历史

def _history_summary_row(row) -> Dict[str, Any]:
    data = dict(row)
    data["created_at"] = str(data.get("created_at") or "")
    data["updated_at"] = str(data.get("updated_at") or "")
    return data


def save_polish_history(payload: Dict[str, Any]) -> Dict[str, Any]:
    """保存一次整章润色的结果快照，供历史记录页查看、复制和导出。"""
    paragraphs = payload.get("paragraphs") if isinstance(payload.get("paragraphs"), list) else []
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO polish_history (
                    work_id, work_name, style, polish_mode, status,
                    total_paragraphs, success_count, failed_count, skipped_count,
                    prompt_tokens, completion_tokens, total_tokens, paragraphs
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
            """, (
                str(payload.get("work_id") or ""),
                str(payload.get("work_name") or ""),
                str(payload.get("style") or ""),
                str(payload.get("polish_mode") or "normal"),
                str(payload.get("status") or "success"),
                int(payload.get("total_paragraphs") or len(paragraphs)),
                int(payload.get("success_count") or 0),
                int(payload.get("failed_count") or 0),
                int(payload.get("skipped_count") or 0),
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(usage.get("total_tokens") or 0),
                Json(paragraphs),
            ))
            return dict(cursor.fetchone())


def update_polish_history(history_id: int, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    paragraphs = payload.get("paragraphs") if isinstance(payload.get("paragraphs"), list) else []
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                UPDATE polish_history
                SET work_name = %s, style = %s, polish_mode = %s, status = %s,
                    total_paragraphs = %s, success_count = %s, failed_count = %s,
                    skipped_count = %s, prompt_tokens = %s, completion_tokens = %s,
                    total_tokens = %s, paragraphs = %s, updated_at = NOW()
                WHERE id = %s
                RETURNING *
            """, (
                str(payload.get("work_name") or ""),
                str(payload.get("style") or ""),
                str(payload.get("polish_mode") or "normal"),
                str(payload.get("status") or "success"),
                int(payload.get("total_paragraphs") or len(paragraphs)),
                int(payload.get("success_count") or 0),
                int(payload.get("failed_count") or 0),
                int(payload.get("skipped_count") or 0),
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(usage.get("total_tokens") or 0),
                Json(paragraphs),
                int(history_id),
            ))
            row = cursor.fetchone()
            return dict(row) if row else None


def list_polish_history(work_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    limit = max(1, min(int(limit or 30), 100))
    with _connection() as connection:
        with connection.cursor() as cursor:
            if work_id:
                cursor.execute("""
                    SELECT id, work_id, work_name, style, polish_mode, status,
                           total_paragraphs, success_count, failed_count, skipped_count,
                           prompt_tokens, completion_tokens, total_tokens, created_at, updated_at
                    FROM polish_history
                    WHERE work_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                """, (str(work_id), limit))
            else:
                cursor.execute("""
                    SELECT id, work_id, work_name, style, polish_mode, status,
                           total_paragraphs, success_count, failed_count, skipped_count,
                           prompt_tokens, completion_tokens, total_tokens, created_at, updated_at
                    FROM polish_history
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                """, (limit,))
            return [_history_summary_row(row) for row in cursor.fetchall()]


def get_polish_history(history_id: int) -> Optional[Dict[str, Any]]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT * FROM polish_history WHERE id = %s", (int(history_id),))
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            data["created_at"] = str(data.get("created_at") or "")
            data["updated_at"] = str(data.get("updated_at") or "")
            return data


def delete_polish_history(history_id: int) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM polish_history WHERE id = %s", (int(history_id),))
            return cursor.rowcount > 0


def list_recent_llm_errors(limit: int = 5) -> List[Dict[str, Any]]:
    """最近失败的模型调用（只返回任务类型、错误摘要与时间，不返回原文/密钥）。"""
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT id, trace_id, task_type, model, error, created_at
                FROM llm_usage_logs
                WHERE success = FALSE
                ORDER BY created_at DESC
                LIMIT %s
            """, (max(1, int(limit)),))
            rows = []
            for row in cursor.fetchall():
                data = dict(row)
                data["created_at"] = str(data.get("created_at") or "")
                rows.append(data)
            return rows


def count_jobs_by_status(kind: Optional[str] = None) -> Dict[str, int]:
    with _connection() as connection:
        with connection.cursor() as cursor:
            if kind:
                cursor.execute(
                    "SELECT status, COUNT(*) AS total FROM background_jobs WHERE kind = %s GROUP BY status",
                    (kind,),
                )
            else:
                cursor.execute("SELECT status, COUNT(*) AS total FROM background_jobs GROUP BY status")
            return {str(row["status"]): int(row["total"]) for row in cursor.fetchall()}
