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


DB_HOST = os.getenv("NOVEL_DB_HOST", "127.0.0.1")
DB_PORT = int(os.getenv("NOVEL_DB_PORT", "5432"))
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
                    excerpt TEXT NOT NULL,
                    embedding vector({VECTOR_DIM}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_items_mem_id ON memory_items (mem_id)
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


def list_records(style_tag: str, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """按风格（可选批次）查询文段明细；过滤条件在 SQL 层完成并命中 style_tag 索引。"""
    sql = "SELECT * FROM styles WHERE style_tag = %s"
    params: List[Any] = [style_tag]
    if batch_id:
        sql += " AND batch_id = %s"
        params.append(batch_id)
    sql += " ORDER BY id ASC"

    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            return [_row_to_dict(row) for row in cursor.fetchall()]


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


def _normalize_embedding(value):
    if value is None:
        return None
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


def delete_style(style_tag: str) -> int:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM styles WHERE style_tag = %s", (style_tag,))
            return cursor.rowcount


def rename_style(old_tag: str, new_tag: str) -> int:
    if not old_tag or not new_tag:
        return 0
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE styles SET style_tag = %s WHERE style_tag = %s",
                (new_tag, old_tag),
            )
            return cursor.rowcount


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
                SELECT id, name, count, last_context
                FROM memory_libraries
                ORDER BY id ASC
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


def delete_memory(mem_id: str) -> bool:
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM memory_items WHERE mem_id = %s", (mem_id,))
            cursor.execute("DELETE FROM memory_libraries WHERE id = %s", (mem_id,))
            return cursor.rowcount > 0


def add_memory_items(mem_id: str, texts: List[str], embeddings) -> int:
    payload = []
    for text, embedding in zip(texts or [], embeddings or []):
        text = str(text or "").strip()
        if not text:
            continue
        payload.append((mem_id, text, _normalize_embedding(embedding)))
    if not payload:
        return 0

    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO memory_items (mem_id, excerpt, embedding)
                VALUES (%s, %s, %s)
            """, payload)
            cursor.execute("""
                UPDATE memory_libraries
                SET count = (SELECT COUNT(*) FROM memory_items WHERE mem_id = %s),
                    last_context = %s
                WHERE id = %s
            """, (mem_id, str(texts[-1])[-200:], mem_id))
    return len(payload)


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
