"""agent_runs / agent_events / agent_checkpoints / agent_approvals 的建表与读写。

阶段 B 在阶段 A 基础上只做加法：
- agent_runs 增加队列与租约字段（source_text / worker_id / lease_expires_at / cancel_requested / event_seq）；
- 新增 agent_checkpoints 保存每个节点结束后的完整 AgentState 快照，用于崩溃恢复；
- 新增 agent_approvals 持久化人工审批决定，worker 重启后也能恢复；
- 队列直接使用 PostgreSQL 的 FOR UPDATE SKIP LOCKED，不额外引入 Redis。
"""

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from psycopg2.extras import Json

from database import _connection, _lock

logger = logging.getLogger(__name__)

_SCHEMA_READY = False

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS agent_runs (
        id UUID PRIMARY KEY,
        user_id TEXT NOT NULL,
        project_id TEXT,
        idempotency_key TEXT UNIQUE,
        goal TEXT NOT NULL,
        config JSONB NOT NULL,
        input_hash TEXT NOT NULL,
        source_text TEXT,
        status TEXT NOT NULL,
        error_code TEXT,
        error_message TEXT,
        token_in INT DEFAULT 0,
        token_out INT DEFAULT 0,
        cost_usd NUMERIC(12, 6) DEFAULT 0,
        worker_id TEXT,
        lease_expires_at TIMESTAMPTZ,
        cancel_requested BOOLEAN DEFAULT FALSE,
        event_seq INT DEFAULT 0,
        created_at TIMESTAMPTZ DEFAULT now(),
        started_at TIMESTAMPTZ,
        finished_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS source_text TEXT",
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS worker_id TEXT",
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ",
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN DEFAULT FALSE",
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS event_seq INT DEFAULT 0",
    "ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT now()",
    """
    CREATE TABLE IF NOT EXISTS agent_events (
        id BIGSERIAL PRIMARY KEY,
        run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
        seq INT NOT NULL,
        type TEXT NOT NULL,
        payload JSONB NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now(),
        UNIQUE (run_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_checkpoints (
        run_id UUID NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
        seq INT NOT NULL,
        node TEXT,
        state JSONB NOT NULL,
        created_at TIMESTAMPTZ DEFAULT now(),
        PRIMARY KEY (run_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_approvals (
        run_id UUID PRIMARY KEY REFERENCES agent_runs(id) ON DELETE CASCADE,
        decision TEXT NOT NULL,
        feedback TEXT DEFAULT '',
        decided_by TEXT DEFAULT 'api',
        decided_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_rate_limits (
        user_id TEXT NOT NULL,
        action TEXT NOT NULL,
        window_start TIMESTAMPTZ NOT NULL,
        count INT NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, action, window_start)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_workers (
        worker_id TEXT PRIMARY KEY,
        last_seen TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_agent_events_run_seq ON agent_events (run_id, seq)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_status ON agent_runs (status)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_idempotency ON agent_runs (idempotency_key)",
)


def _as_uuid(value: Any) -> str:
    """统一成标准 UUID 字符串；psycopg2 默认不注册 UUID 适配器，交给 PostgreSQL 隐式转换。"""
    return str(value if isinstance(value, UUID) else UUID(str(value)))


def _row_dict(row) -> Optional[Dict[str, Any]]:
    if not row:
        return None
    data = dict(row)
    if data.get("id") is not None:
        data["id"] = str(data["id"])
    for key in ("created_at", "started_at", "finished_at", "updated_at", "lease_expires_at"):
        if key in data and data[key] is not None:
            data[key] = str(data[key])
    return data


def ensure_agent_tables() -> None:
    """幂等建表/补列；只触碰 Agent 相关表，不改老业务表。"""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            for statement in _SCHEMA_STATEMENTS:
                cursor.execute(statement)
    _SCHEMA_READY = True


# --------------------------------------------------------------------------- runs

def create_run(
    run_id: str,
    goal: str,
    config: Dict[str, Any],
    input_hash: str,
    user_id: str = "cli",
    project_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    status: str = "running",
    source_text: Optional[str] = None,
) -> None:
    ensure_agent_tables()
    sql = """
        INSERT INTO agent_runs (
            id, user_id, project_id, idempotency_key, goal, config, input_hash,
            source_text, status, started_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                  CASE WHEN %s IN ('queued', 'waiting_human') THEN NULL ELSE now() END)
        ON CONFLICT (id) DO NOTHING
    """
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql,
                (
                    _as_uuid(run_id),
                    user_id,
                    project_id,
                    idempotency_key,
                    goal,
                    Json(config or {}),
                    input_hash,
                    source_text,
                    status,
                    status,
                ),
            )


def get_run_by_idempotency_key(key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT * FROM agent_runs WHERE idempotency_key = %s", (key,))
            return _row_dict(cursor.fetchone())


def append_event(run_id: str, event_type: str, payload: Dict[str, Any],
                 seq: Optional[int] = None) -> int:
    """写一条时间线事件；seq 为空时由数据库原子分配，保证跨进程单调递增。"""
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            if seq is None:
                cursor.execute(
                    "UPDATE agent_runs SET event_seq = COALESCE(event_seq, 0) + 1, updated_at = now() "
                    "WHERE id = %s RETURNING event_seq",
                    (_as_uuid(run_id),),
                )
                row = cursor.fetchone()
                if not row:
                    raise ValueError(f"未知运行：{run_id}")
                seq = int(row["event_seq"])
            else:
                seq = int(seq)
                cursor.execute(
                    "UPDATE agent_runs SET event_seq = GREATEST(COALESCE(event_seq, 0), %s) WHERE id = %s",
                    (seq, _as_uuid(run_id)),
                )
            cursor.execute(
                """
                INSERT INTO agent_events (run_id, seq, type, payload)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (run_id, seq) DO NOTHING
                """,
                (_as_uuid(run_id), seq, event_type, Json(payload or {})),
            )
    return seq


def update_run_status(
    run_id: str,
    status: str,
    error_code: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    """只改状态字段；用于 running → waiting_human → queued 这类中途状态。"""
    ensure_agent_tables()
    sql = """
        UPDATE agent_runs
        SET status = %s,
            error_code = COALESCE(%s, error_code),
            error_message = COALESCE(%s, error_message),
            started_at = COALESCE(started_at, now()),
            updated_at = now()
        WHERE id = %s
    """
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, (status, error_code, error_message, _as_uuid(run_id)))


def finish_run(
    run_id: str,
    status: str,
    error_code: Optional[str] = None,
    error_message: Optional[str] = None,
    token_in: int = 0,
    token_out: int = 0,
    cost_usd: float = 0.0,
) -> None:
    ensure_agent_tables()
    sql = """
        UPDATE agent_runs
        SET status = %s,
            error_code = %s,
            error_message = %s,
            token_in = %s,
            token_out = %s,
            cost_usd = %s,
            finished_at = now(),
            worker_id = NULL,
            lease_expires_at = NULL,
            updated_at = now()
        WHERE id = %s
    """
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql,
                (
                    status,
                    error_code,
                    error_message,
                    int(token_in or 0),
                    int(token_out or 0),
                    float(cost_usd or 0),
                    _as_uuid(run_id),
                ),
            )


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT * FROM agent_runs WHERE id = %s", (_as_uuid(run_id),))
            return _row_dict(cursor.fetchone())


def get_events(run_id: str) -> List[Dict[str, Any]]:
    return get_events_after(run_id, 0)


def get_events_after(run_id: str, after_seq: int = 0) -> List[Dict[str, Any]]:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT seq, type, payload, created_at FROM agent_events "
                "WHERE run_id = %s AND seq > %s ORDER BY seq ASC",
                (_as_uuid(run_id), int(after_seq)),
            )
            rows = cursor.fetchall()
    events = []
    for row in rows:
        item = dict(row)
        item["created_at"] = str(item.get("created_at") or "")
        events.append(item)
    return events


# --------------------------------------------------------------------- checkpoints

def save_checkpoint(run_id: str, seq: int, node: Optional[str], state: Dict[str, Any]) -> None:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO agent_checkpoints (run_id, seq, node, state)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (run_id, seq) DO UPDATE
                SET node = EXCLUDED.node, state = EXCLUDED.state, created_at = now()
                """,
                (_as_uuid(run_id), int(seq), node, Json(state or {})),
            )


def load_latest_checkpoint(run_id: str) -> Optional[Dict[str, Any]]:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT seq, node, state, created_at FROM agent_checkpoints "
                "WHERE run_id = %s ORDER BY seq DESC LIMIT 1",
                (_as_uuid(run_id),),
            )
            row = cursor.fetchone()
    if not row:
        return None
    data = dict(row)
    data["created_at"] = str(data.get("created_at") or "")
    return data


# ------------------------------------------------------------------- queue / lease

def recover_stale_runs() -> int:
    """把租约过期/丢失的 running 任务重新放回队列；恢复时从最新 checkpoint 续跑。"""
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE agent_runs
                SET status = 'queued', worker_id = NULL, lease_expires_at = NULL, updated_at = now()
                WHERE status = 'running'
                  AND cancel_requested = FALSE
                  AND (lease_expires_at IS NULL OR lease_expires_at < now())
                RETURNING id
                """
            )
            ids = [str(row["id"]) for row in cursor.fetchall()]
    for run_id in ids:
        try:
            append_event(run_id, "run.requeued", {"reason": "lease_expired"})
        except Exception as error:
            logger.warning("requeue 事件写入失败：%s", error)
    return len(ids)


def claim_next_queued_run(worker_id: str, lease_seconds: int = 180) -> Optional[Dict[str, Any]]:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                WITH next_run AS (
                    SELECT id FROM agent_runs
                    WHERE status = 'queued' AND cancel_requested = FALSE
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE agent_runs r
                SET status = 'running',
                    worker_id = %s,
                    lease_expires_at = now() + (%s * interval '1 second'),
                    started_at = COALESCE(r.started_at, now()),
                    updated_at = now()
                FROM next_run n
                WHERE r.id = n.id
                RETURNING r.*
                """,
                (worker_id, max(10, int(lease_seconds))),
            )
            return _row_dict(cursor.fetchone())


def renew_lease(run_id: str, worker_id: str, lease_seconds: int = 180) -> bool:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE agent_runs
                SET lease_expires_at = now() + (%s * interval '1 second'), updated_at = now()
                WHERE id = %s AND worker_id = %s
                """,
                (max(10, int(lease_seconds)), _as_uuid(run_id), worker_id),
            )
            return cursor.rowcount > 0


def release_run(run_id: str) -> None:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE agent_runs SET worker_id = NULL, lease_expires_at = NULL, updated_at = now() "
                "WHERE id = %s",
                (_as_uuid(run_id),),
            )


def is_cancel_requested(run_id: str) -> bool:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT cancel_requested FROM agent_runs WHERE id = %s",
                (_as_uuid(run_id),),
            )
            row = cursor.fetchone()
    return bool(row and row.get("cancel_requested"))


def request_cancel(run_id: str) -> Optional[Dict[str, Any]]:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE agent_runs
                SET cancel_requested = TRUE,
                    status = CASE WHEN status IN ('queued', 'waiting_human') THEN 'cancelled' ELSE status END,
                    finished_at = CASE WHEN status IN ('queued', 'waiting_human') THEN now() ELSE finished_at END,
                    worker_id = CASE WHEN status IN ('queued', 'waiting_human') THEN NULL ELSE worker_id END,
                    lease_expires_at = CASE WHEN status IN ('queued', 'waiting_human') THEN NULL ELSE lease_expires_at END,
                    updated_at = now()
                WHERE id = %s
                RETURNING *
                """,
                (_as_uuid(run_id),),
            )
            return _row_dict(cursor.fetchone())


# ----------------------------------------------------------------------- approvals

def record_approval(run_id: str, decision: str, feedback: str = "", decided_by: str = "api") -> bool:
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO agent_approvals (run_id, decision, feedback, decided_by, decided_at)
                VALUES (%s, %s, %s, %s, now())
                ON CONFLICT (run_id) DO UPDATE
                SET decision = EXCLUDED.decision, feedback = EXCLUDED.feedback,
                    decided_by = EXCLUDED.decided_by, decided_at = now()
                """,
                (_as_uuid(run_id), decision, feedback or "", decided_by or "api"),
            )
            cursor.execute(
                "UPDATE agent_runs SET status = 'queued', finished_at = NULL, updated_at = now() "
                "WHERE id = %s AND status = 'waiting_human'",
                (_as_uuid(run_id),),
            )
            return cursor.rowcount > 0


def take_approval(run_id: str) -> Optional[Dict[str, Any]]:
    """取出并消费一次人工决定；重复进入 human_review 时不会复用旧的批准。"""
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM agent_approvals WHERE run_id = %s "
                "RETURNING decision, feedback, decided_by, decided_at",
                (_as_uuid(run_id),),
            )
            row = cursor.fetchone()
    if not row:
        return None
    data = dict(row)
    data["decided_at"] = str(data.get("decided_at") or "")
    return data


def get_daily_usage(user_id: Optional[str] = None) -> Dict[str, Any]:
    """统计当天（数据库服务器本地日）的 Token / 成本占用。

    - 只有已开跑的任务（running）和停在审批的任务（waiting_human，尚未写入实际用量）
      才按 config.budget_tokens 预留；排队中的任务还没调用模型，不提前占额度；
    - 已完成/失败任务按实际 token_in + token_out 与 cost_usd 统计。
    """
    ensure_agent_tables()
    sql = """
        SELECT
            COALESCE(SUM(COALESCE(token_in, 0) + COALESCE(token_out, 0)), 0) AS actual_tokens,
            COALESCE(SUM(COALESCE(cost_usd, 0)), 0) AS actual_cost,
            COALESCE(SUM(CASE WHEN status IN ('running', 'waiting_human')
                THEN GREATEST(COALESCE((config->>'budget_tokens')::int, 20000), 1000)
                ELSE COALESCE(token_in, 0) + COALESCE(token_out, 0) END), 0) AS committed_tokens,
            COALESCE(SUM(CASE WHEN status IN ('running', 'waiting_human')
                THEN GREATEST(COALESCE((config->>'budget_tokens')::int, 20000), 1000)
                ELSE 0 END), 0) AS pending_tokens
        FROM agent_runs
        WHERE created_at >= date_trunc('day', now())
    """
    params: tuple = ()
    if user_id is not None:
        sql += " AND user_id = %s"
        params = (user_id,)
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            row = cursor.fetchone() or {}
    return {
        "actual_tokens": int(row.get("actual_tokens") or 0),
        "actual_cost": float(row.get("actual_cost") or 0),
        "committed_tokens": int(row.get("committed_tokens") or 0),
        "pending_tokens": int(row.get("pending_tokens") or 0),
    }


def consume_rate_limit(user_id: str, action: str, limit_per_minute: int) -> Dict[str, Any]:
    """固定一分钟窗口的数据库限流；多 API 进程共享同一份计数。"""
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "DELETE FROM agent_rate_limits WHERE window_start < now() - interval '2 days'"
            )
            cursor.execute(
                """
                INSERT INTO agent_rate_limits (user_id, action, window_start, count)
                VALUES (%s, %s, date_trunc('minute', now()), 1)
                ON CONFLICT (user_id, action, window_start)
                DO UPDATE SET count = agent_rate_limits.count + 1
                RETURNING count,
                          GREATEST(1, CEIL(EXTRACT(EPOCH FROM (
                              window_start + interval '1 minute' - now()
                          ))))::int AS retry_after
                """,
                (user_id, action),
            )
            row = cursor.fetchone() or {}
    count = int(row.get("count") or 1)
    retry_after = int(row.get("retry_after") or 60)
    allowed = limit_per_minute <= 0 or count <= limit_per_minute
    remaining = -1 if limit_per_minute <= 0 else max(0, limit_per_minute - count)
    return {
        "allowed": allowed,
        "count": count,
        "limit": limit_per_minute,
        "remaining": remaining,
        "retry_after": retry_after,
    }


def get_queue_stats() -> Dict[str, int]:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT status, COUNT(*) AS total FROM agent_runs GROUP BY status")
            rows = cursor.fetchall()
    return {str(row["status"]): int(row["total"]) for row in rows}


def heartbeat_worker(worker_id: str) -> None:
    """记录 worker 最近一次心跳，供健康检查判断 worker 是否在线。"""
    ensure_agent_tables()
    with _lock, _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO agent_workers (worker_id, last_seen) VALUES (%s, now()) "
                "ON CONFLICT (worker_id) DO UPDATE SET last_seen = now()",
                (str(worker_id),),
            )


def count_active_workers(within_seconds: int = 30) -> int:
    ensure_agent_tables()
    with _connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) AS total FROM agent_workers "
                "WHERE last_seen > now() - (%s * INTERVAL '1 second')",
                (max(1, int(within_seconds)),),
            )
            row = cursor.fetchone() or {}
    return int(row.get("total") or 0)
