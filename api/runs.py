"""阶段 B 的 Agent 运行接口：队列创建、状态轮询、SSE 时间线、审批、取消、产物。

只新增 /api/v1/* 路由，旧 /api/polish/* 不动。
- 任务先写入 agent_runs(status=queued)，由 worker（内联线程或独立进程）消费；
- 状态与事件都在 PostgreSQL：agent_runs / agent_events / agent_checkpoints / agent_approvals；
- `/events` 保持阶段 A 的 JSON 轮询格式；当请求头 Accept 含 text/event-stream（或带
  Last-Event-ID / ?stream=1）时切换为 SSE，支持断线重连。
"""

import hashlib
import json
import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.state import (
    RunConfig,
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_SUCCEEDED,
    new_run_id,
    style_goal_label,
    text_digest,
)
from config import (
    AGENT_DAILY_COST_CAP_USD,
    AGENT_DAILY_TOKEN_CAP,
    AGENT_GLOBAL_DAILY_COST_CAP_USD,
    AGENT_GLOBAL_DAILY_TOKEN_CAP,
    AGENT_RATE_LIMIT_PER_MINUTE,
    DEEPSEEK_INPUT_PRICE_PER_M,
    DEEPSEEK_OUTPUT_PRICE_PER_M,
)
from db import runs as runs_repo
from database import get_hidden_styles
import style_card_store

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {STATUS_SUCCEEDED, STATUS_FAILED, STATUS_CANCELLED, "approval_rejected"}


def _style_names(style: str, style_weights: Optional[Dict[str, float]]) -> list:
    names = []
    for raw in [style, *(style_weights or {}).keys()]:
        name = str(raw or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _ensure_styles_visible(style: str, style_weights: Optional[Dict[str, float]]) -> None:
    hidden = get_hidden_styles()
    for name in _style_names(style, style_weights):
        if name in hidden:
            raise HTTPException(
                status_code=400,
                detail=f"风格库【{name}】已停用，请先在风格库中恢复显示或换一个风格",
            )


def _ensure_style_cards_ready(get_engine: Callable[[], Any], style: str, style_weights: Optional[Dict[str, float]]) -> None:
    """润色前检查风格卡：有待确认冲突直接拦截；卡片过期则先按新库更新并合并旧修改。"""
    blocked = []
    try:
        engine = get_engine()
    except Exception:  # noqa: BLE001
        engine = None
    for name in _style_names(style, style_weights):
        conflicts = style_card_store.pending_conflicts(name)
        if not conflicts and engine is not None:
            try:
                state = engine.style_card_state(name)
                if state.get("stale") or not state.get("exists"):
                    result = engine.regenerate_style_card(name)
                    if result.get("status") == "conflict_pending":
                        conflicts = result.get("conflicts") or style_card_store.pending_conflicts(name)
            except Exception as error:  # noqa: BLE001 风格卡更新失败不阻塞旧流程
                logger.warning("检查或更新风格卡失败（%s）：%s", name, error)
        if conflicts:
            blocked.append({"style": name, "conflicts": conflicts})
    if blocked:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "style_card_conflict",
                "message": "风格卡有待确认的修改冲突，请先处理后再润色",
                "styles": blocked,
            },
        )


class RunRequest(BaseModel):
    source_text: str = Field(..., min_length=1, description="待润色的一章原文")
    style: str = Field("冷峻·白描", description="目标风格（融合时作为主风格；权重最大项会自动覆盖）")
    style_weights: Dict[str, float] = Field(
        default_factory=dict,
        description="多风格融合权重，如 {\"冷峻·白描\": 0.6, \"凌厉·动势\": 0.4}；传空对象表示单风格",
    )
    goal: str = ""
    polish_mode: str = Field("normal", description="normal / expand / condense")
    memory_id: Optional[str] = None
    quality_gate: str = Field("medium", description="high / medium / low")
    creativity_level: str = ""
    constraints: Dict[str, Any] = Field(default_factory=dict)
    project_id: Optional[str] = None
    options: Dict[str, Any] = Field(default_factory=dict)


class ApproveRequest(BaseModel):
    decision: str = Field(..., description="approve 或 reject")
    feedback: str = ""
    decided_by: str = "api"


# ------------------------------------------------------------------ 鉴权 / 限流 / 额度

_API_KEY_PLACEHOLDERS = {
    "change-me",
    "change_me",
    "your-api-key",
    "your_api_key_here",
    "example",
    "placeholder",
}


def _is_placeholder_api_key(key: str) -> bool:
    lowered = str(key or "").strip().lower()
    return (
        not lowered
        or lowered in _API_KEY_PLACEHOLDERS
        or "change-me" in lowered
        or lowered.startswith("your-")
        or lowered.startswith("your_")
    )


def _load_api_keys() -> Dict[str, str]:
    """解析 AGENT_API_KEYS：支持 "key" 或 "key:user" 逗号分隔；未配置返回空字典。

    模板占位符（如 change-me:alice）视为未配置，避免用户忘记修改后把公开占位符当密钥。
    """
    raw = str(os.getenv("AGENT_API_KEYS", "") or "").strip()
    keys: Dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            key, user = item.split(":", 1)
            key, user = key.strip(), user.strip()
        else:
            key, user = item, "key-" + hashlib.sha256(item.encode("utf-8")).hexdigest()[:8]
        if key and not _is_placeholder_api_key(key):
            keys[key] = user or ("key-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8])
    return keys


def _extract_api_key(request: Request) -> str:
    auth = str(request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    header_key = str(request.headers.get("x-api-key") or "").strip()
    if header_key:
        return header_key
    return str(request.query_params.get("api_key") or "").strip()


def require_api_user(request: Request) -> str:
    """/api/v1/* 鉴权：配置了 AGENT_API_KEYS 时校验 Bearer / X-API-Key / api_key 查询参数。

    本地未配置密钥时只允许 127.0.0.1 / ::1 访问（便于开发）；
    设置了 AGENT_REQUIRE_AUTH=1 时，未配置密钥则一律拒绝，防止误裸奔上线。
    """
    keys = _load_api_keys()
    token = _extract_api_key(request)
    if keys:
        if not token:
            raise HTTPException(status_code=401, detail="缺少 API Key（Authorization: Bearer <key> 或 X-API-Key）",
                                headers={"WWW-Authenticate": "Bearer"})
        user = keys.get(token)
        if not user:
            raise HTTPException(status_code=401, detail="API Key 无效",
                                headers={"WWW-Authenticate": "Bearer"})
        return user
    strict = str(os.getenv("AGENT_REQUIRE_AUTH", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
    host = request.client.host if request.client else ""
    if strict or host not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        raise HTTPException(status_code=401, detail="服务未配置 AGENT_API_KEYS，远程请求已拒绝")
    return "local"


def _token_price_per_m() -> float:
    return max(float(DEEPSEEK_INPUT_PRICE_PER_M or 0), float(DEEPSEEK_OUTPUT_PRICE_PER_M or 0))


def _quota_view(usage: Dict[str, Any], token_cap: int, cost_cap: float) -> Dict[str, Any]:
    price = _token_price_per_m()
    committed_cost = float(usage.get("actual_cost") or 0) + float(usage.get("pending_tokens") or 0) * price / 1_000_000
    token_remaining = None if token_cap <= 0 else max(0, token_cap - int(usage.get("committed_tokens") or 0))
    cost_remaining = None if cost_cap <= 0 else round(max(0.0, cost_cap - committed_cost), 6)
    return {
        "token_cap": token_cap,
        "token_used": int(usage.get("committed_tokens") or 0),
        "actual_tokens": int(usage.get("actual_tokens") or 0),
        "token_remaining": token_remaining,
        "cost_cap_usd": cost_cap,
        "cost_committed_usd": round(committed_cost, 6),
        "actual_cost_usd": round(float(usage.get("actual_cost") or 0), 6),
        "cost_remaining_usd": cost_remaining,
    }


def _quota_snapshot(user_id: str) -> Dict[str, Any]:
    user_usage = runs_repo.get_daily_usage(user_id)
    global_usage = runs_repo.get_daily_usage(None)
    return {
        "user_id": user_id,
        "date": "server-local-today",
        "pricing_configured": _token_price_per_m() > 0,
        "user": _quota_view(user_usage, AGENT_DAILY_TOKEN_CAP, AGENT_DAILY_COST_CAP_USD),
        "global": _quota_view(global_usage, AGENT_GLOBAL_DAILY_TOKEN_CAP, AGENT_GLOBAL_DAILY_COST_CAP_USD),
    }


def _check_quota(user_id: str, budget_tokens: int) -> tuple[bool, Dict[str, Any], list]:
    snapshot = _quota_snapshot(user_id)
    required_tokens = max(0, int(budget_tokens or 0))
    required_cost = required_tokens * _token_price_per_m() / 1_000_000
    reasons = []
    user = snapshot["user"]
    if AGENT_DAILY_TOKEN_CAP > 0 and user["token_used"] + required_tokens > AGENT_DAILY_TOKEN_CAP:
        reasons.append("user_token_cap")
    if AGENT_DAILY_COST_CAP_USD > 0 and user["cost_committed_usd"] + required_cost > AGENT_DAILY_COST_CAP_USD:
        reasons.append("user_cost_cap")
    glob = snapshot["global"]
    if AGENT_GLOBAL_DAILY_TOKEN_CAP > 0 and glob["token_used"] + required_tokens > AGENT_GLOBAL_DAILY_TOKEN_CAP:
        reasons.append("global_token_cap")
    if AGENT_GLOBAL_DAILY_COST_CAP_USD > 0 and glob["cost_committed_usd"] + required_cost > AGENT_GLOBAL_DAILY_COST_CAP_USD:
        reasons.append("global_cost_cap")
    return (not reasons), snapshot, reasons


def _enforce_rate_limit(response: Response, user_id: str, action: str = "create_run") -> Dict[str, Any]:
    limit = AGENT_RATE_LIMIT_PER_MINUTE
    result = runs_repo.consume_rate_limit(user_id, action, limit)
    response.headers["X-RateLimit-Limit"] = str(limit) if limit > 0 else "unlimited"
    response.headers["X-RateLimit-Remaining"] = str(result["remaining"]) if limit > 0 else "unlimited"
    if not result["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={"code": "rate_limited", "message": "请求过于频繁，请稍后再试",
                    "retry_after": result["retry_after"]},
            headers={"Retry-After": str(result["retry_after"])},
        )
    return result


def _options_to_config(payload: RunRequest) -> RunConfig:
    options = dict(payload.options or {})
    return RunConfig(
        goal=payload.goal,
        style=payload.style,
        style_weights=dict(payload.style_weights or {}),
        polish_mode=payload.polish_mode,
        memory_id=payload.memory_id or None,
        quality_gate=payload.quality_gate,
        temperature=options.get("temperature", 0.7),
        system_role=options.get("system_role", "master_writer"),
        creativity_level=payload.creativity_level or options.get("creativity_level", ""),
        top_k=options.get("top_k", 3),
        min_relevance=options.get("min_relevance"),
        diversify=bool(options.get("diversify", False)),
        max_steps=options.get("max_steps", 8),
        max_repairs=options.get("max_repairs", 2),
        budget_tokens=options.get("budget_tokens", 20000),
        auto_approve=bool(options.get("auto_approve", False)),
        style_review=bool(options.get("style_review", False)),
        constraints=dict(payload.constraints or {}),
    ).normalize()


def _checkpoint_state(run_id: str) -> Optional[Dict[str, Any]]:
    try:
        checkpoint = runs_repo.load_latest_checkpoint(run_id)
    except Exception as error:
        logger.warning("读取 checkpoint 失败 run=%s: %s", run_id, error)
        return None
    if not checkpoint:
        return None
    state = checkpoint.get("state")
    return state if isinstance(state, dict) else None


def _sse_event(event: Dict[str, Any]) -> str:
    payload = {
        "seq": event.get("seq"),
        "type": event.get("type"),
        "payload": event.get("payload") or {},
        "created_at": event.get("created_at") or "",
    }
    data = json.dumps(payload, ensure_ascii=False, default=str)
    return f"id: {event.get('seq')}\nevent: {event.get('type')}\ndata: {data}\n\n"


def _event_stream(run_id: str, after_seq: int = 0, poll_s: float = 0.3,
                  heartbeat_s: float = 15.0) -> Iterator[str]:
    """SSE 事件流：从数据库按 seq 增量读取，持久化事件支持 Last-Event-ID 重连。"""
    last_seq = max(0, int(after_seq or 0))
    last_ping = time.monotonic()
    while True:
        try:
            run = runs_repo.get_run(run_id)
        except Exception as error:
            yield "event: stream.error\ndata: " + json.dumps({"error": str(error)}, ensure_ascii=False) + "\n\n"
            return
        if not run:
            return
        try:
            events = runs_repo.get_events_after(run_id, last_seq)
        except Exception as error:
            yield "event: stream.error\ndata: " + json.dumps({"error": str(error)}, ensure_ascii=False) + "\n\n"
            return
        for event in events:
            last_seq = max(last_seq, int(event.get("seq") or 0))
            last_ping = time.monotonic()
            yield _sse_event(event)
        if run.get("status") in TERMINAL_STATUSES:
            # 终态前可能还有一条收口事件，再取一次后结束；EventSource 可凭 Last-Event-ID 重连补齐
            for event in runs_repo.get_events_after(run_id, last_seq):
                last_seq = max(last_seq, int(event.get("seq") or 0))
                yield _sse_event(event)
            yield "event: stream.end\ndata: " + json.dumps(
                {"run_id": run_id, "status": run.get("status"), "last_event_id": last_seq},
                ensure_ascii=False,
            ) + "\n\n"
            return
        if time.monotonic() - last_ping >= heartbeat_s:
            yield ": ping\n\n"
            last_ping = time.monotonic()
        time.sleep(poll_s)


def build_router(get_engine: Callable[[], Any]) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["agent"])

    @router.get("/health")
    def health() -> Dict[str, Any]:
        try:
            stats = runs_repo.get_queue_stats()
            active_workers = runs_repo.count_active_workers(30)
            return {
                "status": "ok",
                "database": "ok",
                "worker": {"ok": active_workers > 0, "active": active_workers},
                "queue": stats,
            }
        except Exception as error:
            return {"status": "degraded", "database": "error", "error": str(error), "queue": {}}

    @router.post("/runs", status_code=202)
    def create_run(payload: RunRequest, request: Request, response: Response,
                   user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        idempotency_key = (request.headers.get("Idempotency-Key") or "").strip() or None
        if idempotency_key:
            existing = runs_repo.get_run_by_idempotency_key(idempotency_key)
            if existing:
                return {"run_id": existing["id"], "status": existing["status"], "idempotent": True}

        rate = _enforce_rate_limit(response, user_id, "create_run")
        _ensure_styles_visible(payload.style, payload.style_weights)
        _ensure_style_cards_ready(get_engine, payload.style, payload.style_weights)
        config = _options_to_config(payload)
        quota_ok, snapshot, reasons = _check_quota(user_id, config.budget_tokens)
        if not quota_ok:
            message = "今日 Token 或成本额度不足"
            if not snapshot.get("pricing_configured"):
                message += "（未配置 Token 单价时按 Token 上限判定成本）"
            raise HTTPException(
                status_code=429,
                detail={"code": "quota_exceeded", "message": message, "reasons": reasons, "quota": snapshot},
            )

        run_id = new_run_id()
        runs_repo.create_run(
            run_id,
            goal=config.goal or f"把这一章润色为{style_goal_label(config.style, config.style_weights)}",
            config=config.to_dict(),
            input_hash=text_digest(payload.source_text),
            user_id=user_id,
            project_id=payload.project_id,
            idempotency_key=idempotency_key,
            status=STATUS_QUEUED,
            source_text=payload.source_text,
        )
        runs_repo.append_event(run_id, "run.queued", {
            "style": config.style,
            "style_weights": config.style_weights,
            "polish_mode": config.polish_mode,
            "quality_gate": config.quality_gate,
            "creativity_level": config.creativity_level,
            "auto_approve": config.auto_approve,
            "user_id": user_id,
        })
        if AGENT_DAILY_TOKEN_CAP > 0:
            committed_after = snapshot["user"]["token_used"] + int(config.budget_tokens or 0)
            response.headers["X-Quota-Token-Remaining"] = str(max(0, AGENT_DAILY_TOKEN_CAP - committed_after))
        response.headers["X-Quota-Cost-Remaining-USD"] = (
            "unlimited" if AGENT_DAILY_COST_CAP_USD <= 0
            else f"{max(0.0, (snapshot['user']['cost_remaining_usd'] or 0) - int(config.budget_tokens or 0) * _token_price_per_m() / 1_000_000):.6f}"
        )
        return {"run_id": run_id, "status": STATUS_QUEUED, "rate_limit_remaining": rate["remaining"]}

    @router.get("/quota")
    def quota(user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        return _quota_snapshot(user_id)

    @router.get("/runs/{run_id}")
    def get_run(run_id: str, user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        row = runs_repo.get_run(run_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        data = {
            "run_id": row["id"],
            "status": row["status"],
            "goal": row["goal"],
            "error_code": row.get("error_code"),
            "error_message": row.get("error_message"),
            "token_in": row.get("token_in"),
            "token_out": row.get("token_out"),
            "cost_usd": float(row.get("cost_usd") or 0),
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "created_at": row.get("created_at"),
            "worker_id": row.get("worker_id"),
            "cancel_requested": bool(row.get("cancel_requested")),
        }
        state_data = _checkpoint_state(run_id)
        if state_data:
            validation = state_data.get("validation")
            data.update({
                "steps": state_data.get("steps"),
                "repairs": state_data.get("repairs"),
                "attempts": state_data.get("attempts"),
                "validation_passed": None if not validation else bool(validation.get("passed")),
                "usage": state_data.get("usage"),
                "waiting_approval": row["status"] == "waiting_human",
            })
        return data

    @router.get("/runs/{run_id}/events")
    def get_events(run_id: str, request: Request, stream: int = Query(default=0),
                   last_event_id: Optional[str] = Query(default=None, alias="last_event_id"),
                   user_id: str = Depends(require_api_user)):
        if not runs_repo.get_run(run_id):
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        accept = str(request.headers.get("accept") or "").lower()
        header_last_id = request.headers.get("Last-Event-ID") or request.headers.get("last-event-id")
        wants_sse = bool(stream) or "text/event-stream" in accept or bool(header_last_id)
        if wants_sse:
            raw_last = header_last_id or last_event_id or "0"
            try:
                after_seq = int(str(raw_last).strip() or 0)
            except (TypeError, ValueError):
                after_seq = 0
            return StreamingResponse(
                _event_stream(run_id, after_seq=after_seq),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
            )
        return {"run_id": run_id, "events": runs_repo.get_events(run_id)}

    @router.get("/runs/{run_id}/events/stream")
    def stream_events(run_id: str, request: Request, after: int = Query(default=0),
                      user_id: str = Depends(require_api_user)):
        if not runs_repo.get_run(run_id):
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        header_last_id = request.headers.get("Last-Event-ID") or request.headers.get("last-event-id")
        try:
            after_seq = int(str(header_last_id).strip()) if header_last_id else int(after)
        except (TypeError, ValueError):
            after_seq = int(after or 0)
        return StreamingResponse(
            _event_stream(run_id, after_seq=after_seq),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @router.post("/runs/{run_id}/approve")
    def approve(run_id: str, payload: ApproveRequest,
                user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        decision = payload.decision.strip().lower()
        if decision not in ("approve", "reject"):
            raise HTTPException(status_code=400, detail="decision 只能是 approve 或 reject")
        row = runs_repo.get_run(run_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        if row["status"] != "waiting_human":
            raise HTTPException(status_code=409, detail="该运行当前不在等待人工审批")
        decided_by = user_id if payload.decided_by in ("", "api") else payload.decided_by
        runs_repo.record_approval(run_id, decision, payload.feedback, decided_by)
        runs_repo.append_event(run_id, "approval.submitted", {
            "decision": decision,
            "decided_by": decided_by,
            "feedback": payload.feedback,
        })
        return {"run_id": run_id, "decision": decision, "status": STATUS_QUEUED}

    @router.post("/runs/{run_id}/cancel")
    def cancel(run_id: str, user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        row = runs_repo.get_run(run_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        if row["status"] in TERMINAL_STATUSES:
            raise HTTPException(status_code=409, detail=f"运行已结束，无法取消：{row['status']}")
        updated = runs_repo.request_cancel(run_id)
        if not updated:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        if updated["status"] == STATUS_CANCELLED:
            runs_repo.append_event(run_id, "run.cancelled", {"status": STATUS_CANCELLED, "cancelled_by": "api"})
        else:
            runs_repo.append_event(run_id, "run.cancel_requested", {"cancelled_by": "api"})
        return {"run_id": run_id, "status": updated["status"], "cancel_requested": True}

    @router.get("/runs/{run_id}/artifacts")
    def artifacts(run_id: str, user_id: str = Depends(require_api_user)) -> Dict[str, Any]:
        row = runs_repo.get_run(run_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        state_data = _checkpoint_state(run_id)
        if state_data is None:
            raise HTTPException(status_code=409, detail="任务尚无 checkpoint（可能仍在队列中）")
        return {
            "run_id": run_id,
            "status": row["status"],
            "draft": state_data.get("draft") or "",
            "source_text": state_data.get("source_text") or row.get("source_text") or "",
            "evidence": state_data.get("evidence") or [],
            "validation": state_data.get("validation"),
            "critique": state_data.get("critique"),
            "approvals": state_data.get("approvals") or [],
            "usage": state_data.get("usage") or {},
            "config": state_data.get("config") or {},
        }

    return router


def build_web_router(get_engine: Callable[[], Any]) -> APIRouter:
    """页面自用的简化润色接口：单人本地部署，不要求前端填写 API Key。"""
    router = APIRouter(prefix="/api/web", tags=["web"])

    def _get_run_or_404(run_id: str) -> Dict[str, Any]:
        try:
            row = runs_repo.get_run(run_id)
        except ValueError:
            row = None
        if not row:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        return row

    @router.post("/polish", status_code=202)
    def web_polish(payload: RunRequest) -> Dict[str, Any]:
        if len(payload.source_text) > 30_000:
            raise HTTPException(
                status_code=413,
                detail="单段文字超过 3 万字，请求过大；请先拆成多段再润色",
            )
        _ensure_styles_visible(payload.style, payload.style_weights)
        _ensure_style_cards_ready(get_engine, payload.style, payload.style_weights)
        config = _options_to_config(payload)
        quota_ok, snapshot, reasons = _check_quota("web", config.budget_tokens)
        if not quota_ok:
            message = "今日 Token 或成本额度不足"
            if not snapshot.get("pricing_configured"):
                message += "（未配置 Token 单价时按 Token 上限判定成本）"
            raise HTTPException(
                status_code=429,
                detail={"code": "quota_exceeded", "message": message, "reasons": reasons, "quota": snapshot},
            )

        run_id = new_run_id()
        runs_repo.create_run(
            run_id,
            goal=config.goal or f"把这一章润色为{style_goal_label(config.style, config.style_weights)}",
            config=config.to_dict(),
            input_hash=text_digest(payload.source_text),
            user_id="web",
            project_id=payload.project_id,
            idempotency_key=None,
            status=STATUS_QUEUED,
            source_text=payload.source_text,
        )
        runs_repo.append_event(run_id, "run.queued", {
            "style": config.style,
            "style_weights": config.style_weights,
            "polish_mode": config.polish_mode,
            "quality_gate": config.quality_gate,
            "auto_approve": config.auto_approve,
            "user_id": "web",
        })
        return {"run_id": run_id, "status": STATUS_QUEUED}

    @router.get("/runs/{run_id}")
    def web_run(run_id: str) -> Dict[str, Any]:
        row = _get_run_or_404(run_id)
        data = {
            "run_id": row["id"],
            "status": row["status"],
            "goal": row["goal"],
            "error_code": row.get("error_code"),
            "error_message": row.get("error_message"),
            "token_in": row.get("token_in"),
            "token_out": row.get("token_out"),
            "cost_usd": float(row.get("cost_usd") or 0),
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "created_at": row.get("created_at"),
            "waiting_approval": row["status"] == "waiting_human",
        }
        state_data = _checkpoint_state(run_id)
        if state_data:
            validation = state_data.get("validation")
            data.update({
                "steps": state_data.get("steps"),
                "repairs": state_data.get("repairs"),
                "attempts": state_data.get("attempts"),
                "validation_passed": None if not validation else bool(validation.get("passed")),
                "usage": state_data.get("usage"),
            })
        return data

    @router.post("/runs/{run_id}/cancel")
    def web_cancel_run(run_id: str) -> Dict[str, Any]:
        """页面自用取消接口：停止排队中或执行中的润色任务。"""
        row = _get_run_or_404(run_id)
        if row["status"] in TERMINAL_STATUSES:
            return {
                "run_id": run_id,
                "status": row["status"],
                "cancel_requested": False,
                "message": "任务已结束，无需取消",
            }
        updated = runs_repo.request_cancel(run_id)
        if not updated:
            raise HTTPException(status_code=404, detail=f"未知运行：{run_id}")
        if updated["status"] == STATUS_CANCELLED:
            runs_repo.append_event(run_id, "run.cancelled", {"status": STATUS_CANCELLED, "cancelled_by": "web"})
        else:
            runs_repo.append_event(run_id, "run.cancel_requested", {"cancelled_by": "web"})
        return {"run_id": run_id, "status": updated["status"], "cancel_requested": True}

    @router.get("/runs/{run_id}/artifacts")
    def web_artifacts(run_id: str) -> Dict[str, Any]:
        row = _get_run_or_404(run_id)
        state_data = _checkpoint_state(run_id)
        if state_data is None:
            raise HTTPException(status_code=409, detail="任务尚无结果（可能仍在队列中）")
        return {
            "run_id": run_id,
            "status": row["status"],
            "draft": state_data.get("draft") or "",
            "source_text": state_data.get("source_text") or row.get("source_text") or "",
            "evidence": state_data.get("evidence") or [],
            "validation": state_data.get("validation"),
            "usage": state_data.get("usage") or {},
        }

    return router
