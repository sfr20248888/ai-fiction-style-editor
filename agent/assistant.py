"""创作助手（文风卡 + 风格库 + 作品润色）。

结构是“对话总管 + 固定工具”：
- 查询类工具直接执行；
- 修改类工具先生成待确认操作，用户确认后才真正写入；
- 不处理作品润色，避免和现有润色主流程冲突。
"""

import hashlib
import json
import logging
import threading
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

import style_card_store
from config import AGENT_CHAPTER_TOKEN_CAP
from agent.chapter import split_chapter_paragraphs
from agent.state import RunConfig, STATUS_QUEUED, new_run_id, style_goal_label, text_digest
from database import (
    add_records as db_add_records,
    cleanup_expired_assistant_pending as db_cleanup_pending,
    count_records as db_count_records,
    count_records_by_style as db_count_records_by_style,
    delete_assistant_pending as db_delete_pending,
    delete_records_by_ids as db_delete_records_by_ids,
    delete_style as db_delete_style,
    delete_style_card as db_delete_style_card,
    get_assistant_pending as db_get_pending,
    get_assistant_polish_job as db_get_polish_job,
    get_hidden_styles as db_get_hidden_styles,
    get_latest_assistant_polish_job as db_get_latest_polish_job,
    get_memory_chapter as db_get_memory_chapter,
    get_memory_list as db_get_memory_list,
    list_memory_chapters as db_list_memory_chapters,
    list_records as db_list_records,
    rename_style as db_rename_style,
    rename_style_card as db_rename_style_card,
    save_assistant_pending as db_save_pending,
    save_assistant_polish_job as db_save_polish_job,
    update_record_excerpt as db_update_record_excerpt,
)

logger = logging.getLogger(__name__)
from db import runs as runs_repo
from library_manager import encode_texts_batched
from retrieval_utils import is_system_panel

_pending_lock = threading.Lock()
_pending_actions: Dict[str, Dict[str, Any]] = {}
_PENDING_TTL = 30 * 60

_jobs_lock = threading.Lock()
_polish_jobs: Dict[str, Dict[str, Any]] = {}
_last_job_by_session: Dict[str, str] = {}
_MAX_JOBS = 30
_MAX_CHAPTER_PARAGRAPHS = 80

CONFIRM_WORDS = {"确认", "确定", "好的", "可以", "执行", "是的", "嗯", "好"}
CANCEL_WORDS = {"取消", "不用了", "算了", "不要", "先不做"}

TOOLS: Dict[str, Dict[str, Any]] = {
    "list_styles": {"write": False, "desc": "列出所有风格库名称和文段数量，参数：{}"},
    "get_style_card": {"write": False, "desc": "查看某个风格的文风卡，参数：{\"style\": \"风格名\"}"},
    "list_style_edits": {"write": False, "desc": "查看某个文风卡最近的修改记录，参数：{\"style\": \"风格名\"}"},
    "list_style_card_conflicts": {"write": False, "desc": "查看某个文风卡待确认的冲突，参数：{\"style\": \"风格名\"}"},
    "list_style_items": {"write": False, "desc": "查看某个风格库的文段，参数：{\"style\": \"风格名\", \"keyword\": \"可选关键词\", \"limit\": 20, \"offset\": 0}"},
    "save_style_card": {"write": True, "desc": "保存用户修改后的完整文风卡，参数：{\"style\": \"风格名\", \"content\": \"完整新卡\", \"reason\": \"修改原因\"}"},
    "regenerate_style_card": {"write": True, "desc": "按当前风格库重新生成文风卡（会调用大模型，可能产生冲突），参数：{\"style\": \"风格名\"}"},
    "resolve_style_card_conflict": {"write": True, "desc": "处理文风卡冲突，参数：{\"style\": \"风格名\", \"conflict_id\": \"冲突编号\", \"choice\": \"new|mine|both\", \"resolve_all\": false}"},
    "add_style_item": {"write": True, "desc": "给风格库添加一条文段，参数：{\"style\": \"风格名\", \"text\": \"文段内容\"}"},
    "update_style_item": {"write": True, "desc": "修改风格库里某条文段，参数：{\"style\": \"风格名\", \"id\": 文段编号, \"text\": \"新内容\"}"},
    "delete_style_item": {"write": True, "desc": "删除风格库里的文段，参数：{\"style\": \"风格名\", \"ids\": [文段编号]}"},
    "rename_style": {"write": True, "desc": "给风格库改名，参数：{\"old_name\": \"旧名\", \"new_name\": \"新名\"}"},
    "delete_style": {"write": True, "desc": "删除整个风格库（危险操作），参数：{\"style\": \"风格名\"}"},
    "list_works": {"write": False, "desc": "列出所有作品及章节数量，参数：{}"},
    "list_work_chapters": {"write": False, "desc": "列出某部作品的章节，参数：{\"work\": \"作品名或作品编号\"}"},
    "get_chapter_content": {"write": False, "desc": "查看某一章正文，参数：{\"chapter_id\": 章节编号}"},
    "start_polish": {"write": True, "desc": "发起单段或整章润色，参数：{\"text\": \"单段文字\"} 或 {\"chapter_id\": 章节编号}，可带 {\"work\": \"作品名\", \"mode\": \"single|chapter\", \"style\": \"风格名\", \"style_weights\": {}, \"polish_mode\": \"normal|expand|condense\", \"memory_id\": \"可选作品编号\"}"},
    "get_polish_job": {"write": False, "desc": "查看润色进度和结果，参数：{\"job_id\": \"可选，不传默认本次对话最近一次润色\"}，也可以传 {\"run_id\": \"单个任务编号\"}"},
    "get_polish_paragraph": {"write": False, "desc": "查看整章润色里某一段的完整原文和润色稿，参数：{\"job_id\": \"可选\", \"idx\": 段落下标（从0开始）}"},
}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _text_digest(text: str) -> str:
    return hashlib.md5(str(text or "").strip().encode("utf-8")).hexdigest()


def _parse_json_object(raw: Any) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.replace("```json", "", 1).replace("```", "", 1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _truncate(text: Any, limit: int) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[:limit] + "…"


def _require_style(engine: Any, style: str) -> str:
    name = str(style or "").strip()
    if not name:
        raise ValueError("缺少风格名称")
    if name not in engine.get_all_styles():
        raise ValueError(f"未找到风格库【{name}】")
    return name


def _style_counts(engine: Any) -> List[Dict[str, Any]]:
    hidden = db_get_hidden_styles()
    counter = Counter(record.get("style_tag", "未分类") for record in engine.get_library_records())
    return [
        {"name": name, "count": count}
        for name, count in sorted(counter.items())
        if name not in hidden
    ]


def _find_item(engine: Any, style: str, item_id: int) -> Optional[Dict[str, Any]]:
    records = db_list_records(style, limit=10000, offset=0)
    for record in records:
        if int(record.get("id") or 0) == int(item_id):
            return record
    return None


def _resolve_work(work: Any) -> Dict[str, Any]:
    raw = str(work or "").strip()
    if not raw:
        raise ValueError("缺少作品名称或作品编号")
    works = db_get_memory_list()
    for item in works:
        if str(item.get("id")) == raw:
            return item
    exact = [item for item in works if str(item.get("name") or "").strip() == raw]
    if len(exact) == 1:
        return exact[0]
    partial = [item for item in works if raw in str(item.get("name") or "")]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        names = "、".join(str(item.get("name")) for item in partial[:5])
        raise ValueError(f"找到多部匹配作品：{names}，请说得更具体或用作品编号")
    raise ValueError(f"未找到作品【{raw}】")


def _resolve_chapter(args: Dict[str, Any]) -> Dict[str, Any]:
    chapter_id = args.get("chapter_id")
    if chapter_id not in (None, "", 0, "0"):
        try:
            chapter = db_get_memory_chapter(int(chapter_id))
        except (TypeError, ValueError):
            chapter = None
        if not chapter:
            raise ValueError(f"未找到章节编号 {chapter_id}")
        return chapter
    work = str(args.get("work") or "").strip()
    title = str(args.get("chapter_title") or args.get("title") or "").strip()
    if work and title:
        memory = _resolve_work(work)
        chapters = db_list_memory_chapters(memory["id"])
        exact = [item for item in chapters if str(item.get("title") or "").strip() == title]
        if len(exact) == 1:
            chapter = db_get_memory_chapter(int(exact[0]["id"]))
            if chapter:
                return chapter
        partial = [item for item in chapters if title in str(item.get("title") or "")]
        if len(partial) == 1:
            chapter = db_get_memory_chapter(int(partial[0]["id"]))
            if chapter:
                return chapter
        raise ValueError(f"作品【{memory.get('name')}】里没找到章节【{title}】，请先查看章节列表")
    raise ValueError("需要提供章节编号 chapter_id，或者作品名加章节标题")


def _validate_polish_style(engine: Any, style: Any, style_weights: Any) -> tuple:
    raw_weights = style_weights if isinstance(style_weights, dict) else {}
    weights = {}
    for name, value in raw_weights.items():
        style_name = _require_style(engine, name)
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        if weight > 0:
            weights[style_name] = weight
    main_style = str(style or "").strip()
    if len(weights) >= 2:
        for name in weights:
            _require_style(engine, name)
        if not main_style:
            main_style = max(weights, key=weights.get)
        _require_style(engine, main_style)
        hidden = db_get_hidden_styles()
        for name in [main_style, *weights.keys()]:
            if name in hidden:
                raise ValueError(f"风格库【{name}】已停用，请先在风格库中恢复显示或换一个风格")
        return main_style, weights
    if not main_style and weights:
        main_style = max(weights, key=weights.get)
    main_style = _require_style(engine, main_style)
    hidden = db_get_hidden_styles()
    for name in [main_style, *weights.keys()]:
        if name in hidden:
            raise ValueError(f"风格库【{name}】已停用，请先在风格库中恢复显示或换一个风格")
    return main_style, {}


def _build_polish_config(style: str, style_weights: Dict[str, float], polish_mode: str,
                         memory_id: Optional[str], constraints: Dict[str, Any],
                         budget_tokens: int = 20000, style_review: bool = False) -> RunConfig:
    mode = str(polish_mode or "normal").strip().lower()
    if style_weights:
        label = " + ".join(f"{name} {round(weight * 100)}%" for name, weight in style_weights.items())
        goal = f"润色为复合风格（{label}），主风格【{style}】，保持剧情人物"
    else:
        goal = f"润色为【{style}】，保持剧情人物"
    return RunConfig(
        goal=goal,
        style=style,
        style_weights=dict(style_weights or {}),
        polish_mode=mode,
        memory_id=memory_id or None,
        quality_gate="medium",
        temperature=0.7,
        system_role="master_writer",
        top_k=3,
        max_repairs=2,
        budget_tokens=budget_tokens,
        auto_approve=True,
        style_review=bool(style_review),
        constraints=dict(constraints or {}),
    ).normalize()


def _check_style_cards_for_polish(engine: Any, config: RunConfig) -> Optional[Dict[str, Any]]:
    from fastapi import HTTPException
    from api.runs import _ensure_style_cards_ready

    try:
        _ensure_style_cards_ready(lambda: engine, config.style, config.style_weights)
    except HTTPException as error:
        detail = error.detail
        if isinstance(detail, dict) and detail.get("code") == "style_card_conflict":
            conflicts = []
            for group in detail.get("styles") or []:
                conflicts.extend(group.get("conflicts") or [])
            return {
                "message": detail.get("message") or "文风卡有待确认的修改冲突，请先处理后再润色",
                "conflicts": conflicts,
                "styles": detail.get("styles") or [],
            }
        raise ValueError(str(detail))
    return None


def _create_polish_run(engine: Any, source_text: str, config: RunConfig,
                       check_quota: bool = True) -> str:
    from api.runs import _check_quota

    if check_quota:
        quota_ok, snapshot, reasons = _check_quota("assistant", config.budget_tokens)
        if not quota_ok:
            message = "今日 Token 或成本额度不足，请稍后再试"
            if not snapshot.get("pricing_configured"):
                message += "（未配置 Token 单价时按 Token 上限判定）"
            raise ValueError(message)
    run_id = new_run_id()
    runs_repo.create_run(
        run_id,
        goal=config.goal or f"润色为{style_goal_label(config.style, config.style_weights)}，保持剧情人物",
        config=config.to_dict(),
        input_hash=text_digest(source_text),
        user_id="assistant",
        project_id=config.memory_id,
        idempotency_key=None,
        status=STATUS_QUEUED,
        source_text=source_text,
    )
    runs_repo.append_event(run_id, "run.queued", {
        "style": config.style,
        "style_weights": config.style_weights,
        "polish_mode": config.polish_mode,
        "quality_gate": config.quality_gate,
        "auto_approve": config.auto_approve,
        "user_id": "assistant",
    })
    return run_id


def _save_job(session_id: str, job: Dict[str, Any]) -> Dict[str, Any]:
    with _jobs_lock:
        _polish_jobs[job["job_id"]] = job
        _last_job_by_session[session_id or "default"] = job["job_id"]
        if len(_polish_jobs) > _MAX_JOBS:
            oldest = sorted(_polish_jobs.values(), key=lambda item: item.get("created_at") or "")
            for item in oldest[: len(_polish_jobs) - _MAX_JOBS]:
                _polish_jobs.pop(item["job_id"], None)
    try:
        payload = json.loads(json.dumps(job, ensure_ascii=False, default=str))
        db_save_polish_job(job["job_id"], session_id or "default", payload)
    except Exception as error:  # noqa: BLE001 持久化失败不阻塞当前进程使用
        logger.warning("助手润色任务落库失败 job=%s: %s", job.get("job_id"), error)
    return job


def _get_job(job_id: Any, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
    raw = str(job_id or "").strip()
    session_key = session_id or "default"
    with _jobs_lock:
        if not raw:
            raw = _last_job_by_session.get(session_key, "")
        cached = _polish_jobs.get(raw) if raw else None
        if cached is not None:
            return cached
    # 服务重启后内存任务丢失：从数据库恢复任务元数据（段落结果仍在 agent_runs/checkpoint 里）
    try:
        persisted = db_get_polish_job(raw) if raw else db_get_latest_polish_job(session_key)
    except Exception as error:  # noqa: BLE001
        logger.warning("读取助手润色任务失败 job=%s: %s", raw, error)
        persisted = None
    if not persisted:
        return None
    with _jobs_lock:
        _polish_jobs[persisted["job_id"]] = persisted
        _last_job_by_session[session_key] = persisted["job_id"]
    return persisted


def get_public_job(job_id: str) -> Optional[Dict[str, Any]]:
    """返回助手润色任务的完整快照（含段落原文与润色稿），供页面回填结果。"""
    raw = str(job_id or "").strip()
    with _jobs_lock:
        job = _polish_jobs.get(raw)
    if not job:
        try:
            job = db_get_polish_job(raw)
        except Exception as error:  # noqa: BLE001
            logger.warning("读取助手润色任务失败 job=%s: %s", raw, error)
            job = None
    if not job:
        return None
    job = json.loads(json.dumps(job, ensure_ascii=False, default=str))
    snapshot = _job_snapshot(job, full_drafts=True)
    snapshot["memory_id"] = job.get("memory_id") or ""
    snapshot["created_at"] = job.get("created_at") or ""
    snapshot["polish_mode"] = job.get("polish_mode") or "normal"
    return snapshot


def _run_snapshot(run_id: str) -> Dict[str, Any]:
    row = runs_repo.get_run(run_id)
    if not row:
        return {"run_id": run_id, "status": "unknown", "error": "未找到该润色任务"}
    snapshot = {
        "run_id": run_id,
        "status": row.get("status"),
        "error": row.get("error_message") or "",
        "created_at": str(row.get("created_at") or ""),
        "token_in": row.get("token_in") or 0,
        "token_out": row.get("token_out") or 0,
        "cost_usd": float(row.get("cost_usd") or 0),
    }
    if row.get("status") == "succeeded":
        checkpoint = runs_repo.load_latest_checkpoint(run_id) or {}
        state = checkpoint.get("state") or {}
        validation = state.get("validation") or {}
        snapshot.update({
            "draft": state.get("draft") or "",
            "validation_passed": validation.get("passed"),
            "repairs": state.get("repairs") or 0,
        })
    return snapshot


def _job_snapshot(job: Dict[str, Any], full_drafts: bool = False) -> Dict[str, Any]:
    paragraphs = []
    counts: Counter = Counter()
    total_token_in = 0
    total_token_out = 0
    for item in job.get("paragraphs") or []:
        idx = item.get("idx", 0)
        original = str(item.get("original") or "")
        if item.get("skipped"):
            counts["skipped"] += 1
            paragraphs.append({
                "idx": idx,
                "status": "skipped",
                "original": original,
                "polished": original,
                "style": job.get("style") or "",
                "token_in": 0,
                "token_out": 0,
                "total_tokens": 0,
            })
            continue
        snapshot = _run_snapshot(item["run_id"])
        status = snapshot.get("status") or "unknown"
        counts[status] += 1
        polished = snapshot.get("draft") or ""
        if not full_drafts and polished:
            polished = _truncate(polished, 600)
        token_in = int(snapshot.get("token_in") or 0)
        token_out = int(snapshot.get("token_out") or 0)
        total_token_in += token_in
        total_token_out += token_out
        paragraphs.append({
            "idx": idx,
            "run_id": item["run_id"],
            "status": status,
            "original": _truncate(original, 600) if not full_drafts else original,
            "polished": polished,
            "error": snapshot.get("error") or "",
            "repairs": snapshot.get("repairs") or 0,
            "validation_passed": snapshot.get("validation_passed"),
            "token_in": token_in,
            "token_out": token_out,
            "total_tokens": token_in + token_out,
        })
    total = len(paragraphs)
    done = sum(counts[name] for name in ("succeeded", "failed", "cancelled", "skipped"))
    if done < total:
        overall = "running" if (counts["running"] or counts["succeeded"]) else "queued"
    elif counts["failed"] or counts["cancelled"]:
        overall = "completed_with_errors"
    else:
        overall = "succeeded"
    result = {
        "job_id": job.get("job_id"),
        "kind": job.get("kind"),
        "title": job.get("title") or "",
        "style": job.get("style") or "",
        "status": overall,
        "total": total,
        "completed": done,
        "succeeded": counts["succeeded"],
        "failed": counts["failed"] + counts["cancelled"],
        "skipped": counts["skipped"],
        "token_in": total_token_in,
        "token_out": total_token_out,
        "total_tokens": total_token_in + total_token_out,
        "paragraphs": paragraphs,
    }
    if job.get("kind") == "single" and paragraphs:
        result["draft"] = paragraphs[0].get("polished") or ""
        result["original"] = paragraphs[0].get("original") or ""
    return result


def _prepare_polish_request(engine: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    chapter_id = args.get("chapter_id")
    work = str(args.get("work") or "").strip()
    chapter_title = str(args.get("chapter_title") or args.get("title") or "").strip()
    text = str(args.get("text") or "").strip()
    mode = str(args.get("mode") or "").strip().lower()
    chapter = None
    if chapter_id not in (None, "", 0, "0") or (work and chapter_title and not text):
        chapter = _resolve_chapter(args)
    if chapter:
        text = str(chapter.get("content") or "").strip()
        memory_id = chapter.get("mem_id")
        kind = "chapter"
        title = str(chapter.get("title") or "")
    else:
        memory_id = str(args.get("memory_id") or "").strip() or None
        if not memory_id and work:
            memory_id = _resolve_work(work)["id"]
        kind = "chapter" if mode == "chapter" else "single"
        title = str(args.get("chapter_title") or "").strip()
    if not text:
        raise ValueError("缺少要润色的文字，请提供 text，或者提供 chapter_id / 作品名和章节标题")
    style, style_weights = _validate_polish_style(engine, args.get("style"), args.get("style_weights"))
    polish_mode = str(args.get("polish_mode") or "normal").strip().lower()
    if polish_mode not in ("normal", "expand", "condense"):
        polish_mode = "normal"
    return {
        "kind": kind,
        "text": text,
        "chapter_id": chapter.get("id") if chapter else None,
        "memory_id": memory_id,
        "title": title,
        "style": style,
        "style_weights": style_weights,
        "polish_mode": polish_mode,
    }


def _preview_write(engine: Any, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """只读检查 + 生成确认卡片，不真正修改数据。"""
    if tool == "save_style_card":
        style = _require_style(engine, args.get("style"))
        content = str(args.get("content") or "").strip()
        if not content:
            raise ValueError("新文风卡内容不能为空")
        if len(content) > 6000:
            raise ValueError("文风卡内容过长，请控制在 6000 字以内")
        before = engine.style_card_state(style).get("content") or ""
        changes = style_card_store.section_diff(before, content)
        if not changes:
            raise ValueError("新内容与当前文风卡完全一样，不需要保存")
        lines = []
        for change in changes[:6]:
            old_text = _truncate(change["before"], 160) or "（原来没有）"
            new_text = _truncate(change["after"], 160) or "（删除）"
            lines.append(f"【{change['section']}】\n旧：{old_text}\n新：{new_text}")
        return {
            "summary": f"保存文风卡【{style}】的修改（共 {len(changes)} 处）",
            "details": "\n\n".join(lines),
            "arguments": {"style": style, "content": content, "reason": str(args.get("reason") or "对话助手修改")},
        }
    if tool == "regenerate_style_card":
        style = _require_style(engine, args.get("style"))
        pending = style_card_store.pending_conflicts(style)
        if pending:
            raise ValueError(f"风格【{style}】还有 {len(pending)} 处待确认冲突，请先处理冲突")
        return {
            "summary": f"按当前风格库重新生成【{style}】的文风卡",
            "details": "会调用大模型重新总结；如果用户之前改过文风卡，会自动合并不冲突的修改，冲突项会弹窗让你确认。",
            "arguments": {"style": style},
        }
    if tool == "resolve_style_card_conflict":
        style = _require_style(engine, args.get("style"))
        choice = str(args.get("choice") or "").strip().lower()
        if choice not in ("new", "mine", "both"):
            raise ValueError("choice 只能是 new、mine 或 both")
        pending = style_card_store.pending_conflicts(style)
        if not pending:
            raise ValueError(f"风格【{style}】没有待确认冲突")
        if args.get("resolve_all"):
            return {
                "summary": f"把【{style}】的全部 {len(pending)} 处冲突按「{choice}」处理",
                "details": "\n".join(f"【{c.get('section')}】{_truncate(c.get('reason'), 80)}" for c in pending),
                "arguments": {"style": style, "choice": choice, "resolve_all": True},
            }
        conflict_id = str(args.get("conflict_id") or "").strip()
        conflict = next((c for c in pending if c.get("conflict_id") == conflict_id), None)
        if not conflict:
            raise ValueError("没找到对应的冲突编号，请先查看待确认冲突")
        return {
            "summary": f"处理【{style}】·【{conflict.get('section')}】的冲突：{choice}",
            "details": f"新卡写法：{_truncate(conflict.get('new_card_text'), 200)}\n我的修改：{_truncate((conflict.get('user_change') or {}).get('after'), 200)}",
            "arguments": {"style": style, "conflict_id": conflict_id, "choice": choice, "resolve_all": False},
        }
    if tool == "add_style_item":
        style = _require_style(engine, args.get("style"))
        text = str(args.get("text") or "").strip()
        if not text:
            raise ValueError("要添加的文段不能为空")
        existing = {_text_digest(record.get("excerpt", "")) for record in db_list_records(style, limit=10000)}
        if _text_digest(text) in existing:
            raise ValueError("这条文段已经在风格库里了")
        return {
            "summary": f"给风格【{style}】添加一条文段",
            "details": _truncate(text, 400),
            "arguments": {"style": style, "text": text},
        }
    if tool == "update_style_item":
        style = _require_style(engine, args.get("style"))
        item_id = int(args.get("id") or 0)
        text = str(args.get("text") or "").strip()
        if item_id <= 0 or not text:
            raise ValueError("需要提供文段编号和新内容")
        old = _find_item(engine, style, item_id)
        if not old:
            raise ValueError(f"风格【{style}】里没有编号 {item_id} 的文段")
        return {
            "summary": f"修改风格【{style}】里的文段 #{item_id}",
            "details": f"旧：{_truncate(old.get('excerpt'), 200)}\n新：{_truncate(text, 200)}",
            "arguments": {"style": style, "id": item_id, "text": text},
        }
    if tool == "delete_style_item":
        style = _require_style(engine, args.get("style"))
        raw_ids = args.get("ids") or []
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]
        ids = []
        for value in raw_ids:
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number > 0 and number not in ids:
                ids.append(number)
        if not ids:
            raise ValueError("请提供要删除的文段编号")
        records = [record for record in db_list_records(style, limit=10000) if int(record.get("id") or 0) in ids]
        if not records:
            raise ValueError("没有找到要删除的文段")
        details = "\n".join(f"#{record['id']}：{_truncate(record.get('excerpt'), 120)}" for record in records)
        return {
            "summary": f"从风格【{style}】删除 {len(records)} 条文段",
            "details": details,
            "arguments": {"style": style, "ids": [int(record["id"]) for record in records]},
        }
    if tool == "rename_style":
        old_name = _require_style(engine, args.get("old_name"))
        new_name = str(args.get("new_name") or "").strip()
        if not new_name or new_name == old_name:
            raise ValueError("新风格名称必须有效且和旧名称不同")
        if new_name in engine.get_all_styles():
            raise ValueError(f"风格【{new_name}】已经存在")
        return {
            "summary": f"把风格【{old_name}】改名为【{new_name}】",
            "details": "文段、文风卡和修改记录会一起迁移到新名称。",
            "arguments": {"old_name": old_name, "new_name": new_name},
        }
    if tool == "delete_style":
        style = _require_style(engine, args.get("style"))
        count = db_count_records_by_style(style)
        total = db_count_records()
        if count >= total:
            raise ValueError("不能删除最后一个风格库")
        return {
            "summary": f"删除整个风格【{style}】（共 {count} 条文段）",
            "details": "会同时删除这个风格的文段、文风卡和修改记录，删除后无法恢复。",
            "arguments": {"style": style},
        }
    if tool == "start_polish":
        plan = _prepare_polish_request(engine, args)
        config = _build_polish_config(
            plan["style"], plan["style_weights"], plan["polish_mode"], plan["memory_id"], {}
        )
        blocked = _check_style_cards_for_polish(engine, config)
        if blocked:
            raise ValueError(blocked["message"] + "，请先处理文风卡冲突")
        public_args = {
            "style": plan["style"],
            "style_weights": plan["style_weights"],
            "polish_mode": plan["polish_mode"],
            "memory_id": plan["memory_id"],
            "kind": plan["kind"],
        }
        if plan["kind"] == "chapter":
            paragraphs = split_chapter_paragraphs(plan["text"])
            if not paragraphs:
                raise ValueError("没有识别到有效段落")
            if len(paragraphs) > _MAX_CHAPTER_PARAGRAPHS:
                raise ValueError(f"这一章有 {len(paragraphs)} 段，超过助手上限 {_MAX_CHAPTER_PARAGRAPHS} 段，请先在作品页分块处理")
            skip_count = sum(
                1 for paragraph in paragraphs
                if is_system_panel(paragraph) or len("".join(paragraph.split())) < 10
            )
            style_label = f"【{plan['style']}】" if not plan["style_weights"] else "复合风格"
            title_part = f"《{plan['title']}》" if plan["title"] else ""
            summary = f"发起整章润色{title_part}：共 {len(paragraphs)} 段，实际润色 {len(paragraphs) - skip_count} 段、跳过 {skip_count} 段，目标风格{style_label}"
            details = f"第一段预览：{_truncate(paragraphs[0], 160)}\n润色会按段创建任务并消耗模型额度，完成后可以问我查看进度和结果。"
            if plan.get("chapter_id"):
                public_args["chapter_id"] = plan["chapter_id"]
            else:
                public_args["text"] = plan["text"]
                public_args["mode"] = "chapter"
        else:
            style_label = f"【{plan['style']}】" if not plan["style_weights"] else "复合风格"
            summary = f"用{style_label}润色这段文字（约 {len(''.join(plan['text'].split()))} 字）"
            details = _truncate(plan["text"], 300)
            if plan["memory_id"]:
                details += f"\n会参考作品记忆：{plan['memory_id']}"
            public_args["text"] = plan["text"]
            public_args["mode"] = "single"
        return {
            "summary": summary,
            "details": details,
            "arguments": public_args,
        }
    raise ValueError(f"未知工具：{tool}")


def execute_tool(engine: Any, tool: str, args: Dict[str, Any], session_id: Optional[str] = None,
                 style_review: bool = False, chapter_context: bool = True) -> Dict[str, Any]:
    args = args or {}
    if tool == "list_styles":
        return {"styles": _style_counts(engine), "total": len(engine.get_library_records())}
    if tool == "get_style_card":
        style = _require_style(engine, args.get("style"))
        state = engine.style_card_state(style)
        return {
            "style": style,
            "exists": state.get("exists"),
            "stale": state.get("stale"),
            "updated_at": state.get("updated_at"),
            "content": state.get("content") or "",
            "pending_conflicts": state.get("pending_conflicts") or [],
            "active_edit_count": state.get("active_edit_count") or 0,
        }
    if tool == "list_style_edits":
        style = _require_style(engine, args.get("style"))
        edits = engine.style_card_state(style).get("edits") or []
        return {
            "style": style,
            "edits": [
                {
                    "id": item.get("id"),
                    "created_at": item.get("created_at"),
                    "source": item.get("source"),
                    "section": item.get("section"),
                    "status": item.get("status"),
                    "resolution": item.get("resolution") or "",
                    "before": _truncate(item.get("before"), 100),
                    "after": _truncate(item.get("after"), 100),
                }
                for item in edits[:10]
            ],
        }
    if tool == "list_style_card_conflicts":
        style = _require_style(engine, args.get("style"))
        return {"style": style, "conflicts": style_card_store.pending_conflicts(style)}
    if tool == "list_style_items":
        style = _require_style(engine, args.get("style"))
        limit = max(1, min(int(args.get("limit") or 20), 50))
        offset = max(0, int(args.get("offset") or 0))
        keyword = str(args.get("keyword") or "").strip()
        total = db_count_records_by_style(style)
        records = db_list_records(style, limit=10000, offset=0)
        if keyword:
            records = [record for record in records if keyword in str(record.get("excerpt") or "")]
            total = len(records)
        page = records[offset:offset + limit]
        return {
            "style": style,
            "total": total,
            "items": [
                {
                    "id": int(record.get("id") or 0),
                    "excerpt": _truncate(record.get("excerpt"), 160),
                    "source_file": record.get("source_file") or "",
                    "upload_time": record.get("upload_time") or "",
                }
                for record in page
            ],
        }
    if tool == "save_style_card":
        style = _require_style(engine, args.get("style"))
        content = str(args.get("content") or "").strip()
        state = engine.save_style_card(style, content, source="agent", reason=str(args.get("reason") or "对话助手修改"))
        return {"message": f"已保存文风卡【{style}】，修改记录已保留。", "state": {"style": style, "content": state.get("content"), "updated_at": state.get("updated_at")}}
    if tool == "regenerate_style_card":
        style = _require_style(engine, args.get("style"))
        result = engine.regenerate_style_card(style)
        if result.get("status") == "error":
            raise ValueError(result.get("message") or "生成文风卡失败")
        if result.get("status") == "conflict_pending":
            return {"message": f"文风卡【{style}】已更新，但有 {len(result.get('conflicts') or [])} 处冲突需要确认。", "status": result.get("status"), "conflicts": result.get("conflicts") or []}
        return {"message": f"文风卡【{style}】已更新。", "status": result.get("status")}
    if tool == "resolve_style_card_conflict":
        style = _require_style(engine, args.get("style"))
        choice = str(args.get("choice") or "").strip().lower()
        if args.get("resolve_all"):
            pending = style_card_store.pending_conflicts(style)
            if not pending:
                raise ValueError("没有待确认冲突")
            for conflict in list(pending):
                engine.resolve_style_card_conflict(style, conflict["conflict_id"], choice)
            return {"message": f"已把文风卡【{style}】的 {len(pending)} 处冲突全部按「{choice}」处理。"}
        conflict_id = str(args.get("conflict_id") or "").strip()
        engine.resolve_style_card_conflict(style, conflict_id, choice)
        return {"message": f"已处理文风卡【{style}】的一处冲突。"}
    if tool == "add_style_item":
        style = _require_style(engine, args.get("style"))
        text = str(args.get("text") or "").strip()
        embedding = encode_texts_batched(engine.model_embed, [text], batch_size=1, normalize_embeddings=True)[0]
        db_add_records([{
            "style_tag": style,
            "excerpt": text,
            "source": "assistant_add",
            "embedding": embedding,
            "manual_review": "accepted",
            "upload_time": _now_iso(),
            "source_file": "assistant",
            "batch_id": f"assistant_{uuid4().hex[:10]}",
            "added_by": "assistant",
        }])
        engine.invalidate_caches()
        return {"message": f"已给风格【{style}】添加一条文段。"}
    if tool == "update_style_item":
        style = _require_style(engine, args.get("style"))
        item_id = int(args.get("id") or 0)
        text = str(args.get("text") or "").strip()
        embedding = encode_texts_batched(engine.model_embed, [text], batch_size=1, normalize_embeddings=True)[0]
        updated = db_update_record_excerpt(item_id, style, text, embedding)
        if updated == 0:
            raise ValueError("未找到要修改的文段")
        engine.invalidate_caches()
        return {"message": f"已修改风格【{style}】里的文段 #{item_id}。"}
    if tool == "delete_style_item":
        style = _require_style(engine, args.get("style"))
        ids = [int(value) for value in (args.get("ids") or []) if str(value).isdigit()]
        if not ids:
            raise ValueError("没有有效的文段编号")
        matched = [int(record["id"]) for record in db_list_records(style, limit=10000) if int(record.get("id") or 0) in ids]
        if not matched:
            raise ValueError("没有找到要删除的文段")
        if len(matched) >= db_count_records():
            raise ValueError("不能删除全部语料，至少需要保留一条")
        deleted = db_delete_records_by_ids(matched)
        engine.invalidate_caches()
        return {"message": f"已从风格【{style}】删除 {deleted} 条文段。"}
    if tool == "rename_style":
        old_name = _require_style(engine, args.get("old_name"))
        new_name = str(args.get("new_name") or "").strip()
        renamed = db_rename_style(old_name, new_name)
        if renamed == 0:
            raise ValueError(f"未找到风格库【{old_name}】")
        db_rename_style_card(old_name, new_name)
        style_card_store.rename_style_record(old_name, new_name)
        engine.invalidate_caches()
        return {"message": f"已把风格【{old_name}】改名为【{new_name}】。"}
    if tool == "delete_style":
        style = _require_style(engine, args.get("style"))
        total_before = db_count_records()
        deleted = db_delete_style(style)
        if deleted == 0:
            raise ValueError(f"未找到风格库【{style}】")
        if deleted >= total_before:
            raise ValueError("不能删除最后一个风格库")
        db_delete_style_card(style)
        style_card_store.delete_style_record(style)
        engine.invalidate_caches()
        return {"message": f"已删除风格【{style}】和它的 {deleted} 条文段。"}
    if tool == "list_works":
        works = db_get_memory_list()
        return {
            "total": len(works),
            "works": [
                {
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "chapter_count": item.get("chapter_count") or 0,
                    "memory_count": item.get("count") or 0,
                    "latest_chapter_title": item.get("latest_chapter_title") or "",
                    "latest_chapter_at": str(item.get("latest_chapter_at") or ""),
                }
                for item in works
            ],
        }
    if tool == "list_work_chapters":
        work = _resolve_work(args.get("work"))
        chapters = db_list_memory_chapters(work["id"])
        return {
            "work": {"id": work.get("id"), "name": work.get("name")},
            "total": len(chapters),
            "chapters": [
                {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "word_count": item.get("word_count"),
                    "created_at": str(item.get("created_at") or ""),
                    "preview": item.get("preview") or "",
                }
                for item in chapters
            ],
        }
    if tool == "get_chapter_content":
        chapter = _resolve_chapter(args)
        content = str(chapter.get("content") or "")
        return {
            "id": chapter.get("id"),
            "mem_id": chapter.get("mem_id"),
            "title": chapter.get("title"),
            "word_count": chapter.get("word_count"),
            "content": _truncate(content, 8000),
            "truncated": len(content) > 8000,
        }
    if tool == "start_polish":
        plan = _prepare_polish_request(engine, args)
        config = _build_polish_config(
            plan["style"], plan["style_weights"], plan["polish_mode"], plan["memory_id"], {},
            style_review=style_review,
        )
        blocked = _check_style_cards_for_polish(engine, config)
        if blocked:
            return blocked
        if plan["kind"] == "chapter":
            paragraphs = split_chapter_paragraphs(plan["text"])
            if not paragraphs:
                raise ValueError("没有识别到有效段落")
            if len(paragraphs) > _MAX_CHAPTER_PARAGRAPHS:
                raise ValueError(f"这一章有 {len(paragraphs)} 段，超过助手上限 {_MAX_CHAPTER_PARAGRAPHS} 段，请先在作品页分块处理")
            pending_paragraphs = [
                paragraph for paragraph in paragraphs
                if not is_system_panel(paragraph) and len("".join(paragraph.split())) >= 10
            ]
            paragraph_budget = 5000
            chapter_budget = paragraph_budget * len(pending_paragraphs)
            if pending_paragraphs and chapter_budget > AGENT_CHAPTER_TOKEN_CAP:
                raise ValueError(
                    f"本章需处理 {len(pending_paragraphs)} 段，按每段预留 {paragraph_budget} Token "
                    f"共需 {chapter_budget} Token，超过单章上限 {AGENT_CHAPTER_TOKEN_CAP} Token，请分块处理"
                )
            job_id = f"job_{uuid4().hex[:10]}"
            job_paragraphs = []
            created_run_ids: List[str] = []
            previous = ""
            try:
                for idx, paragraph in enumerate(paragraphs):
                    compact = "".join(paragraph.split())
                    if is_system_panel(paragraph) or len(compact) < 10:
                        job_paragraphs.append({"idx": idx, "original": paragraph, "skipped": True})
                        previous = paragraph
                        continue
                    constraints = {}
                    if previous and chapter_context:
                        constraints["chapter_context"] = (
                            "【章节上下文】\n"
                            f"上文：{_truncate(previous, 240)}\n"
                            "衔接：仅核对人物/场景/称谓；不照抄、不加过渡词；"
                            "不确定说话人/指代时不补主语人名；只输出当前段。"
                        )
                    paragraph_config = _build_polish_config(
                        plan["style"], plan["style_weights"], plan["polish_mode"], plan["memory_id"],
                        constraints, budget_tokens=paragraph_budget, style_review=style_review,
                    )
                    run_id = _create_polish_run(engine, paragraph, paragraph_config)
                    created_run_ids.append(run_id)
                    job_paragraphs.append({"idx": idx, "original": paragraph, "run_id": run_id})
                    previous = paragraph
            except Exception:
                for run_id in created_run_ids:
                    try:
                        runs_repo.request_cancel(run_id)
                    except Exception:  # noqa: BLE001
                        pass
                raise
            job = {
                "job_id": job_id,
                "kind": "chapter",
                "title": plan.get("title") or "",
                "style": plan["style"],
                "polish_mode": plan["polish_mode"],
                "memory_id": plan["memory_id"],
                "created_at": _now_iso(),
                "paragraphs": job_paragraphs,
            }
            _save_job(session_id or "default", job)
            snapshot = _job_snapshot(job, full_drafts=False)
            return {
                "message": f"已开始整章润色：共 {snapshot['total']} 段，跳过 {snapshot['skipped']} 段。任务编号 {job_id}，稍后可以问我“查看润色进度”。",
                "job_id": job_id,
                "total": snapshot["total"],
                "skipped": snapshot["skipped"],
            }
        run_id = _create_polish_run(engine, plan["text"], config)
        job_id = f"job_{uuid4().hex[:10]}"
        job = {
            "job_id": job_id,
            "kind": "single",
            "title": plan.get("title") or "",
            "style": plan["style"],
            "polish_mode": plan["polish_mode"],
            "memory_id": plan["memory_id"],
            "created_at": _now_iso(),
            "paragraphs": [{"idx": 0, "original": plan["text"], "run_id": run_id}],
        }
        _save_job(session_id or "default", job)
        return {
            "message": f"已开始润色，任务编号 {job_id}（内部任务 {run_id}）。稍后可以问我“查看润色进度和结果”。",
            "job_id": job_id,
            "run_id": run_id,
        }
    if tool == "get_polish_job":
        job = _get_job(args.get("job_id"), session_id)
        if job:
            return _job_snapshot(job, full_drafts=False)
        run_id = str(args.get("run_id") or "").strip()
        if run_id:
            snapshot = _run_snapshot(run_id)
            return snapshot
        raise ValueError("还没有润色任务记录，请先发起润色，或提供 job_id / run_id")
    if tool == "get_polish_paragraph":
        job = _get_job(args.get("job_id"), session_id)
        if not job:
            raise ValueError("还没有润色任务记录，请先发起润色")
        try:
            idx = int(args.get("idx"))
        except (TypeError, ValueError):
            raise ValueError("请提供段落下标 idx（从 0 开始）") from None
        snapshot = _job_snapshot(job, full_drafts=True)
        item = next((entry for entry in snapshot["paragraphs"] if int(entry.get("idx", -1)) == idx), None)
        if not item:
            raise ValueError(f"没有第 {idx} 段，总共 {snapshot['total']} 段")
        return {"job_id": job["job_id"], "style": job["style"], "paragraph": item}
    raise ValueError(f"未知工具：{tool}")


def _tool_catalog() -> str:
    return "\n".join(
        f"- {name}（{'修改类，需用户确认' if spec['write'] else '查询类，直接执行'}）：{spec['desc']}"
        for name, spec in TOOLS.items()
    )


def _build_prompt(engine: Any, message: str, history: List[Dict[str, str]], context: Dict[str, Any], scratch: List[str]) -> str:
    styles = _style_counts(engine)
    style_text = "、".join(f"{item['name']}（{item['count']}条）" for item in styles) or "（暂无风格库）"
    history_lines = []
    for item in (history or [])[-8:]:
        role = "用户" if item.get("role") == "user" else "助手"
        history_lines.append(f"{role}：{_truncate(item.get('content'), 300)}")
    scratch_text = "\n\n".join(scratch) if scratch else "（暂无）"
    return f"""你是小说润色系统里的助手，可以处理「文风卡 / 风格库」和「作品 / 润色」两类事情。
当前风格库：{style_text}
当前页面上下文：{json.dumps(context or {}, ensure_ascii=False)}

可用工具：
{_tool_catalog()}

规则：
1. 风格名必须使用上面列出的原名，不要自己编。
2. 查询类工具可以直接调用；修改类工具和发起润色只生成待确认操作，由系统请用户确认，你不能说已经完成。
3. 一次只调用一个工具；需要多步时先调用一个，拿到结果后再决定。
4. 用户说“当前风格”时优先用上下文里的 style；说“当前作品”时优先用上下文里的 work_id / work_name。
5. 发起单段润色用 text；发起整章润色优先用 chapter_id，或者用 work + chapter_title 先查章节再润色。
6. 发起润色后把返回的 job_id 告诉用户；用户问进度或结果时调用 get_polish_job，不传 job_id 默认查本次对话最近一次润色；想看整章里某一段完整结果时用 get_polish_paragraph。汇报润色结果时，把返回的 token_in / token_out / total_tokens 用「本次用量：输入 X Token、输出 Y Token、合计 Z Token」告诉用户，只讲 Token，不要提金额或美元。
7. 信息不够就在 reply 里追问，tool 设为 null。
8. 只输出 JSON，不要 Markdown 代码块，格式：
{{"reply": "给用户的简短回复", "tool": null 或 "工具名", "arguments": {{}}, "summary": "修改类操作的一句话说明"}}

对话记录：
{chr(10).join(history_lines) if history_lines else "（无）"}

中间结果：
{scratch_text}

用户现在说：{message}
"""


def _store_pending(session_id: str, payload: Dict[str, Any]) -> None:
    with _pending_lock:
        _pending_actions[session_id] = payload
    try:
        db_save_pending(session_id, payload, ttl_seconds=_PENDING_TTL)
    except Exception as error:  # noqa: BLE001 持久化失败时仍保留内存待确认操作
        logger.warning("助手待确认操作落库失败 session=%s: %s", session_id, error)


def _load_pending(session_id: str) -> Optional[Dict[str, Any]]:
    with _pending_lock:
        pending = _pending_actions.get(session_id)
    if pending:
        return pending
    try:
        pending = db_get_pending(session_id)
    except Exception as error:  # noqa: BLE001
        logger.warning("读取助手待确认操作失败 session=%s: %s", session_id, error)
        pending = None
    if pending:
        with _pending_lock:
            _pending_actions[session_id] = pending
    return pending


def _remove_pending(session_id: str) -> None:
    with _pending_lock:
        _pending_actions.pop(session_id, None)
    try:
        db_delete_pending(session_id)
    except Exception as error:  # noqa: BLE001
        logger.warning("删除助手待确认操作失败 session=%s: %s", session_id, error)


def _cleanup_pending() -> None:
    now = time.time()
    expired = [sid for sid, item in _pending_actions.items() if now - item.get("created_at_ts", 0) > _PENDING_TTL]
    for sid in expired:
        _pending_actions.pop(sid, None)
    try:
        db_cleanup_pending()
    except Exception:  # noqa: BLE001 清理失败不影响对话
        pass


def recover_after_restart() -> int:
    """服务启动时调用：清理已过期的助手待确认操作；未过期的会在下次确认时从数据库恢复。"""
    try:
        return int(db_cleanup_pending())
    except Exception as error:  # noqa: BLE001
        logger.warning("清理过期助手待确认操作失败：%s", error)
        return 0


def _make_reply(text: str, **extra: Any) -> Dict[str, Any]:
    payload = {"reply": text}
    payload.update(extra)
    return payload


def chat(engine: Any, session_id: str, message: str, history: List[Dict[str, str]], context: Dict[str, Any]) -> Dict[str, Any]:
    session_id = str(session_id or "default")
    message = str(message or "").strip()
    style_review = bool((context or {}).get("style_review"))
    chapter_context = bool((context or {}).get("chapter_context", True))
    if not message:
        return _make_reply("请告诉我你想查看或修改哪个风格。")
    _cleanup_pending()
    pending = _load_pending(session_id)
    normalized = message.strip("。！!？? ")
    if pending and normalized in CONFIRM_WORDS:
        return confirm(engine, session_id, pending.get("action_id") or "", True)
    if pending and normalized in CANCEL_WORDS:
        return confirm(engine, session_id, pending.get("action_id") or "", False)

    scratch: List[str] = []
    for _ in range(4):
        prompt = _build_prompt(engine, message, history, context, scratch)
        raw = engine.call_deepseek(
            prompt,
            temperature=0.2,
            task_type="assistant_plan",
            metadata={"stage": "assistant_plan"},
        )
        data = _parse_json_object(raw)
        if not data:
            return _make_reply("我暂时没理解清楚，可以换个说法再试一次。")
        reply_text = str(data.get("reply") or "").strip()
        tool = str(data.get("tool") or "").strip()
        if not tool:
            return _make_reply(reply_text or "好的。")
        if tool not in TOOLS:
            scratch.append(f"【工具错误】未知工具 {tool}，请从可用工具里选择。")
            continue
        args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
        if TOOLS[tool]["write"]:
            try:
                preview = _preview_write(engine, tool, args)
            except Exception as error:  # noqa: BLE001
                scratch.append(f"【操作无法执行】{tool}：{error}。请根据错误回复用户或换一个工具。")
                continue
            action_id = f"act_{uuid4().hex[:12]}"
            full_args = preview.get("arguments") or args
            pending_payload = {
                "action_id": action_id,
                "tool": tool,
                "arguments": full_args,
                "summary": preview.get("summary") or data.get("summary") or tool,
                "details": preview.get("details") or "",
                "style_review": style_review,
                "chapter_context": chapter_context,
            }
            _store_pending(session_id, {**pending_payload, "created_at_ts": time.time()})
            public_args = {
                key: value for key, value in full_args.items()
                if key not in ("text", "content")
            }
            public_payload = {**pending_payload, "arguments": public_args}
            return _make_reply(reply_text or "请确认下面这个操作。", pending_action=public_payload)
        try:
            result = execute_tool(engine, tool, args, session_id=session_id)
            scratch.append(f"【{tool} 结果】{json.dumps(result, ensure_ascii=False)[:4000]}")
        except Exception as error:  # noqa: BLE001
            scratch.append(f"【{tool} 执行失败】{error}")
    return _make_reply("这个请求步骤有点多，我先停在这里。可以把要求拆成一句更具体的指令再试一次。")


def confirm(engine: Any, session_id: str, action_id: str, approve: bool) -> Dict[str, Any]:
    session_id = str(session_id or "default")
    _cleanup_pending()
    pending = _load_pending(session_id)
    if not pending or (action_id and pending.get("action_id") != action_id):
        return _make_reply("没有找到待确认的操作，可能已经处理或过期了。")
    _remove_pending(session_id)
    if not approve:
        return _make_reply("好的，已取消这次操作。", cancelled=True)
    try:
        result = execute_tool(
            engine,
            pending["tool"],
            pending.get("arguments") or {},
            session_id=session_id,
            style_review=bool(pending.get("style_review")),
            chapter_context=bool(pending.get("chapter_context", True)),
        )
    except Exception as error:  # noqa: BLE001
        return _make_reply(f"执行失败：{error}", error=str(error))
    if result.get("conflicts"):
        # 文风卡冲突未解决前保留这次待确认操作，前端解决冲突后可自动重试
        _store_pending(session_id, pending)
    return _make_reply(result.get("message") or "已完成。", result=result)
