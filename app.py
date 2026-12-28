import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import demo
from config import (
    AGENT_CHAPTER_TOKEN_CAP,
    AGENT_DAILY_TOKEN_CAP,
    normalize_deepseek_key,
)
from database import (
    add_records as db_add_records,
    count_records as db_count_records,
    count_records_by_style as db_count_records_by_style,
    create_memory_chapter as db_create_memory_chapter,
    delete_memory_chapter as db_delete_memory_chapter,
    delete_memory_items_by_chapter as db_delete_memory_items_by_chapter,
    delete_records_by_ids as db_delete_records_by_ids,
    delete_style as db_delete_style,
    delete_style_card as db_delete_style_card,
    get_hidden_styles as db_get_hidden_styles,
    get_style_card as db_get_style_card,
    get_work_memory_profile as db_get_work_memory_profile,
    save_work_memory_profile as db_save_work_memory_profile,
    get_all_records as db_get_all_records,
    get_memory_chapter as db_get_memory_chapter,
    get_polish_history as db_get_polish_history,
    get_styles as db_get_styles,
    list_memory_chapters as db_list_memory_chapters,
    list_memory_chapters_for_export as db_list_memory_chapters_for_export,
    list_polish_history as db_list_polish_history,
    list_records as db_list_records,
    ping as db_ping,
    refresh_memory_library_stats as db_refresh_memory_library_stats,
    rename_memory as db_rename_memory,
    rename_style as db_rename_style,
    rename_style_card as db_rename_style_card,
    reorder_memory_chapters as db_reorder_memory_chapters,
    save_polish_history as db_save_polish_history,
    save_style_card as db_save_style_card,
    set_style_hidden as db_set_style_hidden,
    summarize_llm_usage as db_summarize_llm_usage,
    summarize_llm_usage_today as db_summarize_llm_usage_today,
    update_memory_chapter as db_update_memory_chapter,
    update_polish_history as db_update_polish_history,
    update_record_excerpt as db_update_record_excerpt,
    delete_polish_history as db_delete_polish_history,
)
from db import runs as runs_repo
from engine import DeepSeekError, PolishingEngine
from library_agent import get_agent_job, start_agent_screen
import style_card_store
from library_manager import (
    clean_uploaded_text,
    encode_texts_batched,
    extract_style_portrait,
    repair_excerpt,
    split_memory_text,
    split_text_for_lib,
)
from work_memory import build_profile, merge_manual_fields
from diagnostics import collect_diagnostics
from logging_utils import install_log_redaction, request_id_from_headers

install_log_redaction()
logger = logging.getLogger("app.request")
from api.runs import build_router as build_agent_router, build_web_router
from api.chapter import build_router as build_chapter_agent_router, build_web_router as build_web_chapter_router
from api.demo import build_router as build_demo_router

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

load_dotenv(BASE_DIR / ".env")
DEEPSEEK_API_KEY = normalize_deepseek_key(os.getenv("DEEPSEEK_API_KEY"))

app = FastAPI(
    title="小说润色系统",
    description="面向连载小说作者的文笔润色系统：自建风格库、作品记忆与整章润色",
    version="2.2.0",
)

# 本地版安全边界：管理接口（/api/*）与页面自用接口（/api/web/*）只允许本机访问。
# 说明：Docker 端口转发后容器内看到的客户端 IP 可能是网桥网关，不能只靠 client.host 判断，
# 因此这里以 Host 白名单为主，同时 docker-compose 默认只绑定 127.0.0.1。
# /api/v1/* 保留独立 API Key 鉴权，供脚本或高级用户远程调用。
_LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1", "[::1]"}


def _is_local_host(host_header: str) -> bool:
    host = str(host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        hostname = host.split("]", 1)[0] + "]"
    else:
        hostname = host.split(":", 1)[0]
    extra = {
        item.strip().lower()
        for item in str(os.getenv("NOVEL_LOCAL_HOSTS", "") or "").split(",")
        if item.strip()
    }
    return hostname in _LOCAL_HOSTNAMES or hostname in extra


_DEMO_API_ALLOW = {"/api/health", "/api/demo/config", "/api/demo/polish"}
_DEMO_BLOCKED_STATIC = {"/static/debug.html", "/static/legacy.js", "/static/legacy.css"}


@app.middleware("http")
async def local_only_guard(request: Request, call_next):
    path = request.url.path or ""
    if demo.is_demo_mode():
        # 演示模式：只开放演示页面、演示接口和健康检查，其余接口与文档一律拒绝
        blocked_paths = {"/docs", "/redoc", "/openapi.json"}
        response = None
        if (
            path in blocked_paths
            or path.startswith("/docs/")
            or path.startswith("/redoc/")
            or path in _DEMO_BLOCKED_STATIC
            or (path.startswith("/static/") and any(word in path.lower() for word in ("debug", "legacy")))
        ):
            response = JSONResponse(status_code=404, content={"detail": "Not Found"})
        elif path.startswith("/api/") and path not in _DEMO_API_ALLOW:
            response = JSONResponse(
                status_code=403,
                content={"detail": "演示模式不开放该接口，仅支持受限的演示润色"},
            )
        if response is None:
            response = await call_next(request)
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return response

    is_v1 = path == "/api/v1" or path.startswith("/api/v1/")
    if path.startswith("/api/demo/"):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    if path.startswith("/api/") and not is_v1 and not _is_local_host(request.headers.get("host", "")):
        return JSONResponse(
            status_code=403,
            content={"detail": "该接口仅允许本机访问；如需远程调用请使用带 API Key 的 /api/v1/* 接口"},
        )
    return await call_next(request)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """为每个请求生成/透传请求 ID，写访问日志（不记录查询参数与正文），并兜底 500。"""
    request_id = request_id_from_headers(request.headers)
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:  # noqa: BLE001 统一返回带请求 ID 的中文错误，避免堆栈泄漏
        logger.exception(
            "请求异常 request_id=%s method=%s path=%s error=%s",
            request_id, request.method, request.url.path, type(error).__name__,
        )
        response = JSONResponse(
            status_code=500,
            content={"detail": "服务内部出错了，请稍后重试；如果一直失败，请查看诊断信息并把请求编号一起反馈", "request_id": request_id},
        )
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    response.headers["X-Request-ID"] = request_id
    if request.url.path.startswith("/api/"):
        logger.info(
            "request_id=%s %s %s -> %s %sms",
            request_id, request.method, request.url.path, response.status_code, elapsed_ms,
        )
    return response


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

_engine: Optional[PolishingEngine] = None
_engine_lock = threading.Lock()
_library_lock = threading.Lock()
_train_lock = threading.Lock()
_memory_lock = threading.Lock()
_portrait_lock = threading.Lock()
_portrait_cache: Dict[tuple, Dict[str, Any]] = {}


def get_engine() -> PolishingEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = PolishingEngine(DEEPSEEK_API_KEY)
    return _engine


# Agent 路由（/api/v1/*）：润色任务队列、章节体检、段落路由与剧情灵感
app.include_router(build_agent_router(get_engine))
app.include_router(build_web_router(get_engine))
app.include_router(build_chapter_agent_router(get_engine))
app.include_router(build_web_chapter_router(get_engine))
# 在线演示接口（/api/demo/*）：仅在 DEMO_MODE=1 时由中间件放行
app.include_router(build_demo_router(get_engine))


def _start_inline_agent_worker() -> None:
    """默认在 API 进程内起一个后台 worker，便于一条命令启动；多 worker 部署时设 AGENT_INLINE_WORKER=0。"""
    try:
        from agent.worker import start_inline_worker

        start_inline_worker(get_engine)
    except Exception as error:
        print(f"[agent] 内联 worker 启动失败：{error}")


def _stop_inline_agent_worker() -> None:
    try:
        from agent.worker import stop_inline_worker

        stop_inline_worker()
    except Exception:
        pass


def _seed_demo_data_safely() -> None:
    try:
        demo.ensure_demo_seed(get_engine())
    except Exception as error:  # noqa: BLE001 演示数据初始化失败不阻止服务启动
        print(f"[demo] 演示数据初始化失败：{type(error).__name__}: {error}")


def _recover_persisted_jobs() -> None:
    """服务重启后把上次进程遗留的后台任务标记为已中断，并清理过期待确认操作。"""
    try:
        from novel_import import mark_interrupted_full_import_jobs

        mark_interrupted_full_import_jobs()
    except Exception as error:  # noqa: BLE001
        print(f"[jobs] 恢复整本导入任务失败：{error}")
    try:
        from library_agent import mark_interrupted_agent_screen_jobs

        mark_interrupted_agent_screen_jobs()
    except Exception as error:  # noqa: BLE001
        print(f"[jobs] 恢复智能筛选任务失败：{error}")
    try:
        from agent.assistant import recover_after_restart

        recover_after_restart()
    except Exception as error:  # noqa: BLE001
        print(f"[jobs] 清理助手待确认操作失败：{error}")


def _on_startup() -> None:
    if demo.is_demo_mode():
        # 演示模式不启动后台 Worker，只准备公版演示数据
        _seed_demo_data_safely()
        return
    _recover_persisted_jobs()
    _start_inline_agent_worker()


app.router.add_event_handler("startup", _on_startup)
app.router.add_event_handler("shutdown", _stop_inline_agent_worker)


def ensure_style(engine: PolishingEngine, style: str) -> None:
    if style not in engine.get_all_styles():
        raise HTTPException(status_code=400, detail=f"未知风格：{style}")


def ensure_memory(engine: PolishingEngine, memory_id: Optional[str]) -> None:
    if not memory_id:
        return
    if not any(item.get('id') == memory_id for item in engine.get_memory_list()):
        raise HTTPException(status_code=404, detail=f"未找到记忆库：{memory_id}")


def refresh_work_memory_safely(engine: PolishingEngine, mem_id: Optional[str]) -> None:
    """章节变化后重建作品结构化记忆；失败只记日志，不影响章节保存。"""
    if not mem_id:
        return
    try:
        engine.refresh_work_memory(mem_id)
    except Exception as error:  # noqa: BLE001 记忆重建失败不阻塞主流程
        print(f"[work_memory] 重建作品记忆失败（{mem_id}）：{type(error).__name__}: {error}")


def read_library_records() -> List[Dict[str, Any]]:
    """兼容旧调用名，实际从 PostgreSQL 读取风格库。"""
    return db_get_all_records()


def clear_portrait_cache() -> None:
    with _portrait_lock:
        _portrait_cache.clear()


def summarize_safely(engine: PolishingEngine, prompt: str, **kwargs) -> str:
    """大模型不可用时返回空串，让风格画像回退到纯算法结果。"""
    try:
        return engine.call_deepseek(prompt, **kwargs)
    except DeepSeekError:
        return ""


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_CHUNKS = 3000


def read_uploaded_text(file: UploadFile) -> str:
    """读取上传的 TXT 内容，校验大小上限，并自动识别 UTF-8 / GB18030 编码。

    旧实现一律按 UTF-8 解码并忽略错误，GB18030 的文件（如《呼兰河传》）会被
    静默吞掉整段汉字，入库后表现为缺字、乱码。这里先试 UTF-8，失败再试 GB18030。
    """
    size = getattr(file, "size", None)
    if size is not None and size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件过大，请上传小于 5MB 的文本，或先截取其中几章再上传")

    raw_bytes = file.file.read()
    if size is None and len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件过大，请上传小于 5MB 的文本，或先截取其中几章再上传")

    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def cap_chunks(chunks: List[str]) -> tuple:
    """限制单次处理的切片数量，超出部分直接丢弃，避免超大文本撑爆内存。"""
    return chunks[:MAX_CHUNKS], max(len(chunks) - MAX_CHUNKS, 0)


def _text_digest(text: str) -> str:
    return hashlib.md5(str(text).strip().encode("utf-8")).hexdigest()


# 文件名里常见的作者后缀，用于把「《骆驼祥子》老舍」还原成「骆驼祥子」
AUTHOR_SUFFIXES = (
    "老舍", "鲁迅", "萧红", "郁达夫", "巴金", "茅盾", "沈从文",
    "曹雪芹", "罗贯中", "吴承恩", "施耐庵", "张爱玲", "钱钟书",
)


def derive_source_tag(source_file: Optional[str]) -> str:
    """从上传文件名推导来源书目，避免所有入库记录都写成 custom_upload。"""
    name = Path(str(source_file or "")).stem.strip()
    name = re.sub(r"[《》]", "", name)
    name = re.sub(r"[（(][^)）]*[)）]", "", name).strip()
    for suffix in AUTHOR_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)].strip(" -_")
            break
    return name or "custom_upload"


CHAPTER_TITLE_LINE_RE = re.compile(
    r"^\s*(?:正文\s*)?(第[0-9零〇一二三四五六七八九十百千万两]+[章节卷回部篇][^\n]{0,60})\s*$"
)


def split_text_into_chapters(text: str) -> List[Dict[str, str]]:
    """按「第X章/节/卷」标题切分章节；切不出来就整篇作为一章。"""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    chapters: List[Dict[str, str]] = []
    current_title = ""
    buffer: List[str] = []

    def flush() -> None:
        nonlocal current_title, buffer
        content = "\n".join(buffer).strip()
        if content:
            title = current_title or f"第{len(chapters) + 1}章"
            chapters.append({"title": title[:80], "content": content})
        current_title = ""
        buffer = []

    for line in normalized.split("\n"):
        match = CHAPTER_TITLE_LINE_RE.match(line)
        if match:
            flush()
            current_title = match.group(1).strip()
        else:
            buffer.append(line)
    flush()

    if not chapters and normalized.strip():
        chapters.append({"title": "第1章", "content": normalized.strip()})
    return chapters


def filter_duplicate_texts(style_name: str, texts: List[str]) -> tuple:
    """过滤与库内（同 style_tag）或同批次内完全重复的文段，返回 (保留列表, 跳过条数)。"""
    existing = {_text_digest(record.get("excerpt", "")) for record in db_list_records(style_name)}
    kept: List[str] = []
    seen = set()
    skipped = 0
    for text in texts:
        digest = _text_digest(text)
        if digest in existing or digest in seen:
            skipped += 1
            continue
        seen.add(digest)
        kept.append(text)
    return kept, skipped


def build_reference_vector(engine: PolishingEngine, style_name: str, reference_text: str) -> np.ndarray:
    """显式范文优先；未提供范文时，用已有风格库的 BGE 质心作为参考向量。"""
    text = reference_text.strip()
    if text:
        return encode_texts_batched(engine.model_embed, [text])[0]

    style_texts = [
        record['excerpt']
        for record in engine.get_library_records()
        if record.get('style_tag') == style_name
    ]
    if not style_texts:
        raise HTTPException(status_code=400, detail=f"未找到风格【{style_name}】或该风格库暂无语料")

    vectors = encode_texts_batched(engine.model_embed, style_texts)
    centroid = np.mean(vectors, axis=0)
    norm = np.linalg.norm(centroid)
    if norm == 0:
        raise HTTPException(status_code=400, detail="风格质心向量无效，请改用参考范文模式")
    return centroid / norm


class MemoryCreateReq(BaseModel):
    name: str = Field(..., min_length=1)


class MemoryDeleteReq(BaseModel):
    mem_id: str = Field(..., min_length=1)


class MemoryRenameReq(BaseModel):
    mem_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)


class ChapterSaveReq(BaseModel):
    mem_id: str = Field(..., min_length=1)
    title: str = ""
    content: str = Field(..., min_length=1)


class ChapterUpdateReq(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None


class ChapterImportReq(BaseModel):
    mem_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ChapterReorderReq(BaseModel):
    mem_id: str = Field(..., min_length=1)
    chapter_ids: List[int] = Field(default_factory=list)


class PolishHistoryReq(BaseModel):
    work_id: str = ""
    work_name: str = ""
    style: str = ""
    polish_mode: str = "normal"
    status: str = "success"
    total_paragraphs: int = 0
    success_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    usage: Dict[str, Any] = Field(default_factory=dict)
    paragraphs: List[Dict[str, Any]] = Field(default_factory=list)


class ItemUpdateRequest(BaseModel):
    style: str = Field(..., min_length=1)
    id: int = Field(..., ge=1)
    text: str = Field(..., min_length=1)


class StyleCardSaveRequest(BaseModel):
    style: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    source: str = "user"
    reason: str = ""


class StyleCardRegenerateRequest(BaseModel):
    style: str = Field(..., min_length=1)


class StyleCardResolveRequest(BaseModel):
    style: str = Field(..., min_length=1)
    conflict_id: str = ""
    choice: str = Field(..., min_length=1)
    resolve_all: bool = False


class AssistantChatRequest(BaseModel):
    session_id: str = "default"
    message: str = Field(..., min_length=1)
    history: List[Dict[str, str]] = Field(default_factory=list)
    context: Dict[str, Any] = Field(default_factory=dict)


class AssistantConfirmRequest(BaseModel):
    session_id: str = "default"
    action_id: str = ""
    approve: bool = True


class CommitRequest(BaseModel):
    style_name: str = Field(..., min_length=1)
    selected_texts: List[str] = Field(..., min_length=1)
    source_file: Optional[str] = None
    batch_id: Optional[str] = None
    added_by: Optional[str] = None


class LineDeleteRequest(BaseModel):
    style: str = Field(..., min_length=1)
    lines: List[int] = Field(..., min_length=1)


class StyleDeleteRequest(BaseModel):
    style: str = Field(..., min_length=1)


class StyleRenameRequest(BaseModel):
    old_name: str = Field(..., min_length=1)
    new_name: str = Field(..., min_length=1)


class StyleImportRequest(BaseModel):
    data: Dict[str, Any]
    style_name: Optional[str] = None


class ItemAddRequest(BaseModel):
    style_name: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    added_by: Optional[str] = None


class WorkMemoryUpdateReq(BaseModel):
    mem_id: str = Field(..., min_length=1)
    notes: Optional[str] = None
    manual_characters: Optional[List[str]] = None
    manual_places: Optional[List[str]] = None
    manual_relationships: Optional[List[str]] = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    filename = "demo.html" if demo.is_demo_mode() else "index.html"
    return FileResponse(WEB_DIR / filename)


@app.get("/robots.txt", include_in_schema=False)
def robots() -> Response:
    if demo.is_demo_mode():
        return Response("User-agent: *\nDisallow: /\n", media_type="text/plain")
    return Response("User-agent: *\nAllow: /\n", media_type="text/plain")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """健康检查与配置诊断：数据库、向量模型、DeepSeek Key、Worker 分别报告状态。"""
    demo_mode = demo.is_demo_mode()
    database_ok = False
    database_message = "连接正常"
    try:
        database_ok = bool(db_ping())
        if not database_ok:
            database_message = "数据库无响应"
    except Exception as error:  # noqa: BLE001 健康检查不能因单项异常整体失败
        database_message = f"连接失败：{str(error)[:160]}"

    model_ok = False
    model_message = "尚未加载"
    style_count = 0
    if database_ok:
        try:
            engine = get_engine()
            model_ok = getattr(engine, "model_embed", None) is not None
            model_message = "向量模型已就绪" if model_ok else "向量模型未加载"
            style_count = len(engine.get_all_styles())
        except Exception as error:  # noqa: BLE001
            model_message = f"加载失败：{str(error)[:160]}"
            try:
                style_count = len(db_get_styles())
            except Exception:
                style_count = 0
    else:
        model_ok = bool(_engine is not None and getattr(_engine, "model_embed", None) is not None)
        model_message = "数据库不可用，暂无法确认模型状态" if not model_ok else "向量模型已就绪（数据库异常）"

    worker_ok = False
    worker_message = "数据库不可用，暂无法检测 Worker"
    active_workers = 0
    if demo_mode:
        worker_ok = True
        worker_message = "演示模式不使用后台 Worker"
    elif database_ok:
        try:
            active_workers = runs_repo.count_active_workers(30)
            worker_ok = active_workers > 0
            worker_message = f"运行中（{active_workers} 个）" if worker_ok else "未检测到运行中的 Worker"
        except Exception as error:  # noqa: BLE001
            worker_message = f"检测失败：{str(error)[:160]}"

    llm_ok = bool(DEEPSEEK_API_KEY) and not demo_mode
    components = {
        "server": {"ok": True, "message": "服务运行中"},
        "database": {"ok": database_ok, "message": database_message},
        "model": {"ok": model_ok, "message": model_message},
        "llm": {
            "ok": True if demo_mode else llm_ok,
            "message": "演示模式：使用访客在页面填写的 Key" if demo_mode else ("已配置，可以润色" if llm_ok else "未配置，暂时不能润色"),
        },
        "worker": {"ok": worker_ok, "message": worker_message},
    }
    status = "ok" if (database_ok and model_ok) else "degraded"
    return {
        "status": status,
        "demo_mode": demo_mode,
        "api_key_configured": llm_ok,
        "style_count": style_count,
        "active_workers": active_workers,
        "components": components,
    }


@app.get("/api/diagnostics")
def diagnostics_endpoint(request: Request) -> Dict[str, Any]:
    """只读诊断：数据库、向量模型、Worker、磁盘、后台任务与最近错误（已脱敏）。"""
    engine = _engine
    if engine is None and not demo.is_demo_mode():
        try:
            engine = get_engine()
        except Exception:  # noqa: BLE001 模型加载失败也照常返回诊断结果
            engine = None
    report = collect_diagnostics(engine)
    report["request_id"] = getattr(request.state, "request_id", "")
    return report


@app.get("/api/memory/list")
def list_novel_memories() -> Dict[str, Any]:
    memories = get_engine().get_memory_list()
    return {"memories": memories, "total": len(memories)}


@app.get("/api/memory/export")
def export_novel_memory(mem_id: str = Query(..., min_length=1)) -> Dict[str, Any]:
    """按保存顺序导出整部作品的 TXT 文本。"""
    engine = get_engine()
    memory = next((item for item in engine.get_memory_list() if item.get("id") == mem_id), None)
    if not memory:
        raise HTTPException(status_code=404, detail=f"未找到作品：{mem_id}")
    work_name = str(memory.get("name") or "未命名作品").strip() or "未命名作品"
    chapters = db_list_memory_chapters_for_export(mem_id)
    parts = [f"《{work_name}》"]
    for chapter in chapters:
        title = str(chapter.get("title") or "未命名章节").strip()
        content = str(chapter.get("content") or "").strip()
        parts.append(f"{title}\n\n{content}")
    text = "\n\n\n".join(parts).strip() + "\n"
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", work_name).strip(" .") or "作品"
    return {
        "status": "ok",
        "mem_id": mem_id,
        "work_name": work_name,
        "chapter_count": len(chapters),
        "word_count": sum(int(chapter.get("word_count") or 0) for chapter in chapters),
        "filename": f"{safe_name}_全本.txt",
        "content": text,
    }


@app.post("/api/memory/create")
def create_novel_memory(request: MemoryCreateReq) -> Dict[str, Any]:
    engine = get_engine()
    with _memory_lock:
        try:
            memory = engine.create_memory(request.name)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    return {"status": "ok", "memory": memory}


@app.delete("/api/memory/delete")
def delete_novel_memory(request: MemoryDeleteReq) -> Dict[str, Any]:
    engine = get_engine()
    with _memory_lock:
        try:
            engine.delete_memory(request.mem_id)
        except ValueError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
    return {"status": "ok", "mem_id": request.mem_id}


@app.post("/api/memory/upload")
def upload_novel_memory(
    mem_id: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    engine = get_engine()
    ensure_memory(engine, mem_id)

    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="请上传 TXT 格式文件")

    raw_content = read_uploaded_text(file)
    if not raw_content.strip():
        raise HTTPException(status_code=400, detail="上传文件为空")

    chunks, dropped_chunks = cap_chunks(split_memory_text(raw_content))
    if not chunks:
        raise HTTPException(status_code=400, detail="未从文件中提取到有效记忆片段")

    with _memory_lock:
        added = engine.add_novel_memory(mem_id, chunks)

    message = f"记忆库追加完成，已写入 {added} 个记忆片段"
    if dropped_chunks:
        message += f"（超出 {MAX_CHUNKS} 条上限，已丢弃 {dropped_chunks} 条）"

    return {
        "status": "ok",
        "mem_id": mem_id,
        "chunks": added,
        "dropped_chunks": dropped_chunks,
        "message": message,
    }


@app.post("/api/memory/rename")
def rename_novel_memory(request: MemoryRenameReq) -> Dict[str, Any]:
    engine = get_engine()
    with _memory_lock:
        ensure_memory(engine, request.mem_id)
        renamed = db_rename_memory(request.mem_id, request.name)
    return {"status": "ok", "renamed": bool(renamed), "mem_id": request.mem_id, "name": request.name.strip()}


@app.get("/api/memory/chapters")
def list_novel_chapters(mem_id: str = Query(..., min_length=1)) -> Dict[str, Any]:
    engine = get_engine()
    ensure_memory(engine, mem_id)
    chapters = db_list_memory_chapters(mem_id)
    return {"mem_id": mem_id, "total": len(chapters), "chapters": chapters}


@app.post("/api/memory/chapters/import")
def import_novel_chapters(request: ChapterImportReq) -> Dict[str, Any]:
    """把已写正文按章节标题切分后保存为已保存章节，同时写入前文记忆。"""
    engine = get_engine()
    mem_id = request.mem_id.strip()
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="上传的正文为空")
    ensure_memory(engine, mem_id)
    chapters = split_text_into_chapters(text)
    if not chapters:
        raise HTTPException(status_code=400, detail="没有识别到可保存的章节内容")

    created: List[Dict[str, Any]] = []
    total_chunks = 0
    dropped_total = 0
    with _memory_lock:
        for item in chapters:
            content = item["content"].strip()
            if not content:
                continue
            chapter = db_create_memory_chapter(mem_id, item["title"], content)
            chunks, dropped_chunks = cap_chunks(split_memory_text(content))
            added = engine.add_novel_memory(mem_id, chunks, chapter_id=chapter["id"]) if chunks else 0
            total_chunks += added
            dropped_total += dropped_chunks
            created.append(chapter)

    if not created:
        raise HTTPException(status_code=400, detail="没有识别到可保存的章节内容")
    message = f"已按章节保存 {len(created)} 章，并写入 {total_chunks} 条前文记忆"
    if dropped_total:
        message += f"（超出 {MAX_CHUNKS} 条上限，已丢弃 {dropped_total} 条）"
    refresh_work_memory_safely(engine, mem_id)
    return {
        "status": "ok",
        "chapters": created,
        "count": len(created),
        "chunks": total_chunks,
        "dropped_chunks": dropped_total,
        "message": message,
    }


@app.get("/api/memory/chapters/{chapter_id}")
def get_novel_chapter(chapter_id: int) -> Dict[str, Any]:
    chapter = db_get_memory_chapter(chapter_id)
    if not chapter:
        raise HTTPException(status_code=404, detail="未找到该章节")
    return {"chapter": chapter}


@app.post("/api/memory/chapters/save")
def save_novel_chapter(request: ChapterSaveReq) -> Dict[str, Any]:
    """把确认后的润色稿保存为作品最新章节，同时写入记忆库供下一章参考。"""
    engine = get_engine()
    mem_id = request.mem_id.strip()
    content = request.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="章节内容不能为空")
    ensure_memory(engine, mem_id)

    with _memory_lock:
        chapter = db_create_memory_chapter(mem_id, request.title, content)
        chunks, dropped_chunks = cap_chunks(split_memory_text(content))
        added = engine.add_novel_memory(mem_id, chunks, chapter_id=chapter["id"]) if chunks else 0

    refresh_work_memory_safely(engine, mem_id)
    return {
        "status": "ok",
        "chapter": chapter,
        "chunks": added,
        "dropped_chunks": dropped_chunks,
        "message": f"已保存到作品最新章节《{chapter['title']}》",
    }


@app.put("/api/memory/chapters/{chapter_id}")
def update_novel_chapter(chapter_id: int, request: ChapterUpdateReq) -> Dict[str, Any]:
    """编辑已保存章节的正文或标题；正文变化时同步重建该章节的前文记忆。"""
    existing = db_get_memory_chapter(chapter_id)
    if not existing:
        raise HTTPException(status_code=404, detail="未找到该章节")
    new_title = existing["title"] if request.title is None else request.title.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="章节标题不能为空")
    new_content = existing["content"] if request.content is None else request.content.strip()
    if not new_content:
        raise HTTPException(status_code=400, detail="章节内容不能为空")

    engine = get_engine()
    content_changed = new_content != existing["content"]
    added = 0
    dropped_chunks = 0
    with _memory_lock:
        updated = db_update_memory_chapter(chapter_id, new_title, new_content)
        if not updated:
            raise HTTPException(status_code=404, detail="未找到该章节")
        if content_changed:
            db_delete_memory_items_by_chapter(chapter_id)
            chunks, dropped_chunks = cap_chunks(split_memory_text(new_content))
            if chunks:
                added = engine.add_novel_memory(existing["mem_id"], chunks, chapter_id=chapter_id)
            else:
                db_refresh_memory_library_stats(existing["mem_id"])

    refresh_work_memory_safely(engine, existing["mem_id"])
    return {
        "status": "ok",
        "chapter": updated,
        "chunks": added,
        "dropped_chunks": dropped_chunks,
        "message": f"章节《{updated['title']}》已更新",
    }


@app.delete("/api/memory/chapters/{chapter_id}")
def delete_novel_chapter(chapter_id: int) -> Dict[str, Any]:
    existing = db_get_memory_chapter(chapter_id)
    deleted = db_delete_memory_chapter(chapter_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="未找到该章节")
    if existing:
        refresh_work_memory_safely(get_engine(), existing.get("mem_id"))
    return {"status": "ok", "chapter_id": chapter_id}


@app.post("/api/memory/chapters/reorder")
def reorder_novel_chapters(request: ChapterReorderReq) -> Dict[str, Any]:
    """按页面调整后的顺序保存章节，整本导出也会使用这个顺序。"""
    engine = get_engine()
    ensure_memory(engine, request.mem_id)
    chapters = db_reorder_memory_chapters(request.mem_id, request.chapter_ids)
    refresh_work_memory_safely(engine, request.mem_id)
    return {"status": "ok", "mem_id": request.mem_id, "chapters": chapters}


@app.get("/api/memory/profile")
def get_work_memory_profile(
    mem_id: str = Query(..., min_length=1),
    refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    """查看作品结构化记忆：人物、地点、关系、时间线、章节摘要与作者补充设定。"""
    engine = get_engine()
    ensure_memory(engine, mem_id)
    if refresh:
        refresh_work_memory_safely(engine, mem_id)
    profile = engine.get_work_memory(mem_id, refresh_if_missing=True)
    if profile is None:
        profile = db_get_work_memory_profile(mem_id) or {}
    return {"status": "ok", "mem_id": mem_id, "profile": profile}


@app.put("/api/memory/profile")
def update_work_memory_profile(request: WorkMemoryUpdateReq) -> Dict[str, Any]:
    """保存作者对作品记忆的补充/修正，并重新合并到自动抽取结果中。"""
    engine = get_engine()
    ensure_memory(engine, request.mem_id)
    existing = db_get_work_memory_profile(request.mem_id) or {}
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    manual = merge_manual_fields(existing, payload)
    chapters = db_list_memory_chapters_for_export(request.mem_id)
    profile = build_profile(chapters, manual=manual)
    saved = db_save_work_memory_profile(request.mem_id, profile)
    return {"status": "ok", "mem_id": request.mem_id, "profile": saved, "message": "作品记忆已更新"}


@app.get("/api/history")
def list_polish_history(work_id: Optional[str] = Query(default=None), limit: int = Query(default=30, ge=1, le=100)) -> Dict[str, Any]:
    """最近润色历史列表（只返回摘要，不返回整章正文）。"""
    items = db_list_polish_history(work_id=work_id, limit=limit)
    return {"status": "ok", "total": len(items), "items": items}


@app.post("/api/history")
def create_polish_history(request: PolishHistoryReq) -> Dict[str, Any]:
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    row = db_save_polish_history(payload)
    return {"status": "ok", "item": row}


@app.get("/api/history/{history_id}")
def get_polish_history(history_id: int) -> Dict[str, Any]:
    row = db_get_polish_history(history_id)
    if not row:
        raise HTTPException(status_code=404, detail="历史记录不存在或已删除")
    return {"status": "ok", "item": row}


@app.put("/api/history/{history_id}")
def update_polish_history(history_id: int, request: PolishHistoryReq) -> Dict[str, Any]:
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    row = db_update_polish_history(history_id, payload)
    if not row:
        raise HTTPException(status_code=404, detail="历史记录不存在或已删除")
    return {"status": "ok", "item": row}


@app.delete("/api/history/{history_id}")
def remove_polish_history(history_id: int) -> Dict[str, Any]:
    if not db_delete_polish_history(history_id):
        raise HTTPException(status_code=404, detail="历史记录不存在或已删除")
    return {"status": "ok", "deleted": history_id}


@app.get("/api/styles")
def list_styles() -> Dict[str, List[str]]:
    hidden = db_get_hidden_styles()
    return {"styles": [style for style in get_engine().get_all_styles() if style not in hidden]}


@app.post("/api/train_classifier")
def train_classifier_endpoint() -> Dict[str, Any]:
    """Web 端重训：直接训练多视角 Stacking 集成模型并热加载，避免降级为单视角模型。"""
    engine = get_engine()
    with _train_lock:
        try:
            from train_ensemble import train_ensemble as run_ensemble_training

            result = run_ensemble_training(model_embed=engine.model_embed)
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"训练失败：{error}") from error
        engine.reload_classifier()
    return {"status": "ok", "classifier_kind": engine.classifier_kind, **result}


@app.get("/api/observability/usage")
def observability_usage(task_type: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    """LLM 调用观测汇总：请求数、成功/失败、Token、估算成本、延迟、重试率。"""
    try:
        summary = db_summarize_llm_usage(task_type)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"观测数据查询失败：{error}") from error
    return {"status": "ok", **summary}


def _daily_token_snapshot() -> Dict[str, Any]:
    today = db_summarize_llm_usage_today()
    daily_cap = int(AGENT_DAILY_TOKEN_CAP or 0)
    chapter_cap = int(AGENT_CHAPTER_TOKEN_CAP or 0)
    remaining = None if daily_cap <= 0 else max(0, daily_cap - int(today.get("total_tokens") or 0))
    return {
        "today": today,
        "daily_cap": daily_cap,
        "remaining": remaining,
        "chapter_cap": chapter_cap,
        "estimated_tokens_per_paragraph": 5000,
    }


@app.get("/api/usage/summary")
def usage_summary() -> Dict[str, Any]:
    """页面设置页使用：今日 Token 用量与额度（只显示 Token，不算金额）。"""
    try:
        return {"status": "ok", **_daily_token_snapshot()}
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"用量查询失败：{error}") from error


@app.get("/api/usage/chapter-check")
def usage_chapter_check(paragraphs: int = Query(default=1, ge=1, le=500)) -> Dict[str, Any]:
    """整章开始前估算 Token 并检查每日/单章额度，返回大白话说明。"""
    try:
        snapshot = _daily_token_snapshot()
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"用量查询失败：{error}") from error
    estimated = int(paragraphs) * int(snapshot["estimated_tokens_per_paragraph"])
    today = snapshot["today"]
    reasons: List[str] = []
    chapter_cap = int(snapshot["chapter_cap"] or 0)
    daily_cap = int(snapshot["daily_cap"] or 0)
    if chapter_cap > 0 and estimated > chapter_cap:
        reasons.append(
            f"这一章有 {paragraphs} 段，按每段约 {snapshot['estimated_tokens_per_paragraph']} Token 估算需要 {estimated} Token，"
            f"超过单章上限 {chapter_cap} Token。可以先把部分段落设为「本段不改」分批润色，或在 .env 调整 AGENT_CHAPTER_TOKEN_CAP。"
        )
    if daily_cap > 0 and int(today.get("total_tokens") or 0) + estimated > daily_cap:
        reasons.append(
            f"今日已用 {int(today.get('total_tokens') or 0)} Token，加上这一章预计 {estimated} Token 会超过每日上限 {daily_cap} Token。"
            "可以在 .env 调整 AGENT_DAILY_TOKEN_CAP，或明天再润色。"
        )
    message = "；".join(reasons) if reasons else (
        f"额度检查通过：预计 {paragraphs} 段，约 {estimated} Token"
    )
    return {
        "status": "ok",
        "ok": not reasons,
        "paragraphs": int(paragraphs),
        "estimated_tokens": estimated,
        "reasons": reasons,
        "message": message,
        **snapshot,
    }


@app.post("/api/library/screen")
def screen_candidates(
    file: UploadFile = File(...),
    style_name: str = Form(...),
    reference_text: str = Form(""),
    threshold: float = Form(0.65),
    min_length: int = Form(100),
    top_n: int = Form(200),
) -> Dict[str, Any]:
    style_name = style_name.strip()
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="请上传 TXT 格式文件")
    if not style_name:
        raise HTTPException(status_code=400, detail="请填写或选择风格名称")
    if not 0 < threshold < 1:
        raise HTTPException(status_code=400, detail="相似度阈值应在 0 到 1 之间")
    if min_length < 1 or top_n < 1:
        raise HTTPException(status_code=400, detail="最小长度和显示条数必须为正整数")

    raw_content = read_uploaded_text(file)
    if not raw_content.strip():
        raise HTTPException(status_code=400, detail="上传文件为空")

    cleaned_text, quality_report = clean_uploaded_text(raw_content)
    if not quality_report["quality_passed"]:
        raise HTTPException(status_code=400, detail={"message": "ETL 清洗后没有有效中文语料", "report": quality_report})

    engine = get_engine()
    chunks, dropped_chunks = cap_chunks(split_text_for_lib(cleaned_text))
    if not chunks:
        raise HTTPException(status_code=400, detail={"message": "未从清洗后文本中提取到有效片段", "report": quality_report})

    ref_vec = build_reference_vector(engine, style_name, reference_text)
    chunk_vecs = encode_texts_batched(engine.model_embed, chunks)
    similarities = np.dot(chunk_vecs, ref_vec)

    candidates = [
        {"text": text, "score": round(float(score), 4)}
        for text, score in zip(chunks, similarities)
        if float(score) > threshold and len(text) > min_length
    ]
    candidates.sort(key=lambda item: item["score"], reverse=True)

    return {
        "total": len(candidates),
        "candidates": candidates[:top_n],
        "quality_report": quality_report,
        "source_file": file.filename,
        "batch_id": uuid4().hex[:12],
        "dropped_chunks": dropped_chunks,
    }


@app.post("/api/library/agent-screen")
def start_agent_library_screen(
    file: UploadFile = File(...),
    style_name: str = Form(...),
    requirement: str = Form(...),
    target_count: int = Form(100),
) -> Dict[str, Any]:
    """按自然语言需求启动风格库智能筛选，返回任务 ID 供前端轮询进度。"""
    style_name = style_name.strip()
    requirement = requirement.strip()
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="请上传 TXT 格式文件")
    if not style_name:
        raise HTTPException(status_code=400, detail="请填写或选择风格名称")
    if not requirement:
        raise HTTPException(status_code=400, detail="请用一句话说明想要什么样的文段")
    if target_count < 1 or target_count > 300:
        raise HTTPException(status_code=400, detail="目标条数应在 1 到 300 之间")

    raw_content = read_uploaded_text(file)
    if not raw_content.strip():
        raise HTTPException(status_code=400, detail="上传文件为空")

    job_id = start_agent_screen(
        engine=get_engine(),
        raw_text=raw_content,
        style_name=style_name,
        requirement=requirement,
        target_count=target_count,
        source_file=file.filename or "web_upload",
    )
    return {"status": "ok", "job_id": job_id}


@app.get("/api/library/agent-screen/{job_id}")
def get_agent_library_screen(job_id: str) -> Dict[str, Any]:
    job = get_agent_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="筛选任务不存在或已过期")
    return job


@app.post("/api/library/full-import")
def start_library_full_import(file: UploadFile = File(...), style_name: str = Form(...)) -> Dict[str, Any]:
    """面向普通用户的整本小说上传：后台清洗、切分、分批编码入库，返回任务编号供轮询。"""
    from novel_import import MAX_FULL_IMPORT_BYTES, start_full_import_job

    style_name = style_name.strip()
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="请上传 TXT 格式文件")
    if not style_name:
        raise HTTPException(status_code=400, detail="请填写或选择风格名称")
    if len(style_name) > 40:
        raise HTTPException(status_code=400, detail="风格名称请控制在 40 字以内")
    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(raw_bytes) > MAX_FULL_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="文件过大，整本导入上限为 50MB，请先拆分文件")
    job_id = start_full_import_job(
        get_engine(),
        raw_bytes,
        file.filename or "整本导入.txt",
        style_name,
        on_finished=clear_portrait_cache,
    )
    return {"status": "ok", "job_id": job_id}


@app.get("/api/library/full-import/{job_id}")
def get_library_full_import(job_id: str) -> Dict[str, Any]:
    from novel_import import get_full_import_job

    job = get_full_import_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="整本导入任务不存在或已过期")
    return job


@app.post("/api/library/commit")
def commit_candidates(request: CommitRequest) -> Dict[str, Any]:
    style_name = request.style_name.strip()
    # 入库前统一修一遍编码残渣（全角句点、反引号、行首落单引号）。
    # 预览页已经清过一次，这里再兜一遍，防止绕过预览直接提交的调用把脏字写进库。
    selected_texts = []
    repaired = 0
    for text in request.selected_texts:
        text = str(text or "").strip()
        if not text:
            continue
        text, fixes = repair_excerpt(text)
        if any(fixes.values()):
            repaired += 1
        selected_texts.append(text)
    if not style_name:
        raise HTTPException(status_code=400, detail="请填写或选择风格名称")
    if not selected_texts:
        raise HTTPException(status_code=400, detail="没有可入库的片段")

    engine = get_engine()
    upload_time = datetime.now().astimezone().isoformat(timespec="seconds")
    source_file = (request.source_file or "web_upload").strip()
    source_tag = derive_source_tag(source_file)
    batch_id = (request.batch_id or uuid4().hex[:12]).strip()
    added_by = (request.added_by or "web_user").strip()

    had_card = db_get_style_card(style_name)
    with _library_lock:
        unique_texts, skipped = filter_duplicate_texts(style_name, selected_texts)
        added = 0
        if unique_texts:
            embeddings = encode_texts_batched(
                engine.model_embed,
                unique_texts,
                batch_size=50,
                normalize_embeddings=True,
            )
            added = db_add_records([
                {
                    "style_tag": style_name,
                    "excerpt": text,
                    "source": source_tag,
                    "embedding": embeddings[index],
                    "manual_review": "accepted",
                    "upload_time": upload_time,
                    "source_file": source_file,
                    "batch_id": batch_id,
                    "added_by": added_by,
                }
                for index, text in enumerate(unique_texts)
            ])
        clear_portrait_cache()
        engine.invalidate_caches()
        total = db_count_records()
        styles = engine.get_all_styles()

    card_message = ""
    if not had_card or not str(had_card.get("content") or "").strip():
        try:
            card_result = engine.regenerate_style_card(style_name)
            if card_result.get("status") == "error":
                card_message = f"；风格卡暂未生成（{card_result.get('message')}）"
            else:
                card_message = "；已自动生成风格卡"
        except Exception as error:  # noqa: BLE001 生成失败不影响入库
            print(f"[style_card] 入库后生成风格卡失败：{error}")
            card_message = "；风格卡暂未生成，可稍后在风格详情页重试"

    return {
        "total": total,
        "styles": styles,
        "added": added,
        "skipped": skipped,
        "repaired": repaired,
        "message": f"成功入库 {added} 条，跳过 {skipped} 条重复数据"
                   + (f"；顺手修掉 {repaired} 条编码残渣" if repaired else "")
                   + card_message,
    }


@app.get("/api/library/overview")
def library_overview() -> Dict[str, Any]:
    engine = get_engine()
    records = engine.get_library_records()
    counter = Counter(record.get('style_tag', '未分类') for record in records)
    hidden = db_get_hidden_styles()
    styles = [
        {"name": name, "count": count, "hidden": name in hidden}
        for name, count in sorted(counter.items())
    ]
    return {
        "total": len(records),
        "styles": styles,
        "hidden_count": sum(1 for item in styles if item["hidden"]),
    }


@app.get("/api/library/styles/export")
def export_library_style(style: str = Query(..., min_length=1)) -> Dict[str, Any]:
    """导出一个风格的全部文段和文风卡为 JSON。"""
    engine = get_engine()
    ensure_style(engine, style)
    records = []
    for record in db_list_records(style):
        records.append({
            "excerpt": record.get("excerpt", ""),
            "source": record.get("source", "custom_upload"),
            "source_file": record.get("source_file", ""),
            "manual_review": record.get("manual_review", ""),
            "upload_time": record.get("upload_time", ""),
            "added_by": record.get("added_by", ""),
        })
    card = db_get_style_card(style)
    card_payload = None
    if card:
        updated_at = card.get("updated_at")
        card_payload = {
            "content": card.get("content", ""),
            "source_hash": card.get("source_hash", ""),
            "updated_at": updated_at.isoformat() if hasattr(updated_at, "isoformat") else updated_at,
        }
    return {
        "format": "novel-polisher-style-v1",
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "style": style,
        "record_count": len(records),
        "records": records,
        "style_card": card_payload,
    }


@app.post("/api/library/styles/import")
def import_library_style(request: StyleImportRequest) -> Dict[str, Any]:
    """从风格 JSON 恢复文段和文风卡；重复文段自动跳过。"""
    data = request.data if isinstance(request.data, dict) else {}
    style_name = str(request.style_name or data.get("style") or "").strip()
    if not style_name:
        raise HTTPException(status_code=400, detail="JSON 里缺少风格名称（style）")
    raw_records = data.get("records") or []
    if not isinstance(raw_records, list):
        raise HTTPException(status_code=400, detail="JSON 里的 records 必须是列表")

    texts: List[str] = []
    for item in raw_records:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = str(item.get("excerpt") or item.get("text") or "")
        else:
            continue
        text = str(text or "").strip()
        if not text:
            continue
        repaired, _fixes = repair_excerpt(text)
        repaired = repaired.strip()
        if repaired:
            texts.append(repaired)
    if not texts:
        raise HTTPException(status_code=400, detail="JSON 里没有可导入的文段")

    engine = get_engine()
    upload_time = datetime.now().astimezone().isoformat(timespec="seconds")
    batch_id = f"import-{uuid4().hex[:10]}"
    with _library_lock:
        unique_texts, skipped = filter_duplicate_texts(style_name, texts)
        added = 0
        if unique_texts:
            embeddings = encode_texts_batched(
                engine.model_embed,
                unique_texts,
                batch_size=50,
                normalize_embeddings=True,
            )
            added = db_add_records([
                {
                    "style_tag": style_name,
                    "excerpt": text,
                    "source": "style_import",
                    "embedding": embeddings[index],
                    "manual_review": "accepted",
                    "upload_time": upload_time,
                    "source_file": "style_export.json",
                    "batch_id": batch_id,
                    "added_by": "import",
                }
                for index, text in enumerate(unique_texts)
            ])
        card_data = data.get("style_card") or {}
        card_content = str(card_data.get("content") or "").strip() if isinstance(card_data, dict) else ""
        existing_card = db_get_style_card(style_name)
        card_restored = False
        if card_content and not (existing_card and str(existing_card.get("content") or "").strip()):
            source_hash = str(card_data.get("source_hash") or "") or hashlib.md5(
                "\n".join(unique_texts or texts).encode("utf-8")
            ).hexdigest()
            db_save_style_card(style_name, card_content, source_hash)
            card_restored = True
        clear_portrait_cache()
        engine.invalidate_caches()
        if style_name in db_get_hidden_styles():
            db_set_style_hidden(style_name, False)
        total = db_count_records()
        styles = engine.get_all_styles()

    message = f"已导入风格「{style_name}」：新增 {added} 条文段，跳过 {skipped} 条重复"
    if card_restored:
        message += "；已恢复文风卡"
    return {
        "status": "ok",
        "style": style_name,
        "added": added,
        "skipped": skipped,
        "card_restored": card_restored,
        "total": total,
        "styles": styles,
        "message": message,
    }


class StyleVisibilityRequest(BaseModel):
    style: str = Field(..., min_length=1)
    hidden: bool = True


@app.post("/api/library/styles/hidden")
def set_library_style_hidden(request: StyleVisibilityRequest) -> Dict[str, Any]:
    """停用/恢复风格库显示：只做隐藏，不删除任何文段与风格卡。"""
    style = request.style.strip()
    if style not in get_engine().get_all_styles():
        raise HTTPException(status_code=404, detail=f"未找到风格库：{style}")
    db_set_style_hidden(style, bool(request.hidden))
    return {"status": "ok", "style": style, "hidden": bool(request.hidden)}


@app.get("/api/library/items")
def library_items(
    style: str = Query(..., min_length=1),
    batch_id: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
    source_file: Optional[str] = Query(None),
    sort: str = Query("default"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    """文段列表：支持关键词搜索、按来源/批次筛选、排序和统计。"""
    engine = get_engine()
    ensure_style(engine, style)

    all_records = db_list_records(style, limit=10000, offset=0)
    source_counter: Counter = Counter()
    batch_counter: Counter = Counter()
    total_chars = 0
    for record in all_records:
        source_name = str(record.get("source_file") or record.get("source") or "未知来源")
        source_counter[source_name] += 1
        batch = str(record.get("batch_id") or "")
        if batch:
            batch_counter[batch] += 1
        total_chars += len(str(record.get("excerpt") or ""))
    stats = {
        "total": len(all_records),
        "avg_length": round(total_chars / len(all_records), 1) if all_records else 0,
        "sources": [{"name": name, "count": count} for name, count in source_counter.most_common(30)],
        "batches": [{"id": name, "count": count} for name, count in batch_counter.most_common(30)],
    }

    keyword = str(q or "").strip().lower()
    source_filter = str(source_file or "").strip()
    filtered = []
    for record in all_records:
        if batch_id and str(record.get("batch_id") or "") != str(batch_id):
            continue
        if source_filter:
            record_source = str(record.get("source_file") or record.get("source") or "")
            if record_source != source_filter:
                continue
        if keyword and keyword not in str(record.get("excerpt") or "").lower():
            continue
        filtered.append(record)

    if sort == "oldest":
        filtered.sort(key=lambda item: int(item.get("id") or 0))
    elif sort == "length_desc":
        filtered.sort(key=lambda item: len(str(item.get("excerpt") or "")), reverse=True)
    elif sort == "length_asc":
        filtered.sort(key=lambda item: len(str(item.get("excerpt") or "")))
    elif sort == "newest":
        filtered.sort(key=lambda item: (str(item.get("upload_time") or ""), int(item.get("id") or 0)), reverse=True)
    else:
        filtered.sort(key=lambda item: int(item.get("id") or 0), reverse=True)

    total = len(filtered)
    page = filtered[offset:offset + limit]
    items = []
    for record in page:
        record_id = int(record.get('id', 0))
        items.append({
            "line": record_id,
            "id": record_id,
            "style_tag": record.get('style_tag'),
            "excerpt": record.get('excerpt', ''),
            "source": record.get('source', 'unknown'),
            "manual_review": record.get('manual_review', ''),
            "upload_time": record.get('upload_time', ''),
            "source_file": record.get('source_file', ''),
            "batch_id": record.get('batch_id', ''),
            "added_by": record.get('added_by', ''),
        })

    return {
        "style": style,
        "batch_id": batch_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": items,
        "stats": stats,
    }


@app.get("/api/library/style-portrait")
@app.get("/api/library/word-frequency", include_in_schema=False)
def library_style_portrait(
    style: str = Query(..., min_length=1),
    top_n: int = Query(30, ge=10, le=50),
) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, style)

    cache_key = (style, top_n)
    with _portrait_lock:
        cached = _portrait_cache.get(cache_key)
    if cached:
        return cached

    texts = [
        record.get('excerpt', '')
        for record in engine.get_library_records()
        if record.get('style_tag') == style
    ]
    portrait = extract_style_portrait(
        texts,
        style_name=style,
        llm_summarize=lambda prompt: summarize_safely(
            engine,
            prompt,
            task_type="portrait",
            trace_id=uuid4().hex[:12],
            metadata={
                "retrieval_mode": "none",
                "top_k": 0,
                "rrf_k": 0,
                "style": style,
                "top_n": top_n,
                "total_texts": len(texts),
                "hyde": False,
                "parent_document": False,
                "compression": False,
                "prototype_rerank": False,
            },
        ),
        top_n=top_n,
    )
    portrait["total_texts"] = len(texts)

    with _portrait_lock:
        _portrait_cache[cache_key] = portrait
    return portrait


@app.post("/api/library/items/delete")
def delete_library_items(request: LineDeleteRequest) -> Dict[str, Any]:
    engine = get_engine()
    with _library_lock:
        records = read_library_records()
        total_before = len(records)
        remove_ids = {
            int(value)
            for value in request.lines
            if str(value).isdigit()
        }
        matched_ids = [
            int(record["id"])
            for record in records
            if int(record.get("id", 0)) in remove_ids
            and record.get("style_tag") == request.style
        ]

        if not matched_ids:
            return {
                "deleted": 0,
                "total": total_before,
                "styles": engine.get_all_styles(),
            }
        if len(matched_ids) >= total_before:
            raise HTTPException(status_code=400, detail="不能删除全部语料，至少需要保留一条")

        deleted = db_delete_records_by_ids(matched_ids)
        clear_portrait_cache()
        engine.invalidate_caches()
        total = db_count_records()
        styles = engine.get_all_styles()

    return {"deleted": deleted, "total": total, "styles": styles}


@app.get("/api/library/style-card")
def get_style_card_api(style: str = Query(..., min_length=1)) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, style)
    return engine.style_card_state(style)


@app.post("/api/library/style-card/save")
def save_style_card_api(request: StyleCardSaveRequest) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, request.style)
    try:
        return engine.save_style_card(
            request.style,
            request.content,
            source=(request.source or "user").strip() or "user",
            reason=(request.reason or "").strip(),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/library/style-card/regenerate")
def regenerate_style_card_api(request: StyleCardRegenerateRequest) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, request.style)
    result = engine.regenerate_style_card(request.style)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message") or "生成风格卡失败")
    state = engine.style_card_state(request.style)
    state.update({
        "status": result.get("status"),
        "message": result.get("message") or "",
        "conflicts": result.get("conflicts") or [],
    })
    return state


@app.post("/api/library/style-card/resolve")
def resolve_style_card_conflict_api(request: StyleCardResolveRequest) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, request.style)
    choice = request.choice.strip().lower()
    if choice not in ("new", "mine", "both"):
        raise HTTPException(status_code=400, detail="choice 只能是 new、mine 或 both")
    try:
        if request.resolve_all:
            pending = style_card_store.pending_conflicts(request.style)
            if not pending:
                raise HTTPException(status_code=404, detail="没有待确认的风格卡冲突")
            for conflict in list(pending):
                engine.resolve_style_card_conflict(request.style, conflict["conflict_id"], choice)
        else:
            if not request.conflict_id.strip():
                raise HTTPException(status_code=400, detail="缺少 conflict_id")
            engine.resolve_style_card_conflict(request.style, request.conflict_id.strip(), choice)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    state = engine.style_card_state(request.style)
    state["status"] = "ok"
    return state


@app.post("/api/assistant/chat")
def assistant_chat(request: AssistantChatRequest) -> Dict[str, Any]:
    engine = get_engine()
    if not getattr(engine, "api_key", None):
        raise HTTPException(status_code=400, detail="未配置大模型密钥，助手暂不可用")
    from agent import assistant

    try:
        return assistant.chat(
            engine,
            request.session_id,
            request.message,
            request.history,
            request.context,
        )
    except DeepSeekError as error:
        raise HTTPException(status_code=502, detail=f"助手调用失败：{error}") from error


@app.post("/api/assistant/confirm")
def assistant_confirm(request: AssistantConfirmRequest) -> Dict[str, Any]:
    engine = get_engine()
    from agent import assistant

    return assistant.confirm(
        engine,
        request.session_id,
        request.action_id,
        bool(request.approve),
    )


@app.get("/api/assistant/jobs/{job_id}")
def assistant_polish_job(job_id: str) -> Dict[str, Any]:
    """查看创作助手发起的润色任务完整结果，用于回填当前作品结果页。"""
    from agent import assistant

    job = assistant.get_public_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="助手润色任务不存在或已过期")
    return {"status": "ok", "job": job}


@app.post("/api/library/styles/delete")
def delete_library_style(request: StyleDeleteRequest) -> Dict[str, Any]:
    engine = get_engine()
    with _library_lock:
        total_before = db_count_records()
        deleted = db_delete_style(request.style)

        if deleted == 0:
            raise HTTPException(status_code=404, detail=f"未找到风格库【{request.style}】")
        if deleted >= total_before:
            raise HTTPException(status_code=400, detail="不能删除最后一个风格库，至少需要保留一条语料")

        clear_portrait_cache()
        db_delete_style_card(request.style)
        style_card_store.delete_style_record(request.style)
        engine.invalidate_caches()
        total = db_count_records()
        styles = engine.get_all_styles()

    return {"deleted": deleted, "total": total, "styles": styles}


@app.post("/api/library/styles/rename")
def rename_library_style(request: StyleRenameRequest) -> Dict[str, Any]:
    engine = get_engine()
    old_name = request.old_name.strip()
    new_name = request.new_name.strip()
    if not old_name or not new_name or old_name == new_name:
        raise HTTPException(status_code=400, detail="新旧风格名称必须有效且不同")

    with _library_lock:
        renamed = db_rename_style(old_name, new_name)
        if renamed == 0:
            raise HTTPException(status_code=404, detail=f"未找到风格库【{old_name}】")
        db_rename_style_card(old_name, new_name)
        style_card_store.rename_style_record(old_name, new_name)
        clear_portrait_cache()
        engine.invalidate_caches()
        styles = engine.get_all_styles()

    return {"renamed": renamed, "styles": styles}


@app.post("/api/library/items/add")
def add_library_item(request: ItemAddRequest) -> Dict[str, Any]:
    style_name = request.style_name.strip()
    text = request.text.strip()
    if not style_name or not text:
        raise HTTPException(status_code=400, detail="请选择风格并填写文段内容")

    engine = get_engine()
    ensure_style(engine, style_name)

    upload_time = datetime.now().astimezone().isoformat(timespec="seconds")
    batch_id = f"manual_{uuid4().hex[:10]}"
    added_by = (request.added_by or "web_user").strip()

    with _library_lock:
        unique_texts, skipped = filter_duplicate_texts(style_name, [text])
        added = 0
        if unique_texts:
            embedding = encode_texts_batched(
                engine.model_embed,
                unique_texts,
                batch_size=1,
                normalize_embeddings=True,
            )[0]
            added = db_add_records([{
                "style_tag": style_name,
                "excerpt": unique_texts[0],
                "source": "manual_add",
                "embedding": embedding,
                "manual_review": "accepted",
                "upload_time": upload_time,
                "source_file": "manual_input",
                "batch_id": batch_id,
                "added_by": added_by,
            }])
        clear_portrait_cache()
        engine.invalidate_caches()
        total = db_count_records()
        styles = engine.get_all_styles()

    return {
        "total": total,
        "styles": styles,
        "added": added,
        "skipped": skipped,
        "message": f"成功入库 {added} 条，跳过 {skipped} 条重复数据",
    }


@app.post("/api/library/items/update")
def update_library_item(request: ItemUpdateRequest) -> Dict[str, Any]:
    style_name = request.style.strip()
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="文段内容不能为空")
    engine = get_engine()
    ensure_style(engine, style_name)

    with _library_lock:
        embedding = encode_texts_batched(
            engine.model_embed,
            [text],
            batch_size=1,
            normalize_embeddings=True,
        )[0]
        updated = db_update_record_excerpt(request.id, style_name, text, embedding)
        if updated == 0:
            raise HTTPException(status_code=404, detail="未找到要修改的文段")
        clear_portrait_cache()
        engine.invalidate_caches()

    return {"status": "ok", "updated": updated, "id": request.id, "text": text}
