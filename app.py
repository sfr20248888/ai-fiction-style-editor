import hashlib
import json
import os
import re
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from database import (
    add_records as db_add_records,
    count_records as db_count_records,
    delete_records_by_ids as db_delete_records_by_ids,
    delete_style as db_delete_style,
    get_all_records as db_get_all_records,
    list_records as db_list_records,
    rename_style as db_rename_style,
    summarize_llm_usage as db_summarize_llm_usage,
)
from engine import DeepSeekError, PolishingEngine
from library_manager import (
    clean_uploaded_text,
    encode_texts_batched,
    extract_style_portrait,
    repair_excerpt,
    split_memory_text,
    split_text_for_lib,
)
from train_ensemble import train_ensemble as run_ensemble_training
from api.runs import build_router as build_agent_router
from api.chapter import build_router as build_chapter_agent_router

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

load_dotenv(BASE_DIR / ".env")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

app = FastAPI(
    title="多风格小说章节润色系统",
    description="FastAPI 后端：风格路由、混合检索、DeepSeek 润色与风格库管理",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
app.include_router(build_chapter_agent_router(get_engine))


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


app.router.add_event_handler("startup", _start_inline_agent_worker)
app.router.add_event_handler("shutdown", _stop_inline_agent_worker)


def ensure_style(engine: PolishingEngine, style: str) -> None:
    if style not in engine.get_all_styles():
        raise HTTPException(status_code=400, detail=f"未知风格：{style}")


def ensure_memory(engine: PolishingEngine, memory_id: Optional[str]) -> None:
    if not memory_id:
        return
    if not any(item.get('id') == memory_id for item in engine.get_memory_list()):
        raise HTTPException(status_code=404, detail=f"未找到记忆库：{memory_id}")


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
        raise HTTPException(status_code=413, detail="文件过大，请上传小于 5MB 的文本")

    raw_bytes = file.file.read()
    if size is None and len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件过大，请上传小于 5MB 的文本")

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


class ItemAddRequest(BaseModel):
    style_name: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    added_by: Optional[str] = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "api_key_configured": bool(DEEPSEEK_API_KEY),
        "style_count": len(engine.get_all_styles()),
    }


@app.get("/api/memory/list")
def list_novel_memories() -> Dict[str, Any]:
    memories = get_engine().get_memory_list()
    return {"memories": memories, "total": len(memories)}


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


@app.get("/api/styles")
def list_styles() -> Dict[str, List[str]]:
    return {"styles": get_engine().get_all_styles()}


@app.post("/api/train_classifier")
def train_classifier_endpoint() -> Dict[str, Any]:
    """Web 端重训：直接训练多视角 Stacking 集成模型并热加载，避免降级为单视角模型。"""
    engine = get_engine()
    with _train_lock:
        try:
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

    return {
        "total": total,
        "styles": styles,
        "added": added,
        "skipped": skipped,
        "repaired": repaired,
        "message": f"成功入库 {added} 条，跳过 {skipped} 条重复数据"
                   + (f"；顺手修掉 {repaired} 条编码残渣" if repaired else ""),
    }


@app.get("/api/library/overview")
def library_overview() -> Dict[str, Any]:
    engine = get_engine()
    records = engine.get_library_records()
    counter = Counter(record.get('style_tag', '未分类') for record in records)
    styles = [
        {"name": name, "count": count}
        for name, count in sorted(counter.items())
    ]
    return {"total": len(records), "styles": styles}


@app.get("/api/library/items")
def library_items(
    style: str = Query(..., min_length=1),
    batch_id: Optional[str] = Query(None),
) -> Dict[str, Any]:
    engine = get_engine()
    ensure_style(engine, style)

    items = []
    for record in db_list_records(style, batch_id):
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

    return {"style": style, "batch_id": batch_id, "total": len(items), "items": items}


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
