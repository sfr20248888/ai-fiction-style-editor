"""面向普通用户的整本小说后台导入：温和清洗、切分、分批编码入库与进度查询。

和 scripts/import_style_novel.py 使用同一套清洗/切分规则，但放在后台线程里执行，
网页上传后立即返回任务编号，前端轮询进度；重复上传同一本书会按文段指纹跳过已入库片段。
"""

import copy
import hashlib
import html
import json
import logging
import re
import threading
import time
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from database import (
    add_records as db_add_records,
    get_background_job as db_get_background_job,
    get_style_card as db_get_style_card,
    list_records as db_list_records,
    mark_background_jobs_interrupted as db_mark_background_jobs_interrupted,
    upsert_background_job as db_upsert_background_job,
)

logger = logging.getLogger(__name__)
JOB_KIND = "full_import"
from library_manager import encode_texts_batched, repair_excerpt

MAX_FULL_IMPORT_BYTES = 50 * 1024 * 1024
MAX_JOBS = 10

HTML_RE = re.compile(r"<(script|style)[\s\S]*?</\1>|<[^>]+>", re.I)
CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SEPARATOR_RE = re.compile(r"^[\s\-=_*#~·.。—…]+$")
CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:正文\s*)?第[0-9零〇一二三四五六七八九十百千万两]+[章节卷回部篇][^\n]{0,60}$"
)
AD_LINE_RE = re.compile(
    r"(求收藏|求推荐|求月票|求订阅|求打赏|求书|章节错误|点此举报|加入书签|推荐本书|"
    r"首发|笔趣阁|请记住|天才一秒|手机用户|最新章节|无弹窗|免费阅读|更新最快|"
    r"看书阁|小说网|全文阅读|作者有话说|作者的话|^PS[:：]|本章未完|"
    r"QQ群|qq群|加群|扫码|盗版|本站|www\.|https?://|ixdzs|^书名[:：]|^作者[:：])",
    re.I,
)

_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_jobs_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def decode_novel_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def derive_source_tag(filename: str) -> str:
    stem = Path(str(filename or "")).stem
    stem = re.sub(r"[《》]", "", stem)
    stem = re.split(r"作者[：:]?", stem)[0]
    stem = re.sub(r"[（(][^)）]*[)）]", "", stem).strip(" -_")
    return stem or "整本导入"


def gentle_clean_novel(raw_text: str) -> tuple:
    """只去掉广告、章节标题、分隔线等，保留短对话与原文语序。"""
    text = html.unescape(HTML_RE.sub("", str(raw_text or "")))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = CONTROL_RE.sub("", ZERO_WIDTH_RE.sub("", text))

    marker = "章节内容开始"
    marker_index = text.find(marker)
    if marker_index >= 0:
        text = text[marker_index + len(marker):]

    kept_lines = []
    removed = Counter()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if AD_LINE_RE.search(line):
            removed["ads_or_notes"] += 1
            continue
        if CHAPTER_HEADING_RE.match(line):
            removed["chapter_headings"] += 1
            continue
        if SEPARATOR_RE.match(line):
            removed["separators"] += 1
            continue
        kept_lines.append(line)

    cleaned = "\n\n".join(kept_lines)
    stats = {
        "raw_chars": len(raw_text),
        "cleaned_chars": len(cleaned),
        "kept_lines": len(kept_lines),
        "removed": dict(removed),
    }
    return cleaned, stats


def split_chunks(cleaned_text: str) -> list:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450,
        chunk_overlap=0,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    return [chunk.strip() for chunk in splitter.split_text(cleaned_text) if chunk.strip()]


def prepare_chunks(cleaned_text: str) -> tuple:
    chunks = []
    seen = set()
    stats = Counter()
    for chunk in split_chunks(cleaned_text):
        chunk, _ = repair_excerpt(chunk)
        chunk = chunk.strip()
        compact = re.sub(r"\s+", "", chunk)
        if len(compact) < 60:
            stats["too_short"] += 1
            continue
        if len(CJK_RE.findall(compact)) / max(len(compact), 1) < 0.35:
            stats["non_chinese"] += 1
            continue
        digest = hashlib.md5(compact.encode("utf-8")).hexdigest()
        if digest in seen:
            stats["duplicate_in_file"] += 1
            continue
        seen.add(digest)
        chunks.append(chunk)
    return chunks, dict(stats)


def _excerpt_digest(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", "", str(text or "")).encode("utf-8")).hexdigest()


def _new_job(job_id: str, style_name: str, filename: str, source_tag: str) -> Dict[str, Any]:
    now = _now_iso()
    return {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "stage": "排队中",
        "style_name": style_name,
        "source_file": filename,
        "source_tag": source_tag,
        "total_chunks": 0,
        "processed": 0,
        "imported": 0,
        "skipped": 0,
        "failed": 0,
        "message": "任务已提交，等待开始...",
        "error": None,
        "logs": [],
        "card_message": "",
        "elapsed_ms": 0,
        "created_at": now,
        "updated_at": now,
        "finished_at": None,
    }


def _persist_job_snapshot(snapshot: Dict[str, Any]) -> None:
    """把任务快照写入数据库；数据库不可用时只保留内存，不影响导入。"""
    payload = copy.deepcopy(snapshot)
    payload.pop("_started_ts", None)
    payload = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    try:
        db_upsert_background_job(payload["job_id"], JOB_KIND, payload.get("status") or "queued", payload)
    except Exception as error:  # noqa: BLE001 持久化失败不阻塞任务
        logger.warning("整本导入任务落库失败 job=%s: %s", snapshot.get("job_id"), error)


def _mutate_job(job_id: str, updater) -> None:
    snapshot = None
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return
        updater(job)
        job["updated_at"] = _now_iso()
        snapshot = copy.deepcopy(job)
    if snapshot is not None:
        _persist_job_snapshot(snapshot)


def _log_job(job_id: str, message: str) -> None:
    def updater(job: Dict[str, Any]) -> None:
        job["logs"].append(f"{datetime.now().strftime('%H:%M:%S')} {message}")
        if len(job["logs"]) > 80:
            del job["logs"][:-80]

    _mutate_job(job_id, updater)


def _update_job(job_id: str, **fields: Any) -> None:
    _mutate_job(job_id, lambda job: job.update(fields))


def get_full_import_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            snapshot = copy.deepcopy(job)
            started = snapshot.pop("_started_ts", None)
            if started and snapshot.get("status") == "running":
                snapshot["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
            return snapshot
    # 服务重启后内存任务已丢失：从数据库读取（中断任务已被标记为 interrupted）
    try:
        persisted = db_get_background_job(job_id, kind=JOB_KIND)
    except Exception as error:  # noqa: BLE001 数据库不可用时按任务不存在处理
        logger.warning("读取整本导入任务失败 job=%s: %s", job_id, error)
        persisted = None
    return persisted


def mark_interrupted_full_import_jobs() -> int:
    """服务启动时调用：把上次进程遗留的 running/queued 导入任务标成已中断。"""
    try:
        return db_mark_background_jobs_interrupted(
            JOB_KIND, "服务重启导致导入中断，请重新上传（已入库的文段会自动跳过）"
        )
    except Exception as error:  # noqa: BLE001
        logger.warning("标记中断的整本导入任务失败：%s", error)
        return 0


def start_full_import_job(engine, raw_bytes: bytes, filename: str, style_name: str,
                          on_finished=None) -> str:
    job_id = uuid4().hex[:12]
    source_tag = derive_source_tag(filename)
    job = _new_job(job_id, style_name, filename, source_tag)
    job["_started_ts"] = time.perf_counter()
    with _jobs_lock:
        _jobs[job_id] = job
        while len(_jobs) > MAX_JOBS:
            _jobs.popitem(last=False)
    _persist_job_snapshot(job)
    thread = threading.Thread(
        target=_run_import_job,
        args=(job_id, engine, raw_bytes, filename, style_name, source_tag, on_finished),
        name=f"full-import-{job_id[:6]}",
        daemon=True,
    )
    thread.start()
    return job_id


def _run_import_job(job_id: str, engine, raw_bytes: bytes, filename: str,
                    style_name: str, source_tag: str, on_finished=None) -> None:
    started = time.perf_counter()
    try:
        _update_job(job_id, status="running", stage="解析与清洗", progress=3, message="正在识别编码并清洗正文...")
        _log_job(job_id, f"开始导入《{source_tag}》→ 风格【{style_name}】")
        raw_text = decode_novel_bytes(raw_bytes)
        cleaned, clean_stats = gentle_clean_novel(raw_text)
        _update_job(job_id, progress=10, message="正在切分文段...")
        chunks, chunk_stats = prepare_chunks(cleaned)
        if not chunks:
            raise ValueError("清洗后没有提取到有效中文文段，请确认上传的是小说 TXT 正文")
        _update_job(
            job_id,
            total_chunks=len(chunks),
            progress=15,
            stage="编码并入库",
            message=f"共切出 {len(chunks)} 段，正在分批编码入库...",
        )
        _log_job(
            job_id,
            f"清洗完成：保留 {clean_stats.get('kept_lines', 0)} 行，切出 {len(chunks)} 段"
            f"（过滤短段 {chunk_stats.get('too_short', 0)}、非中文 {chunk_stats.get('non_chinese', 0)}、"
            f"重复 {chunk_stats.get('duplicate_in_file', 0)}）",
        )

        existing_digests = {
            _excerpt_digest(record.get("excerpt", ""))
            for record in db_list_records(style_name)
        }
        pending = []
        skipped = 0
        for chunk in chunks:
            digest = _excerpt_digest(chunk)
            if digest in existing_digests:
                skipped += 1
                continue
            existing_digests.add(digest)
            pending.append(chunk)
        _update_job(job_id, skipped=skipped)
        if skipped:
            _log_job(job_id, f"检测到 {skipped} 条已存在文段，跳过（可断点续传）")

        upload_time = _now_iso()
        added_total = 0
        encode_batch = 200
        if not pending:
            _update_job(
                job_id,
                progress=92,
                processed=len(chunks),
                message="所有文段都已存在，无需重复入库",
            )
        for start in range(0, len(pending), encode_batch):
            batch = pending[start:start + encode_batch]
            vectors = encode_texts_batched(
                engine.model_embed,
                batch,
                batch_size=50,
                normalize_embeddings=True,
            )
            records = [
                {
                    "style_tag": style_name,
                    "excerpt": text,
                    "source": source_tag,
                    "embedding": vectors[index],
                    "manual_review": "accepted",
                    "upload_time": upload_time,
                    "source_file": filename,
                    "batch_id": job_id,
                    "added_by": "full_book_upload",
                }
                for index, text in enumerate(batch)
            ]
            added = db_add_records(records)
            added_total += added
            done = min(start + len(batch), len(pending))
            progress = 15 + int(77 * done / max(len(pending), 1))
            _update_job(
                job_id,
                progress=progress,
                processed=skipped + done,
                imported=added_total,
                message=f"已入库 {added_total} / {len(pending)} 段...",
            )
            if (start // encode_batch) % 2 == 0 or done >= len(pending):
                _log_job(job_id, f"编码入库进度 {done}/{len(pending)}，已入库 {added_total} 条")

        _update_job(job_id, progress=94, stage="刷新缓存与风格卡", message="正在刷新风格库缓存...")
        try:
            engine.invalidate_caches()
        except Exception:  # noqa: BLE001 缓存刷新失败不影响入库结果
            pass
        if callable(on_finished):
            try:
                on_finished()
            except Exception:  # noqa: BLE001 回调失败不影响入库结果
                pass

        card_message = ""
        try:
            had_card = db_get_style_card(style_name)
            if not had_card or not str(had_card.get("content") or "").strip():
                _update_job(job_id, message="正在自动生成风格卡...")
                card_result = engine.regenerate_style_card(style_name)
                if card_result.get("status") == "error":
                    card_message = f"风格卡暂未生成（{card_result.get('message')}）"
                else:
                    card_message = "已自动生成风格卡"
            else:
                card_message = "已有风格卡，可在风格详情页按需重新生成"
        except Exception as error:  # noqa: BLE001
            card_message = f"风格卡暂未生成（{error}），可稍后在风格详情页重试"

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        message = f"导入完成：入库 {added_total} 条，跳过 {skipped} 条"
        if card_message:
            message += f"；{card_message}"
        _update_job(
            job_id,
            status="done",
            progress=100,
            stage="完成",
            processed=len(chunks),
            imported=added_total,
            skipped=skipped,
            message=message,
            card_message=card_message,
            elapsed_ms=elapsed_ms,
            finished_at=_now_iso(),
        )
        _log_job(job_id, message)
    except Exception as error:  # noqa: BLE001 后台任务必须把错误落进任务状态
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        _update_job(
            job_id,
            status="error",
            stage="失败",
            error=str(error),
            message=f"导入失败：{error}",
            elapsed_ms=elapsed_ms,
            finished_at=_now_iso(),
        )
        _log_job(job_id, f"导入失败：{error}")
