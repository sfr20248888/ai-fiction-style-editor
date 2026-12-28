"""把整本小说温和清洗后批量导入某个风格库。

普通网页上传受 5MB / 3000 段限制，整本书需要走这个脚本：
1. 温和清洗：只去广告、网址、作者的话、章节标题、HTML 与乱码，保留短对话和短段落；
2. 无重叠切分：按 450 字左右切段，尽量不把一段话切断；
3. 批量编码并写入 PostgreSQL，支持断点续跑（同批次已存在的文段会跳过）；
4. 支持 --replace 备份并替换旧风格语料，以及 --rollback-backup 一键还原。
"""

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from database import (  # noqa: E402
    add_records as db_add_records,
    count_records as db_count_records,
    count_records_by_style as db_count_records_by_style,
    delete_records_by_ids as db_delete_records_by_ids,
    delete_style as db_delete_style,
    list_records as db_list_records,
)
from library_manager import encode_texts_batched, repair_excerpt  # noqa: E402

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
    r"QQ群|qq群|加群|扫码|盗版|本站|www\.|https?://|ixdzs)",
    re.I,
)


def decode_novel_file(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def gentle_clean_novel(raw_text: str) -> tuple:
    """只去掉特别不必要的内容，保留短对话、短段落与原文语序。"""
    text = html.unescape(HTML_RE.sub("", str(raw_text or "")))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = CONTROL_RE.sub("", ZERO_WIDTH_RE.sub("", text))

    # 很多 TXT 带“章节内容开始”标记，前面的书名、简介、下载站广告不是正文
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
    """风格库整本导入使用无重叠切分，避免相邻片段大量重复。"""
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


def backup_and_remove_style(style: str, backup_dir: Path, import_batch_id: str) -> Path:
    records = db_list_records(style)
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"style_{style}_before_full_import_{stamp}.json"
    payload = {
        "style": style,
        "import_batch_id": import_batch_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "count": len(records),
        "records": records,
    }
    backup_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if records:
        db_delete_records_by_ids([record["id"] for record in records])
    return backup_path


def load_engine():
    from engine import PolishingEngine

    return PolishingEngine(os.getenv("DEEPSEEK_API_KEY"))


def import_chunks(
    engine,
    chunks: list,
    style: str,
    source: str,
    source_file: str,
    batch_id: str,
    encode_batch: int = 200,
) -> int:
    existing_digests = {
        _excerpt_digest(record.get("excerpt", ""))
        for record in db_list_records(style, batch_id=batch_id)
    }
    if not existing_digests:
        existing_digests = {
            _excerpt_digest(record.get("excerpt", ""))
            for record in db_list_records(style)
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

    print(f"[import] 待导入 {len(pending)} 条，跳过已存在 {skipped} 条", flush=True)
    if not pending:
        return 0

    upload_time = datetime.now().astimezone().isoformat(timespec="seconds")
    added_total = 0
    started = time.perf_counter()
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
                "style_tag": style,
                "excerpt": text,
                "source": source,
                "embedding": vectors[index],
                "manual_review": "accepted",
                "upload_time": upload_time,
                "source_file": source_file,
                "batch_id": batch_id,
                "added_by": "full_book_import",
            }
            for index, text in enumerate(batch)
        ]
        added = db_add_records(records)
        added_total += added
        elapsed = time.perf_counter() - started
        print(
            f"[import] 进度 {min(start + len(batch), len(pending))}/{len(pending)}，"
            f"已入库 {added_total} 条，耗时 {elapsed:.0f}s",
            flush=True,
        )
    return added_total


def rollback_from_backup(backup_path: Path, engine) -> None:
    payload = json.loads(backup_path.read_text(encoding="utf-8"))
    style = payload["style"]
    import_batch_id = payload.get("import_batch_id") or ""
    records = payload.get("records") or []

    if import_batch_id:
        imported = db_list_records(style, batch_id=import_batch_id)
        if imported:
            db_delete_records_by_ids([record["id"] for record in imported])
        print(f"[rollback] 已删除导入批次 {import_batch_id} 的 {len(imported)} 条", flush=True)
    else:
        removed = db_delete_style(style)
        print(f"[rollback] 已清空风格 {style} 的 {removed} 条", flush=True)

    existing_digests = {
        _excerpt_digest(record.get("excerpt", ""))
        for record in db_list_records(style)
    }
    pending = []
    for record in records:
        excerpt = str(record.get("excerpt") or "").strip()
        digest = _excerpt_digest(excerpt)
        if not excerpt or digest in existing_digests:
            continue
        existing_digests.add(digest)
        pending.append(record)

    added = 0
    for start in range(0, len(pending), 200):
        batch = pending[start:start + 200]
        vectors = encode_texts_batched(
            engine.model_embed,
            [item["excerpt"] for item in batch],
            batch_size=50,
            normalize_embeddings=True,
        )
        added += db_add_records([
            {
                **item,
                "embedding": vectors[index],
            }
            for index, item in enumerate(batch)
        ])
    print(f"[rollback] 已恢复备份 {added} 条；风格 {style} 当前 {db_count_records_by_style(style)} 条", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="整本小说温和清洗并批量导入风格库")
    parser.add_argument("--file", required=True, help="TXT 小说路径")
    parser.add_argument("--style", default="示例风格", help="目标风格名称")
    parser.add_argument("--source", default="示例来源", help="来源书目名")
    parser.add_argument("--source-file", default="", help="记录里的来源文件名，默认取 --file 文件名")
    parser.add_argument("--batch-id", default="dwrm_full_20261226", help="本次导入批次号，用于回滚")
    parser.add_argument("--backup-dir", default=str(BASE_DIR / "backup"), help="备份目录")
    parser.add_argument("--replace", action="store_true", help="备份并移除该风格旧语料后再导入")
    parser.add_argument("--limit", type=int, default=0, help="只导入前 N 条，0 表示全部")
    parser.add_argument("--dry-run", action="store_true", help="只清洗和切分，不写数据库")
    parser.add_argument("--rollback-backup", default="", help="从备份 JSON 回滚")
    args = parser.parse_args()

    if args.rollback_backup:
        engine = load_engine()
        rollback_from_backup(Path(args.rollback_backup), engine)
        return

    file_path = Path(args.file)
    raw_text = decode_novel_file(file_path)
    cleaned, clean_stats = gentle_clean_novel(raw_text)
    chunks, chunk_stats = prepare_chunks(cleaned)
    if args.limit > 0:
        chunks = chunks[:args.limit]
    lens = [len(re.sub(r"\s+", "", chunk)) for chunk in chunks]
    print("[clean]", json.dumps(clean_stats, ensure_ascii=False), flush=True)
    print(
        "[chunks]",
        json.dumps({
            "count": len(chunks),
            "avg_len": round(sum(lens) / max(len(lens), 1), 1),
            "min_len": min(lens) if lens else 0,
            "max_len": max(lens) if lens else 0,
            "filtered": chunk_stats,
        }, ensure_ascii=False),
        flush=True,
    )
    for index, chunk in enumerate(chunks[:2], 1):
        print(f"[sample {index}] {chunk[:120].replace(chr(10), ' / ')}", flush=True)
    if args.dry_run:
        return

    source_file = args.source_file or file_path.name
    engine = load_engine()
    if args.replace:
        backup_path = backup_and_remove_style(args.style, Path(args.backup_dir), args.batch_id)
        print(f"[backup] 旧语料已备份到 {backup_path}", flush=True)
    added = import_chunks(
        engine=engine,
        chunks=chunks,
        style=args.style,
        source=args.source,
        source_file=source_file,
        batch_id=args.batch_id,
    )
    print(
        "[done]",
        json.dumps({
            "added": added,
            "style_total": db_count_records_by_style(args.style),
            "library_total": db_count_records(),
            "batch_id": args.batch_id,
        }, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
