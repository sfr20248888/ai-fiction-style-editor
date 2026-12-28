"""风格卡修改记录与冲突存储。

每个风格一个 JSON 文件，放在 data/style_card_edits/ 下：
- edits：用户或助手做过的修改，按段落记录 before/after，保留最近若干条；
- pending_conflicts：风格卡更新时发现的冲突，用户决定前一直保留。

只做文件读写和纯函数式的卡片段落处理，不依赖数据库，方便单测。
"""

import hashlib
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent
_edit_lock = threading.RLock()
_HEADING_RE = re.compile(r"^【([^】]+)】\s*$", re.MULTILINE)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _edit_dir(base_dir: Optional[Any] = None) -> Path:
    if base_dir is not None:
        return Path(base_dir)
    env = str(os.getenv("NOVEL_STYLE_CARD_EDIT_DIR", "") or "").strip()
    return Path(env) if env else BASE_DIR / "data" / "style_card_edits"


def history_limit() -> int:
    raw = str(os.getenv("STYLE_CARD_EDIT_HISTORY_LIMIT", "") or "").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 20
    return max(5, min(value, 200))


def _record_path(style: str, base_dir: Optional[Any] = None) -> Path:
    safe = re.sub(r'[\\/:*?"<>|\s]+', "_", str(style or "").strip()).strip("._") or "style"
    digest = hashlib.md5(str(style or "").encode("utf-8")).hexdigest()[:8]
    return _edit_dir(base_dir) / f"{safe}_{digest}.json"


def _default_record(style: str) -> Dict[str, Any]:
    return {"style": style, "edits": [], "pending_conflicts": [], "updated_at": ""}


def load_record(style: str, base_dir: Optional[Any] = None) -> Dict[str, Any]:
    path = _record_path(style, base_dir)
    if not path.exists():
        return _default_record(style)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _default_record(style)
    if not isinstance(data, dict):
        return _default_record(style)
    data.setdefault("style", style)
    data.setdefault("edits", [])
    data.setdefault("pending_conflicts", [])
    data.setdefault("updated_at", "")
    if not isinstance(data["edits"], list):
        data["edits"] = []
    if not isinstance(data["pending_conflicts"], list):
        data["pending_conflicts"] = []
    return data


def _prune_edits(edits: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """当前生效的修改和待确认冲突永远保留，其余历史只留最近 limit 条。"""
    keep = []
    others = []
    for index, edit in enumerate(edits):
        if edit.get("status") in ("active", "conflict"):
            keep.append((index, edit))
        else:
            others.append((index, edit))
    kept_others = others[-limit:] if limit > 0 else []
    merged = sorted(keep + kept_others, key=lambda pair: pair[0])
    return [edit for _, edit in merged]


def save_record(record: Dict[str, Any], base_dir: Optional[Any] = None) -> None:
    path = _record_path(record.get("style", ""), base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record["updated_at"] = _now_iso()
    record["edits"] = _prune_edits(list(record.get("edits") or []), history_limit())
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_card_sections(content: str) -> List[Dict[str, str]]:
    text = str(content or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [{"title": "全文", "body": text}]
    sections: List[Dict[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append({"title": "前言", "body": preamble})
    for index, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append({"title": title, "body": body})
    return sections


def serialize_card_sections(sections: List[Dict[str, str]]) -> str:
    sections = [item for item in sections if str(item.get("body") or "").strip()]
    if not sections:
        return ""
    if len(sections) == 1 and sections[0].get("title") == "全文":
        return str(sections[0]["body"]).strip()
    return "\n\n".join(f"【{item['title']}】\n{str(item['body']).strip()}" for item in sections)


def section_diff(before: str, after: str) -> List[Dict[str, str]]:
    old_sections = {item["title"]: item["body"] for item in parse_card_sections(before)}
    new_sections = {item["title"]: item["body"] for item in parse_card_sections(after)}
    order = [item["title"] for item in parse_card_sections(after)]
    order += [title for title in old_sections if title not in new_sections]
    changes = []
    for title in order:
        old_body = old_sections.get(title, "")
        new_body = new_sections.get(title, "")
        if old_body.strip() == new_body.strip():
            continue
        changes.append({"section": title, "before": old_body, "after": new_body})
    return changes


def record_edit(
    style: str,
    before: str,
    after: str,
    source: str = "user",
    reason: str = "",
    base_hash: str = "",
    base_dir: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    changes = section_diff(before, after)
    if not changes:
        return []
    with _edit_lock:
        record = load_record(style, base_dir)
        batch_id = f"batch_{uuid4().hex[:10]}"
        created_at = _now_iso()
        created = []
        for change in changes:
            for old_edit in record["edits"]:
                if old_edit.get("section") == change["section"] and old_edit.get("status") == "active":
                    old_edit["status"] = "superseded"
                    old_edit["superseded_at"] = created_at
            edit = {
                "id": f"edit_{uuid4().hex[:10]}",
                "batch_id": batch_id,
                "created_at": created_at,
                "source": source or "user",
                "reason": reason or "",
                "section": change["section"],
                "before": change["before"],
                "after": change["after"],
                "base_hash": base_hash or "",
                "status": "active",
            }
            record["edits"].append(edit)
            created.append(edit)
        save_record(record, base_dir)
        return created


def active_edits(style: str, base_dir: Optional[Any] = None) -> List[Dict[str, Any]]:
    return [edit for edit in load_record(style, base_dir).get("edits", []) if edit.get("status") == "active"]


def pending_conflicts(style: str, base_dir: Optional[Any] = None) -> List[Dict[str, Any]]:
    return list(load_record(style, base_dir).get("pending_conflicts", []))


def has_pending_conflicts(style: str, base_dir: Optional[Any] = None) -> bool:
    return bool(pending_conflicts(style, base_dir))


def set_pending_conflicts(
    style: str,
    conflict_specs: List[Dict[str, str]],
    base_dir: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """把新卡合并时发现的冲突写入文件，并把对应修改标记为 conflict。"""
    with _edit_lock:
        record = load_record(style, base_dir)
        edit_map = {edit.get("id"): edit for edit in record["edits"]}
        conflicts = []
        for spec in conflict_specs or []:
            edit = edit_map.get(spec.get("edit_id"))
            if not edit:
                continue
            conflict = {
                "conflict_id": f"conflict_{uuid4().hex[:10]}",
                "edit_id": edit.get("id"),
                "section": edit.get("section") or "",
                "user_change": {"before": edit.get("before") or "", "after": edit.get("after") or ""},
                "new_card_text": spec.get("new_card_text") or "",
                "reason": spec.get("reason") or "",
                "created_at": _now_iso(),
            }
            conflicts.append(conflict)
            edit["status"] = "conflict"
        record["pending_conflicts"] = conflicts
        save_record(record, base_dir)
        return conflicts


def clear_pending_conflicts(style: str, base_dir: Optional[Any] = None) -> None:
    """手动整卡保存后，旧冲突不再适用，统一标记为已覆盖。"""
    with _edit_lock:
        record = load_record(style, base_dir)
        if not record["pending_conflicts"]:
            return
        for edit in record["edits"]:
            if edit.get("status") == "conflict":
                edit["status"] = "superseded"
                edit["resolution"] = "manual_card_saved"
                edit["resolved_at"] = _now_iso()
        record["pending_conflicts"] = []
        save_record(record, base_dir)


def apply_choice_to_card(card_content: str, conflict: Dict[str, Any], choice: str) -> str:
    choice = str(choice or "").strip().lower()
    if choice == "new":
        return str(card_content or "").strip()
    section = str(conflict.get("section") or "").strip()
    after = str((conflict.get("user_change") or {}).get("after") or "").strip()
    sections = parse_card_sections(card_content)
    if not sections:
        sections = [{"title": section or "全文", "body": after}]
    target = next((item for item in sections if item["title"] == section), None)
    if choice == "mine":
        if target is None:
            if after:
                sections.append({"title": section, "body": after})
        elif after:
            target["body"] = after
        else:
            sections = [item for item in sections if item["title"] != section]
    elif choice == "both":
        if target is None:
            if after:
                sections.append({"title": section, "body": after})
        elif after:
            existing = str(target.get("body") or "").strip()
            target["body"] = f"{existing}\n{after}".strip() if existing else after
    return serialize_card_sections(sections)


def resolve_conflict(
    style: str,
    card_content: str,
    conflict_id: str,
    choice: str,
    base_dir: Optional[Any] = None,
) -> Optional[Tuple[str, List[Dict[str, Any]], Dict[str, Any]]]:
    """按用户选择更新风格卡内容，并移出一条待确认冲突。"""
    with _edit_lock:
        record = load_record(style, base_dir)
        conflict = next(
            (item for item in record["pending_conflicts"] if item.get("conflict_id") == conflict_id),
            None,
        )
        if not conflict:
            return None
        updated_card = apply_choice_to_card(card_content, conflict, choice)
        record["pending_conflicts"] = [
            item for item in record["pending_conflicts"] if item.get("conflict_id") != conflict_id
        ]
        for edit in record["edits"]:
            if edit.get("id") == conflict.get("edit_id"):
                normalized = str(choice or "").strip().lower()
                if normalized == "new":
                    edit["status"] = "discarded"
                else:
                    edit["status"] = "active"
                edit["resolution"] = normalized
                edit["resolved_at"] = _now_iso()
        save_record(record, base_dir)
        return updated_card, list(record["pending_conflicts"]), conflict


def history(style: str, base_dir: Optional[Any] = None) -> List[Dict[str, Any]]:
    edits = list(load_record(style, base_dir).get("edits", []))
    edits.reverse()
    return edits


def base_source_hash(source_hash: str) -> str:
    """去掉 manual:/pending: 前缀，返回「语料指纹:提示词版本」。"""
    raw = str(source_hash or "")
    for prefix in ("manual:", "pending:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    return raw


def rename_style_record(old_style: str, new_style: str, base_dir: Optional[Any] = None) -> None:
    with _edit_lock:
        old_path = _record_path(old_style, base_dir)
        if not old_path.exists():
            return
        record = load_record(old_style, base_dir)
        record["style"] = new_style
        new_path = _record_path(new_style, base_dir)
        new_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = new_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(new_path)
        if old_path != new_path:
            old_path.unlink(missing_ok=True)


def delete_style_record(style: str, base_dir: Optional[Any] = None) -> None:
    with _edit_lock:
        _record_path(style, base_dir).unlink(missing_ok=True)
