"""章节状态层：跨段保存前文结果、人物称谓、场景与摘要。

当前的单段控制器一次只看一段原文，前后段互不知情，容易出现：
- 上一段结尾和下一段开头接不上；
- 人物称谓、地点、时间在段落之间漂移；
- 风格节奏忽长忽短。

本模块只负责“状态”本身，不调用大模型、不直接改数据库：
- ChapterState 维护上一段原文/润色稿、滚动摘要、人物称谓表、场景、风格锚点和
  未解决线索；
- context_block() 生成可注入控制器与生成 Prompt 的简短【章节上下文】；
- check_paragraph() 提供轻量的确定性一致性检查（时间冲突、开篇重复、人物缺失）；
- split_novel_chapters()/split_paragraphs() 从小说 txt 中切章、切段。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.span_ops import compact_len

TIME_WORDS = (
    "凌晨", "黎明", "清晨", "早晨", "上午", "中午", "下午", "傍晚", "黄昏",
    "晚上", "夜里", "夜晚", "深夜", "半夜", "第二天", "次日",
)

PLACE_SUFFIXES = (
    "广场", "会客厅", "议事厅", "大厅", "房间", "书房", "卧室", "牢房", "走廊",
    "院子", "城门", "王城", "边陲镇", "灰堡", "教堂", "酒馆", "集市", "码头",
    "森林", "山谷", "河边", "城墙", "宫殿", "地下车库", "车库", "保安亭",
    "旧书店", "书店", "修车铺", "医院走廊", "病房", "电梯口",
)

CHAPTER_TITLE_RE = re.compile(
    r"^\s*第\s*([0-9零一二三四五六七八九十百千两]+)\s*章\s*(.*?)\s*$"
)
WHITESPACE_RE = re.compile(r"[ \t\u3000]+")
SENTENCE_RE = re.compile(r"[^。！？!?…]+[。！？!?…]*")


def normalize_text(text: Any) -> str:
    return WHITESPACE_RE.sub(" ", str(text or "")).strip()


def read_text_file(path: Path) -> str:
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"无法识别文件编码：{path}")


def split_paragraphs(text: str, min_chars: int = 2) -> List[str]:
    """按换行切段；去掉站点装饰行与过短/空行，保留正文原貌。"""
    paragraphs: List[str] = []
    for line in str(text or "").splitlines():
        line = normalize_text(line)
        if not line:
            continue
        if line.startswith("〓") or line.startswith("==="):
            continue
        if compact_len(line) < min_chars:
            continue
        paragraphs.append(line)
    return paragraphs


def split_novel_chapters(path: Path) -> List[Dict[str, Any]]:
    """把网文 txt 按「第0001章 标题」切章。"""
    text = read_text_file(Path(path))
    lines = text.splitlines()
    headings: List[Tuple[int, str, str]] = []
    for index, line in enumerate(lines):
        match = CHAPTER_TITLE_RE.match(line)
        if match:
            headings.append((index, match.group(1), normalize_text(line)))
    if not headings:
        # 没有章节标题时退化为按整本书聚合
        paragraphs = split_paragraphs(text)
        return [{
            "index": 1,
            "title": Path(path).stem,
            "heading": Path(path).stem,
            "paragraphs": paragraphs,
            "text": "\n".join(paragraphs),
        }]
    chapters: List[Dict[str, Any]] = []
    for pos, (line_no, number, heading) in enumerate(headings, start=1):
        end = headings[pos][0] if pos < len(headings) else len(lines)
        raw = "\n".join(lines[line_no + 1:end])
        paragraphs = split_paragraphs(raw)
        if not paragraphs:
            continue
        chapters.append({
            "index": pos,
            "title": heading,
            "heading": heading,
            "number_text": number,
            "paragraphs": paragraphs,
            "text": "\n".join(paragraphs),
        })
    return chapters


def _sentences(text: str) -> List[str]:
    return [part.strip() for part in SENTENCE_RE.findall(str(text or "")) if part.strip()]


def _find_time_words(text: str) -> List[str]:
    source = str(text or "")
    return [word for word in TIME_WORDS if word in source]


def _find_places(text: str, known_places: Sequence[str]) -> List[str]:
    source = str(text or "")
    found: List[str] = []
    for place in known_places:
        if place and place in source and place not in found:
            found.append(place)
    for word in PLACE_SUFFIXES:
        if word in source and word not in found:
            # 避免“广场”同时命中“圆形广场”时重复过多，保留短词即可
            found.append(word)
    return found[:6]


@dataclass
class ChapterState:
    """一章之内的连续状态；只保留最近需要的部分，不无限膨胀。"""

    chapter_title: str = ""
    chapter_index: int = 0
    seed_entities: Dict[str, List[str]] = field(default_factory=dict)
    entity_sheet: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    previous_original: str = ""
    previous_polished: str = ""
    previous_polished_tail: str = ""
    summary_lines: List[str] = field(default_factory=list)
    rolling_summary: str = ""
    scene: Dict[str, Any] = field(default_factory=lambda: {"time": "", "place": ""})
    style_anchor: Dict[str, Any] = field(default_factory=dict)
    hooks: List[str] = field(default_factory=list)
    paragraph_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for canonical, aliases in (self.seed_entities or {}).items():
            self.entity_sheet.setdefault(
                str(canonical),
                {
                    "canonical": str(canonical),
                    "aliases": [str(item) for item in (aliases or []) if item],
                    "mentions": 0,
                    "first_para": 0,
                    "last_para": 0,
                    "last_surface": "",
                },
            )

    # ------------------------------------------------------------------ 人物表

    def entity_names(self) -> List[str]:
        return list(self.entity_sheet.keys())

    def names_in_text(self, text: str) -> List[str]:
        source = str(text or "")
        names: List[str] = []
        for canonical, info in self.entity_sheet.items():
            surfaces = [canonical] + list(info.get("aliases") or [])
            if any(surface and surface in source for surface in surfaces):
                names.append(canonical)
        return names

    def entity_surfaces_in_text(self, text: str) -> List[str]:
        """返回原文里实际出现的实体称谓（供 preserve_entities 使用）。"""
        source = str(text or "")
        surfaces: List[str] = []
        for canonical, info in self.entity_sheet.items():
            for surface in [canonical] + list(info.get("aliases") or []):
                if surface and surface in source and surface not in surfaces:
                    surfaces.append(surface)
        return surfaces

    def active_entities(self, text: str = "", limit: int = 6) -> List[Dict[str, Any]]:
        current = set(self.names_in_text(text))
        items = []
        for canonical, info in self.entity_sheet.items():
            if info.get("last_para", 0) or canonical in current:
                items.append((canonical in current, info.get("last_para", 0), canonical, info))
        items.sort(key=lambda item: (item[0], item[1]), reverse=True)
        result = []
        for _, _, canonical, info in items[:limit]:
            result.append({
                "canonical": canonical,
                "aliases": [alias for alias in info.get("aliases") or [] if alias],
                "mentions": info.get("mentions", 0),
                "last_para": info.get("last_para", 0),
                "last_surface": info.get("last_surface", ""),
            })
        return result

    # ------------------------------------------------------------------ 上下文生成

    def recent_polished_window(self, min_chars: int = 100, max_chars: int = 320) -> str:
        """取最近的上文润色作为衔接片段。

        上一段不足约 100 字时（如短对话段）继续向前累计，避免上下文只有一句
        “你是谁？”；上一段本身超过 100 字时直接取整段。总量超过 max_chars 时
        只保留结尾部分，优先保证紧邻本段的内容。
        """
        if not self.history:
            return self.previous_polished_tail
        chunks: List[str] = []
        total = 0
        for item in reversed(self.history):
            text = normalize_text(item.get("polished") or "")
            if not text:
                continue
            chunks.append(text)
            total += len(text)
            if total >= min_chars:
                break
        window = "".join(reversed(chunks)).strip()
        if len(window) > max_chars:
            pieces = _sentences(window)
            kept = ""
            for sentence in reversed(pieces):
                if len(kept) + len(sentence) > max_chars and kept:
                    break
                kept = sentence + kept
            window = kept.strip() or window[-max_chars:]
        return window

    def context_block(self, current_source: str = "", max_chars: int = 760) -> str:
        """生成注入 Prompt 的章节上下文；第一段无前文时返回空串。"""
        if self.paragraph_count <= 0:
            return ""
        lines = ["【章节上下文】"]
        title = self.chapter_title or "当前章节"
        lines.append(f"章节：{title}；已处理 {self.paragraph_count} 段，本段是第 {self.paragraph_count + 1} 段。")
        window = self.recent_polished_window()
        if window:
            lines.append(f"上文衔接片段（不足约100字时向前累计，长段取整段）：{window}")
        if self.rolling_summary:
            lines.append(f"前文摘要：{self.rolling_summary}")
        entities = self.active_entities(current_source)
        if entities:
            parts = []
            for item in entities:
                alias_text = "、".join(item["aliases"])
                if alias_text:
                    parts.append(f"{item['canonical']}（别名/称谓：{alias_text}）")
                else:
                    parts.append(item["canonical"])
            lines.append("已出场人物/称谓：" + "；".join(parts))
        time_word = self.scene.get("time") or "未明"
        place = self.scene.get("place") or "未明"
        lines.append(f"场景锚点：时间={time_word}；地点={place}")
        if self.style_anchor:
            avg_len = self.style_anchor.get("avg_sentence_length")
            chars = self.style_anchor.get("polished_chars")
            style = self.style_anchor.get("style") or ""
            lines.append(f"风格锚点：{style or '沿用当前目标'}；上一段平均句长约 {avg_len} 字、{chars} 字，本段节奏不要突然断裂。")
        if self.hooks:
            lines.append("未解决线索/伏笔：" + "；".join(self.hooks[-2:]))
        lines.append(
            "衔接要求：本段必须承接上文的动作、物件、人物关系、称谓、时间和地点；不要重复上一段结尾已经交代的信息；"
            "原文中的他/她/它/那人等代词先按上文理解，但不要逐个替换：只有该代词离开上文会产生歧义"
            "（例如本段出现两个以上人物、跨段切换了动作/说话主体、不写明姓名就分不清谁在做什么）时，"
            "才改写为上文已出现的姓名或称谓；若上文刚以同一人物作主语、本段动作主体明确，保留“他/她/它”即可。"
            "同一段内不要反复出现同一个姓名，可用姓名、称谓、代词自然交替，避免满篇人名；"
            "不要为了消解指代额外补充原文没有的动作、心理或解释；"
            "原文没有写明说话人或动作主体时，不要凭上下文猜出并补上‘某某说/某某问/某某想’，"
            "不确定时保留原句的对话或叙述形式（后文可能会交代真正是谁）；"
            "上文已出现的人物和称谓不算新增人物，可以使用；不得凭空加入上文与原文都没有的新人物、新情节。"
        )
        block = "\n".join(lines)
        if len(block) > max_chars:
            block = block[:max_chars] + "…"
        return block

    # ------------------------------------------------------------------ 更新状态

    def update_after_paragraph(self, original: str, polished: str, style: str = "",
                               validation: Optional[Dict[str, Any]] = None) -> None:
        original = normalize_text(original)
        polished = normalize_text(polished)
        self.paragraph_count += 1
        self.previous_original = original
        self.previous_polished = polished

        tail = polished[-140:] if len(polished) > 140 else polished
        # 尽量从句子边界截取结尾，避免从半句开始
        if len(polished) > 140:
            pieces = _sentences(polished)
            tail = ""
            for sentence in reversed(pieces):
                if len(tail) + len(sentence) > 140 and tail:
                    break
                tail = sentence + tail
            tail = tail.strip() or polished[-140:]
        self.previous_polished_tail = tail

        first_sentence = (_sentences(original) or [original[:80]])[0]
        if len(first_sentence) > 70:
            first_sentence = first_sentence[:70] + "…"
        self.summary_lines.append(first_sentence)
        self.summary_lines = self.summary_lines[-3:]
        self.rolling_summary = " / ".join(self.summary_lines)

        self._update_entities(original, polished)
        self._update_scene(original, polished)
        self._update_hooks(original)
        self._update_style_anchor(polished, style, validation)

        self.history.append({
            "paragraph": self.paragraph_count,
            "original": original,
            "polished": polished,
            "validation_passed": bool((validation or {}).get("passed")) if validation else None,
        })

    def _update_entities(self, original: str, polished: str) -> None:
        for canonical, info in self.entity_sheet.items():
            surfaces = [canonical] + list(info.get("aliases") or [])
            original_hit = next((surface for surface in surfaces if surface and surface in original), "")
            polished_hit = next((surface for surface in surfaces if surface and surface in polished), "")
            if not original_hit and not polished_hit:
                continue
            info["mentions"] = int(info.get("mentions") or 0) + 1
            if not info.get("first_para"):
                info["first_para"] = self.paragraph_count
            info["last_para"] = self.paragraph_count
            info["last_surface"] = original_hit or polished_hit

    def _update_scene(self, original: str, polished: str) -> None:
        times = _find_time_words(original) or _find_time_words(polished)
        if times:
            self.scene["time"] = times[0]
        places = _find_places(original, PLACE_SUFFIXES) or _find_places(polished, PLACE_SUFFIXES)
        if places:
            self.scene["place"] = places[0]

    def _update_hooks(self, original: str) -> None:
        for sentence in _sentences(original):
            if any(token in sentence for token in ("？", "?", "……", "还不知道", "尚未", "等着", "等待")):
                text = sentence.strip()
                if len(text) > 60:
                    text = text[:60] + "…"
                if text not in self.hooks:
                    self.hooks.append(text)
        self.hooks = self.hooks[-4:]

    def _update_style_anchor(self, polished: str, style: str,
                             validation: Optional[Dict[str, Any]]) -> None:
        sentences = _sentences(polished)
        avg_len = round(compact_len(polished) / len(sentences), 1) if sentences else float(compact_len(polished))
        self.style_anchor = {
            "style": style,
            "avg_sentence_length": avg_len,
            "polished_chars": compact_len(polished),
            "sentence_count": len(sentences),
            "style_score": ((validation or {}).get("metrics") or {}).get("style_score"),
        }

    # ------------------------------------------------------------------ 一致性检查

    def check_paragraph(self, original: str, polished: str,
                        validation: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """返回确定性一致性告警；只作诊断，不替代控制器门禁。"""
        original = normalize_text(original)
        polished = normalize_text(polished)
        warnings: List[Dict[str, Any]] = []
        previous_time = self.scene.get("time") or ""
        original_times = _find_time_words(original)
        polished_times = _find_time_words(polished)
        added_times = [word for word in polished_times if word not in original_times]
        if previous_time and added_times and previous_time not in added_times:
            warnings.append({
                "type": "time_conflict",
                "message": f"上一段时间={previous_time}，本段润色新增时间标记={added_times}（原文没有），可能与上文冲突",
            })

        if self.previous_polished:
            prev_sentences = _sentences(self.previous_polished)
            curr_sentences = _sentences(polished)
            if prev_sentences and curr_sentences:
                prev_last = re.sub(r"\W+", "", prev_sentences[-1])
                curr_first = re.sub(r"\W+", "", curr_sentences[0])
                if prev_last and curr_first and len(prev_last) >= 6 and len(curr_first) >= 6:
                    if prev_last[:6] == curr_first[:6]:
                        warnings.append({
                            "type": "opening_repeat",
                            "message": f"本段开篇与前一段结尾前 6 字重复：{curr_first[:6]}",
                        })

        for canonical in self.names_in_text(original):
            info = self.entity_sheet.get(canonical) or {}
            surfaces = [canonical] + list(info.get("aliases") or [])
            if not any(surface and surface in polished for surface in surfaces):
                warnings.append({
                    "type": "entity_missing",
                    "message": f"本段原文提到的人物/称谓「{canonical}」在润色稿中完全消失",
                })

        # 把门禁里的失败项也作为一致性诊断的一部分展示
        if validation and not validation.get("passed"):
            codes = [str(item.get("code")) for item in validation.get("failures") or []]
            if codes:
                warnings.append({"type": "gate_failed", "message": "门禁未通过：" + ",".join(codes)})
        return warnings

    # ------------------------------------------------------------------ 序列化

    def snapshot(self) -> Dict[str, Any]:
        return {
            "chapter_title": self.chapter_title,
            "chapter_index": self.chapter_index,
            "paragraph_count": self.paragraph_count,
            "previous_polished_tail": self.previous_polished_tail,
            "rolling_summary": self.rolling_summary,
            "entity_sheet": self.entity_sheet,
            "scene": self.scene,
            "style_anchor": self.style_anchor,
            "hooks": self.hooks,
            "history": self.history,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
