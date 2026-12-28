"""作品结构化记忆：从已保存章节抽取人物、地点、关系、时间线与章节摘要。

设计原则：
- 纯确定性规则抽取（jieba 词性 + 正则），不额外调用大模型，不增加 Token 成本；
- 结果按作品（mem_id）存到 work_memory_profiles，用户可在「作品记忆」里补充/修正；
- 润色时把与当前段相关的人物、地点、关系和最近章节摘要注入【作品记忆】；
- 提供轻量矛盾检查：同一人物/关系在原文与润色稿里被改错、已知地点被替换。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import jieba.posseg as pseg

SENTENCE_RE = re.compile(r"[^。！？!?…\n]+[。！？!?…]*")
WHITESPACE_RE = re.compile(r"\s+")

TIME_WORDS = (
    "凌晨", "黎明", "清晨", "早晨", "上午", "中午", "下午", "傍晚", "黄昏",
    "晚上", "夜里", "夜晚", "深夜", "半夜", "第二天", "次日", "昨天", "今天",
    "明天", "三天后", "几天后", "多年后", "片刻后", "不久后",
)

PLACE_SUFFIXES = (
    "村", "镇", "城", "街", "巷", "路", "山", "河", "湖", "海", "岛", "谷", "林",
    "园", "院", "府", "宫", "殿", "寺", "庙", "楼", "阁", "亭", "桥", "关", "庄",
    "寨", "洞", "窟", "坡", "岭", "峰", "江", "川", "原", "野", "郡", "州", "县",
    "乡", "坊", "市", "场", "港", "湾", "广场", "大厅", "书房", "卧室", "房间",
    "院子", "码头", "车站", "客栈", "酒楼", "书院", "宗门", "荒原",
)

RELATION_WORDS = (
    "父亲", "母亲", "爸爸", "妈妈", "爹", "娘", "师父", "师傅", "师兄", "师姐",
    "师弟", "师妹", "兄长", "哥哥", "姐姐", "弟弟", "妹妹", "妻子", "丈夫",
    "儿子", "女儿", "朋友", "好友", "仇人", "敌人", "徒弟", "主人", "手下",
    "未婚妻", "未婚夫", "爷爷", "奶奶", "外公", "外婆", "叔叔", "阿姨", "舅舅",
)

# 关系近义词：用于避免把同义称谓误判成矛盾
RELATION_SYNONYMS = {
    "爸爸": "父亲", "爹": "父亲", "妈妈": "母亲", "娘": "母亲",
    "师傅": "师父", "哥哥": "兄长", "好友": "朋友",
}

STOP_NAMES = {
    "他们", "她们", "我们", "你们", "自己", "别人", "大家", "众人", "有人", "那人",
    "这人", "老人", "少年", "青年", "男人", "女人", "姑娘", "老头", "老者", "孩子",
    "师父", "师傅", "师兄", "师姐", "师弟", "师妹", "父亲", "母亲", "爸爸", "妈妈",
    "公子", "小姐", "先生", "大人", "陛下", "殿下", "掌柜", "小二", "伙计",
    "系统", "世界", "时间", "时候", "东西", "事情", "问题", "地方", "心里", "眼睛",
    "声音", "身体", "手", "头", "今天", "明天", "昨天", "现在", "刚才", "然后",
    "这里", "那里", "哪里", "什么", "怎么", "为什么", "一个", "这个", "那个",
}

SPEECH_VERBS = (
    "说道", "说", "道", "问道", "问", "答道", "答", "喊道", "喊", "笑道", "笑",
    "怒道", "低声道", "开口", "回答", "嘀咕", "嘟囔", "心想", "想着",
)

PLACE_RE = re.compile(
    r"([\u4e00-\u9fff]{1,4}(?:" + "|".join(sorted(PLACE_SUFFIXES, key=len, reverse=True)) + r"))"
)
PLACE_TRIM_PREFIX = set(
    "的在了是和与从向往到进出走来看望去处又路过里中上下边旁将把被给对朝跟说道问答笑坐立停回转跑赶刚正才已就都还也不没很太一这那哪他她它我你们同及或但却只便于之其此该每各某站"
    "再听见关打开打拿放推拉拍摸抱喊叫哭想等找买卖吃喝睡醒穿脱洗擦扔接送带领帮让回家窗户外内前后左右中间旁边连留"
)
PLACE_BAD_PREFIX_CHARS = set("看听关打开走跑坐站来去回进出拿放推拉拍摸抱喊叫笑哭想等找买卖吃喝睡醒穿脱洗擦扔接送带领帮让再连他她它我你们这那哪")
PLACE_STOP = {
    "长大", "看路", "旧路", "外路", "连街", "他关", "门口", "门外", "门内", "家里",
    "路上", "街上", "窗外", "窗外路", "旁边", "中间", "里面", "外面", "前面", "后面",
}
NAME_TRAILING_VERBS = "站说道看望走来去笑问答点摇转坐立停跑拿握皱叹听想进出回抬起低"
NAME_BAD_CHARS = set("他她它的了是不没就都也还又再很太最更这那哪什怎吗呢吧啊在门窗口车路街店面馆台")
NAME_BLACKLIST = {
    "令牌", "卷轴", "系统", "面板", "任务", "奖励", "惩罚", "提示", "商店", "积分",
    "货币", "道具", "装备", "技能", "功法", "丹药", "符箓", "法宝", "武器", "学校",
    "社区", "电视", "电话", "手机", "汽车", "火车", "飞机", "房门", "车门", "门口",
    "窗台", "柜台", "桌面", "地面", "天空", "太阳", "月亮", "星星", "世界", "空间",
    "时间", "时候", "地方", "声音", "身体", "心里", "眼睛", "脑袋", "肩膀", "手指",
    "主持人", "旁边人", "所有人", "陌生人", "年轻人", "中年人", "老年人", "男人",
    "女人", "男孩", "女孩", "孩子", "大人", "小人", "老人", "路人", "行人",
}
RELATION_A_DE_B_RE = re.compile(
    r"([\u4e00-\u9fff]{2,4})的(" + "|".join(RELATION_WORDS) + r")(?:是|叫|名叫|名叫|叫做了?)?([\u4e00-\u9fff]{2,4})"
)
RELATION_A_SHI_B_DE_RE = re.compile(
    r"([\u4e00-\u9fff]{2,4})是([\u4e00-\u9fff]{2,4})的(" + "|".join(RELATION_WORDS) + r")"
)
NAME_CALL_RE = re.compile(r"(?:名叫|名字叫|叫|唤作|称作)([\u4e00-\u9fff]{2,3})")
NAME_SPEECH_RE = re.compile(
    r"([\u4e00-\u9fff]{2,3})(?:" + "|".join(sorted(SPEECH_VERBS, key=len, reverse=True)) + r")"
)


def _compact(text: Any) -> str:
    return WHITESPACE_RE.sub("", str(text or ""))


def _clean_name(word: str) -> str:
    """去掉词性标注粘连在名字后面的常见动词，如「张三站」→「张三」。"""
    word = str(word or "").strip()
    while len(word) > 2 and word[-1] in NAME_TRAILING_VERBS:
        word = word[:-1]
    return word


def _clean_place(word: str) -> str:
    raw = str(word or "").strip()[-4:]
    while len(raw) > 1 and raw[0] in PLACE_TRIM_PREFIX:
        raw = raw[1:]
    if len(raw) < 2 or raw in PLACE_STOP:
        return ""
    if any(ch in PLACE_BAD_PREFIX_CHARS for ch in raw[:-1]):
        return ""
    return raw


def _is_plausible_name(word: str) -> bool:
    word = _clean_name(word)
    if not word or len(word) < 2 or len(word) > 4:
        return False
    if word in STOP_NAMES or word in NAME_BLACKLIST:
        return False
    if any(ch.isdigit() or ch in "，。！？、；：“”‘’（）() \t\n" for ch in word):
        return False
    if word.endswith(("的", "了", "着", "过", "们", "里", "上", "下", "中", "时")):
        return False
    if word.startswith(("一", "这", "那", "哪", "什", "怎", "不", "没", "很", "太", "又", "再", "就", "还", "也", "都")):
        return False
    # 去掉常见物品/身份后缀与粘连虚词，降低「令牌/卷轴/主持人/在门口」这类误判
    if word[-1] in "人者员们家校门口边台车路街店面馆场石盘机法器术气力丹药符剑刀枪书卡表课室房楼层间处所":
        return False
    if any(ch in NAME_BAD_CHARS for ch in word[1:]):
        return False
    return True


def _normalize_relation(word: str) -> str:
    return RELATION_SYNONYMS.get(word, word)


def _chapter_summary(content: str, limit: int = 120) -> str:
    text = str(content or "").strip()
    sentences = [item.strip() for item in SENTENCE_RE.findall(text) if item.strip()]
    summary = ""
    for sentence in sentences[:3]:
        if len(summary) + len(sentence) > limit and summary:
            break
        summary += sentence
        if len(summary) >= limit:
            break
    if not summary:
        summary = text[:limit]
    return summary[:limit]


def extract_chapter_facts(content: str, known_names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """从单章正文中确定性抽取人物、地点、关系、时间词与摘要。"""
    text = str(content or "")
    names: Counter = Counter()
    places: Counter = Counter()
    ns_places: Counter = Counter()
    relationships: List[Dict[str, str]] = []
    seen_relations = set()

    def add_relation(subject: str, relation: str, obj: str) -> None:
        subject, obj = subject.strip(), obj.strip()
        if not (_is_plausible_name(subject) and _is_plausible_name(obj)):
            return
        if subject == obj:
            return
        key = (subject, _normalize_relation(relation), obj)
        if key in seen_relations:
            return
        seen_relations.add(key)
        relationships.append({
            "subject": subject,
            "relation": relation,
            "object": obj,
            "normalized_relation": _normalize_relation(relation),
        })

    # 1) 词性标注：nr 人名、ns 地名
    try:
        for word, flag in pseg.cut(text):
            word = word.strip()
            if flag.startswith("nr"):
                word = _clean_name(word)
                if _is_plausible_name(word):
                    names[word] += 1
            elif flag.startswith("ns") and len(word) >= 2 and word not in STOP_NAMES and word not in PLACE_STOP:
                if not word.endswith(("门", "外", "内", "上", "下", "里", "中", "旁", "边", "口")):
                    cleaned_place = _clean_place(word)
                    if len(cleaned_place) >= 2 and cleaned_place not in STOP_NAMES:
                        places[cleaned_place] += 1
                        ns_places[cleaned_place] += 1
    except Exception:  # noqa: BLE001 分词失败不影响后续正则抽取
        pass

    # 2) 已保存章节里出现过的人名，在当前章再次出现时累计
    for name in known_names or []:
        if name and name in text and _is_plausible_name(name):
            names[name] += max(1, text.count(name) // 2)

    # 3) 对话/称呼启发式
    for match in NAME_SPEECH_RE.finditer(text):
        candidate = _clean_name(match.group(1))
        if _is_plausible_name(candidate):
            names[candidate] += 1
    for match in NAME_CALL_RE.finditer(text):
        candidate = _clean_name(match.group(1))
        if _is_plausible_name(candidate):
            names[candidate] += 1

    # 4) 地点后缀启发式（先截取最近 4 字，再去掉「在/的/到」等粘连前缀）
    for match in PLACE_RE.finditer(text):
        candidate = _clean_place(match.group(1))
        if len(candidate) >= 2 and candidate not in STOP_NAMES:
            places[candidate] += 1

    # 5) 关系抽取
    for match in RELATION_A_DE_B_RE.finditer(text):
        add_relation(match.group(1), match.group(2), match.group(3))
    for match in RELATION_A_SHI_B_DE_RE.finditer(text):
        add_relation(match.group(2), match.group(3), match.group(1))

    # 关系里出现的人名补进人物表
    for item in relationships:
        for key in ("subject", "object"):
            if _is_plausible_name(item[key]):
                names[item[key]] += 1

    time_words = [word for word in TIME_WORDS if word in text]
    return {
        "characters": dict(names),
        "places": dict(places),
        "ns_places": dict(ns_places),
        "relationships": relationships,
        "time_words": time_words,
        "summary": _chapter_summary(text),
    }


def empty_profile() -> Dict[str, Any]:
    return {
        "characters": [],
        "places": [],
        "relationships": [],
        "timeline": [],
        "chapter_summaries": [],
        "contradictions": [],
        "notes": "",
        "manual_characters": [],
        "manual_places": [],
        "manual_relationships": [],
    }


def build_profile(chapters: List[Dict[str, Any]], manual: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """根据已保存章节重建作品记忆；保留用户补充/修正的字段。"""
    profile = empty_profile()
    manual = manual or {}
    char_stats: Dict[str, Dict[str, Any]] = {}
    place_stats: Dict[str, Dict[str, Any]] = {}
    relationships: List[Dict[str, Any]] = []
    seen_relations = set()
    known_names: List[str] = list(manual.get("manual_characters") or [])
    known_names += [item.get("name") for item in (manual.get("characters") or []) if item.get("name")]

    def bump_character(name: str, chapter: Dict[str, Any], mentions: int = 1) -> None:
        entry = char_stats.setdefault(name, {
            "name": name,
            "aliases": [],
            "mentions": 0,
            "first_chapter": str(chapter.get("title") or ""),
            "chapters": [],
        })
        entry["mentions"] += int(mentions)
        chapter_title = str(chapter.get("title") or "")
        if chapter_title and chapter_title not in entry["chapters"]:
            entry["chapters"].append(chapter_title)

    def bump_place(name: str, chapter: Dict[str, Any], mentions: int = 1, from_ns: bool = False) -> None:
        entry = place_stats.setdefault(name, {
            "name": name,
            "mentions": 0,
            "first_chapter": str(chapter.get("title") or ""),
            "chapters": [],
            "from_ns": False,
        })
        entry["from_ns"] = bool(entry.get("from_ns") or from_ns)
        entry["mentions"] += int(mentions)
        chapter_title = str(chapter.get("title") or "")
        if chapter_title and chapter_title not in entry["chapters"]:
            entry["chapters"].append(chapter_title)

    for order, chapter in enumerate(chapters, start=1):
        content = str(chapter.get("content") or "")
        title = str(chapter.get("title") or f"第 {order} 章")
        facts = extract_chapter_facts(content, known_names=known_names)
        for name, count in facts["characters"].items():
            bump_character(name, {"title": title}, count)
        for name, count in facts["places"].items():
            bump_place(name, {"title": title}, count, from_ns=name in facts.get("ns_places", {}))
        for relation in facts["relationships"]:
            key = (relation["subject"], relation["normalized_relation"], relation["object"])
            if key in seen_relations:
                continue
            seen_relations.add(key)
            relationships.append({
                "subject": relation["subject"],
                "relation": relation["relation"],
                "object": relation["object"],
                "chapter": title,
            })
        profile["timeline"].append({
            "order": order,
            "chapter_id": chapter.get("id"),
            "title": title,
            "time_words": facts["time_words"],
            "summary": facts["summary"],
        })
        profile["chapter_summaries"].append({
            "chapter_id": chapter.get("id"),
            "title": title,
            "summary": facts["summary"],
            "word_count": int(chapter.get("word_count") or len(_compact(content))),
        })
        known_names = list({*known_names, *facts["characters"].keys()})

    # 低频误判人名/地名过滤：只出现一次的人名不保留（除非来自关系或用户补充）；
    # 地名保留出现 >=2 次或来自 jieba 命名实体/关系里的地点，避免「再看路」这类单次噪声。
    relation_names = {item["subject"] for item in relationships} | {item["object"] for item in relationships}
    manual_names = set(manual.get("manual_characters") or [])
    profile["characters"] = sorted(
        [
            item for name, item in char_stats.items()
            if name in relation_names or name in manual_names or item["mentions"] >= 2
        ],
        key=lambda item: (-item["mentions"], item["name"]),
    )[:80]
    kept_places = [
        item for name, item in place_stats.items()
        if item["mentions"] >= 2
        or (
            len(name) >= 2
            and name not in PLACE_STOP
            and (item.get("from_ns") or not any(ch in PLACE_TRIM_PREFIX for ch in name[:-1]))
        )
    ]
    place_names = {item["name"] for item in kept_places}
    kept_places = [
        item for item in kept_places
        if not any(
            other != item["name"] and item["name"] in other and len(other) > len(item["name"])
            for other in place_names
        )
    ]
    profile["places"] = sorted(
        kept_places,
        key=lambda item: (-item["mentions"], item["name"]),
    )[:60]
    profile["relationships"] = relationships[:120]

    # 合并用户手动补充的内容
    profile["notes"] = str(manual.get("notes") or "").strip()
    profile["manual_characters"] = [str(item).strip() for item in (manual.get("manual_characters") or []) if str(item).strip()]
    profile["manual_places"] = [str(item).strip() for item in (manual.get("manual_places") or []) if str(item).strip()]
    profile["manual_relationships"] = [
        str(item).strip() for item in (manual.get("manual_relationships") or []) if str(item).strip()
    ]
    profile["contradictions"] = detect_profile_contradictions(profile)
    return profile


def detect_profile_contradictions(profile: Dict[str, Any]) -> List[Dict[str, str]]:
    """检查已保存章节里明显的关系冲突（同一人同一关系指向不同对象）。"""
    by_pair: Dict[Tuple[str, str], str] = {}
    issues: List[Dict[str, str]] = []
    for item in profile.get("relationships") or []:
        subject = str(item.get("subject") or "").strip()
        relation = _normalize_relation(str(item.get("relation") or "").strip())
        obj = str(item.get("object") or "").strip()
        if not (subject and relation and obj):
            continue
        key = (subject, relation)
        existing = by_pair.get(key)
        if existing and existing != obj:
            issues.append({
                "type": "relationship_conflict",
                "message": f"「{subject}」的「{relation}」在不同章节里分别写成「{existing}」和「{obj}」",
            })
        else:
            by_pair[key] = obj
    return issues[:20]


def merge_manual_fields(existing: Optional[Dict[str, Any]], payload: Dict[str, Any]) -> Dict[str, Any]:
    """把用户在「作品记忆」里编辑的字段合并到已有 profile。"""
    base = dict(existing or {})
    notes = payload.get("notes")
    if notes is not None:
        base["notes"] = str(notes).strip()[:2000]
    for field in ("manual_characters", "manual_places", "manual_relationships"):
        if field in payload and payload[field] is not None:
            raw = payload[field]
            if isinstance(raw, str):
                items = [line.strip() for line in raw.splitlines() if line.strip()]
            else:
                items = [str(item).strip() for item in raw if str(item).strip()]
            base[field] = items[:120]
    return base


def _relations_from_text(text: str) -> List[Tuple[str, str, str]]:
    found: List[Tuple[str, str, str]] = []
    for match in RELATION_A_DE_B_RE.finditer(str(text or "")):
        found.append((match.group(1), _normalize_relation(match.group(2)), match.group(3)))
    for match in RELATION_A_SHI_B_DE_RE.finditer(str(text or "")):
        found.append((match.group(2), _normalize_relation(match.group(3)), match.group(1)))
    return found


def check_work_memory_contradictions(
    source_text: str,
    draft: str,
    profile: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """简单确定性矛盾检查：关系被改写/张冠李戴、已知地点被替换。

    返回 [{code, message, fix}]，无冲突返回空列表。
    """
    if not profile:
        return []
    source = str(source_text or "")
    output = str(draft or "")
    if not source.strip() or not output.strip():
        return []

    issues: List[Dict[str, str]] = []

    # 1) 原文出现的关系，在润色稿里被改成别的对象或别的称谓
    source_relations = _relations_from_text(source)
    draft_relations = _relations_from_text(output)
    draft_by_subject_relation: Dict[Tuple[str, str], str] = {}
    draft_by_subject_object: Dict[Tuple[str, str], str] = {}
    for subject, relation, obj in draft_relations:
        draft_by_subject_relation.setdefault((subject, relation), obj)
        draft_by_subject_object.setdefault((subject, obj), relation)
    for subject, relation, obj in source_relations:
        new_obj = draft_by_subject_relation.get((subject, relation))
        if new_obj and new_obj != obj:
            issues.append({
                "code": "memory_contradiction",
                "message": f"人物关系与原文不一致：「{subject}」的「{relation}」原文是「{obj}」，润色稿写成了「{new_obj}」",
                "fix": f"按原文把关系改回「{subject}」的「{relation}」是「{obj}」，不要改写人物关系",
            })
            break
        new_relation = draft_by_subject_object.get((subject, obj))
        if new_relation and new_relation != relation:
            issues.append({
                "code": "memory_contradiction",
                "message": f"称谓与原文不一致：「{subject}」与「{obj}」原文是「{relation}」，润色稿写成了「{new_relation}」",
                "fix": f"把「{subject}」与「{obj}」的称谓改回原文的「{relation}」",
            })
            break

    # 2) 已知地点被替换：原文有地点 A，润色稿删掉 A 却出现原文没有的已知地点 B
    known_places = {str(item.get("name")) for item in (profile.get("places") or []) if item.get("name")}
    known_places |= {str(item) for item in (profile.get("manual_places") or []) if str(item).strip()}
    if known_places:
        source_places = {place for place in known_places if place in source}
        draft_places = {place for place in known_places if place in output}
        missing = source_places - draft_places
        added = draft_places - source_places
        if missing and added:
            issues.append({
                "code": "memory_place_conflict",
                "message": f"地点与原文不一致：原文提到「{'、'.join(sorted(missing))}」，润色稿换成了「{'、'.join(sorted(added))}」",
                "fix": f"地点按原文保留「{'、'.join(sorted(missing))}」，不要替换成其他已知地点",
            })
    return issues


def build_memory_prompt(profile: Optional[Dict[str, Any]], query_text: str = "", max_chars: int = 900) -> str:
    """生成注入润色提示词的【作品记忆】文本；与当前段相关的人物/地点优先。"""
    if not profile:
        return ""
    query = str(query_text or "")
    characters = list(profile.get("characters") or [])
    places = list(profile.get("places") or [])
    relationships = list(profile.get("relationships") or [])
    manual_characters = list(profile.get("manual_characters") or [])
    manual_places = list(profile.get("manual_places") or [])
    manual_relationships = list(profile.get("manual_relationships") or [])
    if not (characters or places or relationships or manual_characters or manual_places or manual_relationships
            or profile.get("chapter_summaries") or profile.get("notes")):
        return ""

    mentioned_chars = [item["name"] for item in characters if item.get("name") and item["name"] in query]
    mentioned_chars += [name for name in manual_characters if name in query and name not in mentioned_chars]
    mentioned_places = [item["name"] for item in places if item.get("name") and item["name"] in query]
    mentioned_places += [name for name in manual_places if name in query and name not in mentioned_places]

    lines = ["【作品记忆】（来自已保存章节，仅用于保持人物、地点、称谓一致；不要照抄记忆原文）"]
    if mentioned_chars:
        lines.append(f"本段涉及人物：{'、'.join(mentioned_chars[:8])}（人名必须原样保留，不得替换成代词或近义词）")
    if mentioned_places:
        lines.append(f"本段涉及地点：{'、'.join(mentioned_places[:6])}（地点必须原样保留）")

    def char_label(item: Dict[str, Any]) -> str:
        name = str(item.get("name") or "")
        extra = []
        if item.get("aliases"):
            extra.append("别名：" + "、".join(str(alias) for alias in item["aliases"][:2]))
        if item.get("first_chapter"):
            extra.append(f"首见：{item['first_chapter']}")
        return name + (f"（{'；'.join(extra)}）" if extra else "")

    ordered_chars = sorted(
        characters,
        key=lambda item: (0 if item.get("name") in mentioned_chars else 1, -int(item.get("mentions") or 0)),
    )
    if ordered_chars:
        lines.append("主要人物：" + "、".join(char_label(item) for item in ordered_chars[:12]))
    if manual_characters:
        lines.append("补充人物：" + "、".join(manual_characters[:12]))
    ordered_places = sorted(
        places,
        key=lambda item: (0 if item.get("name") in mentioned_places else 1, -int(item.get("mentions") or 0)),
    )
    if ordered_places:
        lines.append("地点：" + "、".join(str(item.get("name")) for item in ordered_places[:10]))
    if manual_places:
        lines.append("补充地点：" + "、".join(manual_places[:10]))
    relation_lines = []
    for item in relationships[:12]:
        relation_lines.append(f"{item.get('subject')}—{item.get('relation')}—{item.get('object')}")
    if relation_lines:
        lines.append("人物关系：" + "；".join(relation_lines))
    if manual_relationships:
        lines.append("补充关系：" + "；".join(manual_relationships[:10]))

    summaries = list(profile.get("chapter_summaries") or [])[-3:]
    if summaries:
        lines.append("最近章节摘要：")
        for item in summaries:
            lines.append(f"- {item.get('title')}：{item.get('summary')}")
    notes = str(profile.get("notes") or "").strip()
    if notes:
        lines.append(f"作者补充设定（必须遵守）：{notes[:300]}")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text
