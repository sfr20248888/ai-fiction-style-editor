"""文风优先检索：按“文笔像不像”而不是“内容像不像”挑选参考片段。

核心思路：
1. 给每个风格算一份文风画像（平均句长、短句比例、对话占比、标点密度、口语词密度）；
2. 把当前段落分成对话/动作/叙述三类场景，优先找同场景的风格样例；
3. 候选片段按“风格质心贴合度 + 文风画像贴合度 + 场景匹配度”综合打分；
4. 对和原文共享专有名词、大段重复词句的候选扣分，避免诱导模型照抄内容；
5. 选择时去掉近似重复片段，并限制同一本书的占比。
"""

import hashlib
import math
import random
import re
from typing import Any, Dict, Iterable, List, Optional

import jieba.posseg as pseg
import numpy as np

DIALOGUE_RE = re.compile(r"[“\"]([^”\"]+)[”\"]")
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?…\n]+")
WHITESPACE_RE = re.compile(r"\s+")

SCENE_DIALOGUE = "dialogue"
SCENE_ACTION = "action"
SCENE_NARRATION = "narration"

# 结构化文风卡的提示词版本；版本变化时缓存哈希变化，旧格式风格卡会自动重新生成
STYLE_CARD_PROMPT_VERSION = "v4_concise"

ACTION_WORDS = (
    "动手", "打斗", "交手", "挥拳", "一拳", "一脚", "出拳", "抬脚", "踹", "踢",
    "扑向", "冲上", "冲向", "冲进", "闯进", "闪身", "躲开", "躲闪", "跃起", "跳起",
    "抓住", "推开", "拉开", "拽", "摔", "撞", "砸", "劈", "砍", "刺", "挥刀", "拔剑",
    "拔出", "举起", "扔", "砸向", "扫向", "横扫", "大喝", "怒吼", "吼道", "喊道",
    "追赶", "逃跑", "追击", "攻击", "防御", "格挡", "出招", "看招", "拳风", "刀光",
    "剑影", "尘土飞扬",
)
COLLOQUIAL_WORDS = (
    "吧", "呢", "啊", "呀", "嘛", "呗", "咋", "啥", "哩", "喽", "哟", "哼", "哈哈",
    "嘿嘿", "哎呀", "哎哟", "得了", "行吧", "好吧", "咋回事", "啥事", "啥玩意儿",
)

FEATURE_FLOORS = {
    "avg_sentence_len": 8.0,
    "short_sentence_ratio": 0.15,
    "dialogue_ratio": 0.15,
    "comma_density": 0.03,
    "exclaim_density": 0.02,
    "ellipsis_density": 0.02,
    "colloquial_density": 0.02,
}

SCENE_MATCH = {
    (SCENE_DIALOGUE, SCENE_DIALOGUE): 1.0,
    (SCENE_ACTION, SCENE_ACTION): 1.0,
    (SCENE_NARRATION, SCENE_NARRATION): 1.0,
    (SCENE_DIALOGUE, SCENE_NARRATION): 0.45,
    (SCENE_NARRATION, SCENE_DIALOGUE): 0.45,
    (SCENE_ACTION, SCENE_NARRATION): 0.45,
    (SCENE_NARRATION, SCENE_ACTION): 0.45,
    (SCENE_DIALOGUE, SCENE_ACTION): 0.2,
    (SCENE_ACTION, SCENE_DIALOGUE): 0.2,
}

ENTITY_FLAGS_PREFIX = ("nr", "ns")
ENTITY_FLAGS = {"nz", "nt", "nw"}


def text_features(text: str) -> Dict[str, float]:
    """统计一段文字的“文笔指纹”，全部是写法层面的特征，不看具体内容。"""
    compact = WHITESPACE_RE.sub("", str(text or ""))
    total = len(compact)
    if total == 0:
        return {
            "total": 0.0,
            "sentence_count": 0.0,
            "avg_sentence_len": 0.0,
            "short_sentence_ratio": 0.0,
            "dialogue_ratio": 0.0,
            "comma_density": 0.0,
            "exclaim_density": 0.0,
            "ellipsis_density": 0.0,
            "colloquial_density": 0.0,
        }
    sentences = [
        part.strip()
        for part in SENTENCE_SPLIT_RE.split(str(text or ""))
        if WHITESPACE_RE.sub("", part)
    ]
    sentence_count = max(len(sentences), 1)
    dialogue_chars = sum(len(match) for match in DIALOGUE_RE.findall(compact))
    return {
        "total": float(total),
        "sentence_count": float(sentence_count),
        "avg_sentence_len": total / sentence_count,
        "short_sentence_ratio": sum(1 for part in sentences if len(part) <= 12) / sentence_count,
        "dialogue_ratio": min(dialogue_chars / total, 1.0),
        "comma_density": (compact.count("，") + compact.count(",")) / total,
        "exclaim_density": sum(compact.count(char) for char in "！!？?") / total,
        "ellipsis_density": sum(compact.count(char) for char in "…—") / total,
        "colloquial_density": sum(compact.count(word) for word in COLLOQUIAL_WORDS) / total,
    }


def detect_scene(text: str, features: Optional[Dict[str, float]] = None) -> str:
    """粗略判断段落属于对话、动作还是叙述场景，用于挑选同类型样例。"""
    stats = features or text_features(text)
    total = max(float(stats.get("total") or 0.0), 1.0)
    dialogue_ratio = float(stats.get("dialogue_ratio") or 0.0)
    if dialogue_ratio >= 0.28 or (dialogue_ratio >= 0.18 and total <= 120):
        return SCENE_DIALOGUE
    compact = WHITESPACE_RE.sub("", str(text or ""))
    action_hits = sum(compact.count(word) for word in ACTION_WORDS)
    if action_hits >= 2 and action_hits / total >= 0.02:
        return SCENE_ACTION
    return SCENE_NARRATION


def scene_match_score(source_scene: str, candidate_scene: str) -> float:
    return SCENE_MATCH.get((source_scene, candidate_scene), 0.3)


def build_style_profile(texts: Iterable[str]) -> Dict[str, float]:
    """把风格库里的片段统计成一份平均文风画像。"""
    features = [text_features(text) for text in texts if str(text or "").strip()]
    if not features:
        return {}
    keys = (
        "avg_sentence_len",
        "short_sentence_ratio",
        "dialogue_ratio",
        "comma_density",
        "exclaim_density",
        "ellipsis_density",
        "colloquial_density",
    )
    return {
        key: round(sum(item[key] for item in features) / len(features), 4)
        for key in keys
    }


def feature_profile_similarity(features: Dict[str, float], profile: Dict[str, float]) -> float:
    """候选片段和风格平均画像有多接近，越接近越典型。"""
    if not profile:
        return 0.5
    scores = []
    for key, floor in FEATURE_FLOORS.items():
        target = float(profile.get(key) or 0.0)
        actual = float(features.get(key) or 0.0)
        scale = max(abs(target), floor)
        scores.append(max(0.0, 1.0 - abs(actual - target) / scale))
    return sum(scores) / len(scores) if scores else 0.5


def describe_style_profile(profile: Dict[str, float]) -> str:
    """把文风画像转成一句给大模型看的要求。"""
    if not profile:
        return ""
    parts: List[str] = []
    avg_len = float(profile.get("avg_sentence_len") or 0.0)
    if avg_len > 0:
        parts.append(f"平均句长约 {avg_len:.0f} 字")
    short_ratio = float(profile.get("short_sentence_ratio") or 0.0)
    if short_ratio >= 0.45:
        parts.append("短句较多")
    elif short_ratio <= 0.2:
        parts.append("长句较多")
    else:
        parts.append("长短句结合")
    dialogue = float(profile.get("dialogue_ratio") or 0.0)
    if dialogue >= 0.3:
        parts.append("对话占比高")
    elif dialogue >= 0.1:
        parts.append("有适量对话")
    else:
        parts.append("以叙述为主")
    colloquial = float(profile.get("colloquial_density") or 0.0)
    if colloquial >= 0.03:
        parts.append("口语词和语气词较多")
    elif colloquial >= 0.012:
        parts.append("略带口语")
    if float(profile.get("exclaim_density") or 0.0) >= 0.03:
        parts.append("感叹句或问句较多")
    if float(profile.get("ellipsis_density") or 0.0) >= 0.015:
        parts.append("常用省略号或破折号")
    if float(profile.get("comma_density") or 0.0) >= 0.07:
        parts.append("句中停顿较多")
    return "文风特征：" + "，".join(parts) + "。"


def shingle_hashes(text: str, size: int = 4) -> frozenset:
    compact = WHITESPACE_RE.sub("", str(text or ""))
    if not compact:
        return frozenset()
    if len(compact) < size:
        return frozenset({hash(compact)})
    return frozenset(hash(compact[index:index + size]) for index in range(len(compact) - size + 1))


def shingle_jaccard(left: frozenset, right: frozenset) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    union = len(left) + len(right) - intersection
    return intersection / union if union > 0 else 0.0


def _near_duplicate(left: frozenset, right: frozenset, threshold: float = 0.8) -> bool:
    if not left or not right:
        return False
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    if len(smaller) / len(larger) < 0.5:
        return False
    intersection = len(smaller & larger)
    if not intersection:
        return False
    union = len(smaller) + len(larger) - intersection
    return union > 0 and intersection / union >= threshold


def extract_entities(text: str) -> set:
    """提取人名、地名、机构名等专有名词，用来判断候选是否在“抄内容”。"""
    entities = set()
    for word, flag in pseg.cut(str(text or "")):
        word = word.strip()
        if len(word) < 2:
            continue
        if flag in ENTITY_FLAGS or any(flag.startswith(prefix) for prefix in ENTITY_FLAGS_PREFIX):
            entities.add(word)
    return entities


def score_style_candidates(
    query: str,
    entries: List[Dict[str, Any]],
    centroid: np.ndarray,
    profile_features: Dict[str, float],
    vectors: Optional[np.ndarray] = None,
    prefilter_limit: int = 200,
) -> List[Dict[str, Any]]:
    """给风格库候选片段打“文风优先”综合分。

    大风格库（几千条）下不再遍历所有片段做重复度/专有名词检测：
    先用向量化的风格贴合度、文风画像贴合度、场景匹配度粗排，
    只对靠前的候选计算 shingle 重叠与专有名词扣分，避免检索变慢和内存膨胀。
    """
    if not entries:
        return []
    source_features = text_features(query)
    source_scene = detect_scene(query, source_features)
    source_shingles = shingle_hashes(query)
    source_entities = extract_entities(query)

    total_entries = len(entries)
    if vectors is not None:
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        style_fits = matrix @ np.asarray(centroid, dtype="float32").reshape(-1)
    else:
        style_fits = np.asarray([
            float(np.dot(np.asarray(entry["vector"], dtype="float32").reshape(-1), centroid))
            for entry in entries
        ], dtype="float32")

    feature_fits = np.asarray([
        float(entry.get("feature_fit"))
        if entry.get("feature_fit") is not None
        else feature_profile_similarity(entry["features"], profile_features)
        for entry in entries
    ], dtype="float32")
    scene_matches = np.asarray([
        scene_match_score(source_scene, entry["scene"])
        for entry in entries
    ], dtype="float32")

    low = float(np.min(style_fits)) if total_entries else 0.0
    high = float(np.max(style_fits)) if total_entries else 0.0
    span = high - low
    if span > 1e-6:
        fit_norms = (style_fits - low) / span
    else:
        fit_norms = np.full(total_entries, 0.5, dtype="float32")

    base_scores = 0.45 * fit_norms + 0.25 * feature_fits + 0.30 * scene_matches

    prefilter = max(int(prefilter_limit or 200), 1)
    if total_entries <= prefilter:
        candidate_indices = list(range(total_entries))
    else:
        top_indices = np.argpartition(base_scores, -prefilter)[-prefilter:]
        candidate_indices = {int(index) for index in top_indices}
        # 粗排靠前里也必须带上同场景候选，避免被整体风格分挤掉
        exact_indices = np.where(scene_matches >= 0.999)[0]
        if len(exact_indices) > 0:
            exact_limit = min(60, len(exact_indices))
            if len(exact_indices) > exact_limit:
                exact_scores = base_scores[exact_indices]
                chosen = exact_indices[np.argpartition(exact_scores, -exact_limit)[-exact_limit:]]
            else:
                chosen = exact_indices
            candidate_indices.update(int(index) for index in chosen)
        candidate_indices = list(candidate_indices)

    scored: List[Dict[str, Any]] = []
    for index in candidate_indices:
        entry = entries[index]
        text = entry["text"]
        shingles = shingle_hashes(text)
        copy_overlap = shingle_jaccard(source_shingles, shingles)
        entity_overlap = sum(1 for entity in source_entities if entity in text)
        penalty = min(0.25, 0.08 * entity_overlap)
        if copy_overlap >= 0.35:
            penalty += min(0.45, (copy_overlap - 0.35) * 1.2)
        fit_norm = float(fit_norms[index])
        feature_fit = float(feature_fits[index])
        scene_match = float(scene_matches[index])
        score = 0.45 * fit_norm + 0.25 * feature_fit + 0.30 * scene_match - penalty
        scored.append({
            "id": entry.get("id"),
            "text": text,
            "source": entry.get("source") or "未知来源",
            "shingles": shingles,
            "style_fit": round(float(style_fits[index]), 4),
            "style_fit_norm": round(fit_norm, 4),
            "feature_fit": round(feature_fit, 4),
            "scene": entry["scene"],
            "scene_match": round(scene_match, 4),
            "copy_overlap": round(copy_overlap, 4),
            "entity_overlap": entity_overlap,
            "score": round(max(0.0, min(1.0, score)), 4),
        })
    return scored


def select_style_candidates(
    scored: List[Dict[str, Any]],
    k: int,
    source_scene: Optional[str] = None,
    diversify: bool = True,
    query: Optional[str] = None,
    top_window: float = 0.05,
    max_window: int = 20,
) -> List[Dict[str, Any]]:
    """按分数挑选：同场景优先、去掉近似重复、限制同一本书的占比。

    风格库很大时，最高分的两条往往在所有段落里反复出现。这里在“分数非常接近”的
    前几名里按 query 做确定性轮换，既保持高质量，又让不同段落看到更丰富的风格样例。
    diversify 参数保留兼容；文风优先模式下的 query 轮换本身是确定性的。
    """
    if not scored or k <= 0:
        return []
    ranked = sorted(
        scored,
        key=lambda item: (float(item.get("score") or 0.0), float(item.get("style_fit") or 0.0)),
        reverse=True,
    )
    if source_scene:
        exact = [item for item in ranked if item.get("scene") == source_scene]
        others = [item for item in ranked if item.get("scene") != source_scene]
        if exact:
            ranked = exact + others
    # query 轮换是确定性的（同一 query 永远得到同一结果），即使 diversify=False 也能让
    # 不同段落看到更丰富的近似高分样例；首位仍固定为最高分，其余在近似分窗口内轮换。
    if query and len(ranked) > k:
        top_score = float(ranked[0].get("score") or 0.0)
        window = [
            item for item in ranked[:max(int(max_window), 1)]
            if float(item.get("score") or 0.0) >= top_score - float(top_window)
        ]
        if len(window) > 1:
            anchor = window[0]
            rest = window[1:]
            seed = int.from_bytes(hashlib.md5(str(query).encode("utf-8")).digest()[:8], "big")
            random.Random(seed).shuffle(rest)
            window = [anchor] + rest
            window_ids = {id(item) for item in window}
            ranked = window + [item for item in ranked if id(item) not in window_ids]

    books = {item.get("source") or "未知来源" for item in ranked}
    per_book_cap = max(1, int(math.ceil(k / max(len(books), 1))))

    selected: List[Dict[str, Any]] = []
    selected_shingles: List[frozenset] = []
    selected_ids = set()
    book_counts: Dict[str, int] = {}
    overflow_book: List[tuple] = []
    overflow_copy: List[tuple] = []

    for item in ranked:
        if len(selected) >= k:
            break
        item_id = item.get("id")
        if item_id in selected_ids:
            continue
        shingles = item.get("shingles") or shingle_hashes(item.get("text", ""))
        if any(_near_duplicate(shingles, existing) for existing in selected_shingles):
            continue
        if float(item.get("copy_overlap") or 0.0) >= 0.65:
            overflow_copy.append((item, shingles))
            continue
        book = item.get("source") or "未知来源"
        if book_counts.get(book, 0) >= per_book_cap:
            overflow_book.append((item, shingles))
            continue
        selected.append(item)
        selected_shingles.append(shingles)
        selected_ids.add(item_id)
        book_counts[book] = book_counts.get(book, 0) + 1

    if len(selected) < k:
        for item, shingles in overflow_book:
            if len(selected) >= k:
                break
            if item.get("id") in selected_ids:
                continue
            if any(_near_duplicate(shingles, existing) for existing in selected_shingles):
                continue
            selected.append(item)
            selected_shingles.append(shingles)
            selected_ids.add(item.get("id"))

    if len(selected) < k:
        for item, shingles in overflow_copy:
            if len(selected) >= k:
                break
            if item.get("id") in selected_ids:
                continue
            if any(_near_duplicate(shingles, existing) for existing in selected_shingles):
                continue
            selected.append(item)
            selected_shingles.append(shingles)
            selected_ids.add(item.get("id"))

    return selected


def select_style_exemplars(
    entries: List[Dict[str, Any]],
    centroid: np.ndarray,
    limit: int = 8,
) -> List[str]:
    """挑选最能代表该风格、且彼此不重复的样例，用于生成文风说明书。"""
    scored = []
    for entry in entries:
        vector = np.asarray(entry["vector"], dtype="float32").reshape(-1)
        scored.append((float(np.dot(vector, centroid)), entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    chosen: List[str] = []
    chosen_shingles: List[frozenset] = []
    for _, entry in scored:
        if len(chosen) >= limit:
            break
        shingles = entry.get("shingles") or shingle_hashes(entry.get("text", ""))
        if any(_near_duplicate(shingles, existing) for existing in chosen_shingles):
            continue
        chosen.append(entry["text"])
        chosen_shingles.append(shingles)
    return chosen


def build_style_card_prompt(
    style_name: str,
    profile: Dict[str, float],
    exemplar_texts: List[str],
) -> str:
    """组装“文风说明书”生成提示词。"""
    description = describe_style_profile(profile)
    blocks = []
    for index, text in enumerate(exemplar_texts, 1):
        snippet = str(text or "").strip()
        if len(snippet) > 260:
            snippet = snippet[:260] + "…"
        blocks.append(f"样例{index}：\n{snippet}")
    joined = "\n\n".join(blocks)
    return f"""你是资深文学编辑。请根据下面的风格样例，总结这个风格的“结构化文风卡”，用于指导作者润色小说。

风格名称：{style_name}
{description}

风格样例：
{joined}

要求：
1. 只总结“怎么写”：句式长短、节奏、用词习惯、标点与语气、对话写法、常用修辞、叙述视角；不要总结剧情、人物、地点，不要引用样例中的人名、地名和具体情节。
2. 按下面 7 个维度逐项输出，每个维度固定包含三行，每行只写一句短句、不要展开：
   - 特征：可执行、可检查的写法要点（不超过 30 字）
   - 原文证据：从样例中摘 1 条干净短语或短句（不超过 20 字；只引写法证据，不引剧情，不要整段照抄；遇到样例人名、地名一律用“某人/某地”代替；不要摘含粗口、脏话、方言或固定口头禅的句子）
   - 避免：这个风格不要写成什么样（不超过 20 字）
   7 个维度固定为：用词、句式、语气、叙事、对话、修辞、节奏与排版。
3. 7 个维度之后，单独写【招牌手法】：列出该风格最鲜明、最区别于普通网文的 3~4 条手法（每条一句话，例如内心吐槽、夸张荒诞的日常类比、对话抬杠接梗、冷幽默神转折、短句碎句节奏等，按样例实际特点写），并说明这些手法可用于还原风格，但不能照搬样例的人物、地名、剧情与具体意象。
4. 允许并鼓励还原该风格的风格性修辞（夸张、吐槽、反讽、冷幽默等）；同时提醒：不要堆砌粗口、脏话、方言词或固定口头禅，不要为了贴近风格新增原文没有的剧情、人物关系与设定，也不要照抄样例的具体意象。
5. 卡片里不要写出任何具体粗口词、脏话、方言词或固定口头禅，也不要把“美滋滋”“乐呵呵”这类单个高频词写成必须使用的招牌词；只概括用词风格即可。
6. 总字数控制在 550~800 字，宁短勿长。
7. 只输出结构化文风卡正文，不要寒暄、不要解释、不要 Markdown 代码块。按以下固定标题顺序输出：
【用词】【句式】【语气】【叙事】【对话】【修辞】【节奏与排版】【招牌手法】【边界】
"""


def allocate_style_quotas(normalized_weights: Dict[str, float], total_k: int) -> Dict[str, int]:
    """多风格名额分配：最大余数法，并避免占比不低于 10% 的小风格被取整吃掉。"""
    styles = [style for style, weight in normalized_weights.items() if float(weight) > 0]
    if not styles or total_k <= 0:
        return {}
    total_k = int(total_k)
    raw = {style: total_k * float(normalized_weights[style]) for style in styles}
    quotas = {style: int(raw[style]) for style in styles}
    remainder = total_k - sum(quotas.values())
    if remainder > 0:
        order = sorted(
            styles,
            key=lambda style: (raw[style] - quotas[style], -float(normalized_weights[style])),
            reverse=True,
        )
        for style in order[:remainder]:
            quotas[style] += 1
    if total_k >= len(styles):
        for style in styles:
            if quotas[style] > 0 or float(normalized_weights[style]) < 0.1:
                continue
            donors = [donor for donor in styles if quotas[donor] > 1]
            if not donors:
                break
            donor = max(
                donors,
                key=lambda item: (quotas[item], float(normalized_weights[item])),
            )
            quotas[donor] -= 1
            quotas[style] += 1
    return quotas
