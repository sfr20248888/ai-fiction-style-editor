"""评测指标。

约束类指标为纯规则实现（仅依赖标准库），语义/风格信号按需懒加载引擎模型。
风格信号来自项目自身分类器，只能作为弱信号观察趋势，不能作为唯一裁判。
"""

import difflib
import hashlib
import re
import unicodedata
from typing import Any, Dict, List, Optional

# 默认禁用词：只收「建库语料（raw_corpus）零命中」的 AI/网文套话。
# 依据：这些词在鲁迅、老舍及四大名著语料中出现 0 次，属于模型自带腔调而非目标风格词汇；
# 语料中高频出现的正常词（不禁 64、瞬间 4、顿时 1、仿佛 159、似乎 218、忽然 425、心中 728）
# 一律不列入，避免误伤目标风格本身。任务可用 constraints.forbidden_terms 覆盖。
DEFAULT_FORBIDDEN_TERMS = [
    "心中一紧",
    "心中一沉",
    "心中五味杂陈",
    "五味杂陈",
    "思绪万千",
    "心乱如麻",
    "眼神一凛",
    "眼神闪过",
    "瞳孔一缩",
    "嘴角勾起",
    "嘴角微扬",
    "冷笑一声",
    "意味深长",
    "不可置信",
    "空气仿佛凝固",
    "莫名的",
]

_WHITESPACE_RE = re.compile(r"\s+")

# 「照抄」判定的最小原文长度：短于该长度的段落（多为一两句短对白）本身可改空间很小，
# 原样交回未必是偷懒，因此不做改动率拦截，避免短句被误判成 near_copy。
# 注意：该豁免只服务于评测/测试；用户实际使用时，某段改不改由整章页每段的勾选决定。
NEAR_COPY_MIN_LENGTH = 15

# 实体别名白名单：只收「信息无损」的变体，用于消除同音异体字、叠字、虚词脱落造成的假阳性。
# 判定原则：读者读到的指称对象没有变化。
#   羼水 → 掺水/搀水        同音异体字（羼为生僻字）
#   钞钞书 → 钞书/抄书      原文叠字，模型常去重
#   花白的胡子 → 花白胡子/胡须/胡子   虚词脱落、简称
#   后影 → 背影             近义指称同一对象（五四时期用词）
#   曲尺形的大柜台 → 大柜台/柜台      修饰语脱落，但指称对象未变
#   破棉背心 → 棉背心/背心   修饰语脱落，但指称对象未变
# 会丢信息的改写一律不收，仍计为严格缺失，以便暴露问题。
# 全角/半角（如 Ｓ门 → S门）由 NFKC 归一化自动处理，无需登记。
# 任务可用 constraints.entity_aliases 追加或覆盖。
DEFAULT_ENTITY_ALIASES: Dict[str, List[str]] = {
    "羼水": ["掺水", "搀水"],
    "钞钞书": ["钞书", "抄书"],
    "花白的胡子": ["花白胡子", "花白的胡须", "胡须", "胡子"],
    "后影": ["背影"],
    "曲尺形的大柜台": ["大柜台", "柜台"],
    "破棉背心": ["棉背心", "背心"],
}

# 高危新增实体词：亲属称谓、旧式头衔与身份词。原文没有、润色稿却凭空出现时，
# 说明模型为了贴近名著语料补了不存在的人物/关系（如把办公室场景里的评语改写成
# 「母亲在老爷面前」）。只收这类高置信词，不做通用命名实体识别，避免把普通
# 修辞词误判成新人物；任务可用 constraints.allowed_new_entities 放行特例。
NEW_ENTITY_TERMS: List[str] = [
    "母亲", "父亲", "妈妈", "爸爸", "爷爷", "奶奶", "外婆", "外公",
    "叔叔", "阿姨", "舅舅", "姑姑", "哥哥", "姐姐", "弟弟", "妹妹",
    "妻子", "丈夫", "老婆", "老公", "儿子", "女儿", "孩子", "孩童",
    "老爷", "夫人", "太太", "先生", "小姐", "公子", "姑娘", "丫鬟",
    "少爷", "掌柜", "老板", "老夫人", "老太太", "师父", "师傅",
]

NEW_ENTITY_ALIASES: Dict[str, List[str]] = {
    "母亲": ["妈妈", "娘", "娘亲", "老妈", "娘亲"],
    "妈妈": ["母亲", "娘", "娘亲", "老妈"],
    "父亲": ["爸爸", "爹", "爹娘", "老爸"],
    "爸爸": ["父亲", "爹", "爹娘", "老爸"],
    "老爷": ["主人", "东家", "当家的"],
    "夫人": ["太太", "娘子"],
    "太太": ["太太", "夫人"],
    "孩子": ["孩童", "孩子们", "小孩", "儿女", "孩儿"],
    "孩童": ["孩子", "孩子们", "小孩", "孩儿"],
    "公子": ["少爷", "公子哥"],
    "少爷": ["公子", "少东家"],
    "姑娘": ["小姐", "女孩子"],
    "小姐": ["姑娘"],
    "丫鬟": ["丫头", "婢女"],
    "掌柜": ["老板", "掌柜的", "东家", "主人"],
    "老板": ["掌柜", "掌柜的", "东家", "主人"],
    "师父": ["师傅"],
    "师傅": ["师父"],
}


def find_new_entities(
    original: Any,
    output: Any,
    allowed: Optional[List[Any]] = None,
    aliases: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """找出润色稿中新增的、原文没有的人物/称谓。

    判定以原文为基准：只要该词本身或它的同义称谓/别名出现在原文中，就放行；
    任务级 constraints.entity_aliases 也可以补充等价称谓。这样原文本来就有
    “妈妈/周老爷/主人”等角色时，输出写成“母亲/老爷/掌柜”不会被误删。
    """
    original_norm = normalize_for_match(original)
    output_norm = normalize_for_match(output)
    allowed_norm = {normalize_for_match(item) for item in (allowed or []) if str(item).strip()}
    extra_aliases = aliases or {}
    added: List[str] = []
    for term in NEW_ENTITY_TERMS:
        term_norm = normalize_for_match(term)
        if not term_norm or term_norm not in output_norm:
            continue
        if term_norm in original_norm or term_norm in allowed_norm:
            continue
        variants = list(NEW_ENTITY_ALIASES.get(term, []))
        # 任务级 aliases 既可能把 term 作为键，也可能把 term 放在别的键的别名列表里
        for key, values in extra_aliases.items():
            key_norm = normalize_for_match(key)
            value_norms = [normalize_for_match(item) for item in (values or [])]
            if key_norm == term_norm:
                variants.extend(values or [])
            elif term_norm in value_norms:
                variants.append(key)
        alias_norms = [normalize_for_match(item) for item in variants]
        if any(alias and alias in original_norm for alias in alias_norms):
            continue
        if any(term_norm in existing or existing in term_norm for existing in
               [normalize_for_match(item) for item in added]):
            continue
        added.append(term)
    return added


def normalize_text(text: Any) -> str:
    """去掉全部空白（含全角空格与换行），用于长度统计与泄漏检测。"""
    return _WHITESPACE_RE.sub("", str(text or ""))


def normalize_for_match(text: Any) -> str:
    """匹配专用归一化：NFKC + 去空白 + 大小写折叠。

    NFKC 把全角字符折叠为半角（Ｓ→S、！→!），并统一兼容字形，
    因此「Ｓ门」与「S门」视为同一实体。注意：长度统计仍用 normalize_text，
    口径不变；本函数只用于子串匹配。
    """
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return _WHITESPACE_RE.sub("", normalized).casefold()


def text_digest(text: Any) -> str:
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def char_count(text: Any) -> int:
    return len(normalize_text(text))


def length_ratio(original: Any, output: Any) -> float:
    base = char_count(original)
    if not base:
        return 0.0
    return round(char_count(output) / base, 4)


def check_constraints(task: Dict[str, Any], output: Any) -> Dict[str, Any]:
    """规则化约束检查：字数比区间、必须保留实体、新增禁用词。

    实体匹配分两级（均在 NFKC 归一化后做子串匹配）：
      - 严格：实体必须原样出现；
      - 宽松：允许命中 DEFAULT_ENTITY_ALIASES / constraints.entity_aliases 中的等价变体。
    禁用词只统计「输出中有、原文没有」的新增命中；原文本身已包含的词属于目标风格
    的正常用词，只记录在 forbidden_inherited 中，不计入失败。
    """
    constraints = dict(task.get("constraints") or {})
    max_ratio = float(constraints.get("max_ratio", 1.3))
    min_ratio = float(constraints.get("min_ratio", 0.7))
    entities: List[str] = [str(item) for item in (constraints.get("preserve_entities") or []) if item]
    forbidden = constraints.get("forbidden_terms")
    if forbidden is None:
        forbidden = DEFAULT_FORBIDDEN_TERMS
    aliases = dict(DEFAULT_ENTITY_ALIASES)
    aliases.update(constraints.get("entity_aliases") or {})

    original_norm = normalize_for_match(task.get("text"))
    output_norm = normalize_for_match(output)
    ratio = length_ratio(task.get("text", ""), output)
    ratio_ok = min_ratio <= ratio <= max_ratio

    missing: List[str] = []
    missing_relaxed: List[str] = []
    alias_matched: List[str] = []
    for entity in entities:
        if normalize_for_match(entity) in output_norm:
            continue
        missing.append(entity)
        variants = [normalize_for_match(item) for item in aliases.get(entity, [])]
        if any(variant and variant in output_norm for variant in variants):
            alias_matched.append(entity)
        else:
            missing_relaxed.append(entity)

    entities_added = find_new_entities(
        task.get("text"),
        output,
        constraints.get("allowed_new_entities"),
        constraints.get("entity_aliases"),
    )
    allow_new_settings = bool(constraints.get("allow_new_settings"))

    hits = []
    inherited = []
    for term in forbidden:
        term_norm = normalize_for_match(term)
        if not term_norm or term_norm not in output_norm:
            continue
        if term_norm in original_norm:
            inherited.append(term)
        else:
            hits.append(term)

    # 改动率检查：防止「照抄原文」也能通过字数与相似度检查（实测出现过 40% 的题近乎照抄）。
    # 只对「跨书」任务生效：同书任务的原文本身就出自该风格的语料，原样返回未必是偷懒。
    # 原文短于 NEAR_COPY_MIN_LENGTH 时跳过：短句可改空间小，不该被判成照抄。
    max_similarity = float(constraints.get("max_rewrite_similarity", 0.95))
    rewrite_sim = rewrite_similarity(task.get("text", ""), output)
    # 运行时（Agent 门禁）与评测可以各自指定阈值：默认走评测口径，
    # tools.py 会显式传 near_copy_min_length=30，保持用户实际使用的原有严格度。
    min_copy_length = float(constraints.get("near_copy_min_length", NEAR_COPY_MIN_LENGTH))
    check_copy = (
        task.get("relation") != "in_book"
        and len(normalize_text(task.get("text", ""))) >= min_copy_length
    )
    near_copy = bool(check_copy and rewrite_sim is not None and rewrite_sim > max_similarity)

    return {
        "length_ratio": ratio,
        "max_ratio": max_ratio,
        "min_ratio": min_ratio,
        "ratio_ok": ratio_ok,
        "entities_total": len(entities),
        "entities_missing": missing,
        "entities_missing_relaxed": missing_relaxed,
        "entities_alias_matched": alias_matched,
        "entities_ok": not missing,
        "entities_ok_relaxed": not missing_relaxed,
        "entities_added": entities_added,
        "entities_added_ok": not entities_added or allow_new_settings,
        "entities_added_allowed": allow_new_settings,
        "creativity_level": constraints.get("creativity_level") or "",
        "forbidden_hits": hits,
        "forbidden_inherited": inherited,
        "forbidden_ok": not hits,
        "rewrite_similarity": rewrite_sim,
        "max_rewrite_similarity": max_similarity,
        "near_copy": near_copy,
        "passed": ratio_ok and not missing and (not entities_added or allow_new_settings) and not hits and not near_copy,
        "passed_relaxed": ratio_ok and not missing_relaxed and (not entities_added or allow_new_settings) and not hits and not near_copy,
    }


def rewrite_similarity(original: Any, output: Any) -> Optional[float]:
    """输出与原文字符级相似度（0~1）。越高说明改动越少，用于识别「几乎未改写」。"""
    source = normalize_text(original)
    target = normalize_text(output)
    if not source or not target:
        return None
    return round(difflib.SequenceMatcher(None, source, target).ratio(), 4)


def semantic_similarity(model_embed, original: Any, output: Any) -> Optional[float]:
    """原文与输出的 BGE 余弦相似度；输出为空时返回 None。"""
    if not str(output or "").strip():
        return None

    import numpy as np

    vectors = model_embed.encode([str(original), str(output)], normalize_embeddings=True)
    return round(float(np.dot(vectors[0], vectors[1])), 4)


def style_signal(engine, output: Any, target_style: str) -> Optional[Dict[str, Any]]:
    """分类器弱信号：预测风格、置信度、目标风格概率。不可作为唯一裁判。"""
    if not str(output or "").strip():
        return None

    predicted, confidence = engine.predict_paragraph_style(str(output))
    probability = None
    if hasattr(engine, "_target_style_probability"):
        try:
            probability = round(float(engine._target_style_probability(str(output), target_style)), 4)
        except Exception:
            probability = None

    return {
        "predicted_style": predicted,
        "confidence": round(float(confidence), 4),
        "target_style_probability": probability,
        "hit": predicted == target_style,
    }
