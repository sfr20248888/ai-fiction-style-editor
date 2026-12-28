import html
import json
import re
from collections import Counter

import jieba
import jieba.analyse
import numpy as np

CJK_RE = re.compile(r'[\u4e00-\u9fff]')
CONTROL_RE = re.compile(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]')
HTML_RE = re.compile(r'<(script|style)[\s\S]*?</\1>|<[^>]+>', re.I)
EMOJI_RE = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]')
PUNCT_RE = re.compile(r'[，。！？；：、,.!?;:]')
# 编码转换残渣。实测库里 99 条红楼梦语料把「。」整篇换成了「．」，是繁简/GBK 转换留下的；
# 反引号是 markdown 残留；行首落单的引号则是切片点切在句末引号后造成的。
FULLWIDTH_PERIOD_RE = re.compile(r'[．｡]')
BACKTICK_RE = re.compile(r'`')
LEADING_QUOTE_FRAGMENT_RE = re.compile(r'^[\s。”’」』]+')
# 中文语料里出现片假名基本是转码丢字（如「挽着シ儿」本该是「籫」），无法自动还原，只统计不改。
KANA_RE = re.compile(r'[\u30a1-\u30f6]')
# 正文开头混入的排版残留：孤立成行的章节号，以及「书名 + ·作者·」标题块。
CHAPTER_LINE_RE = re.compile(r'^[一二三四五六七八九十百千零〇0-9]{1,3}$')
AUTHOR_LINE_RE = re.compile(r'^[·・]\s*[\u4e00-\u9fff]{2,4}\s*[·・]$')
AD_RE = re.compile(
    r'(广告|推广|请收藏|最新网址|网址|www\.|https?://|QQ群|qq群|微信|扫码|盗版|本站|举报|章节错误|求书|加群)',
    re.I,
)
# 有些 txt/md 是排版文件，一段话被硬折成好几行（每行四十来字）。
# 这种文件直接按行过滤会把整本书当「太短」全丢掉，所以先按缩进把折行拼回段落。
INDENT_RE = re.compile(r'^[ \u3000]{2,}')
SENT_END_CHARS = "。！？…：；」』”』\"')）】"

STOPWORDS = {
    "一个", "一些", "一种", "不是", "就是", "没有", "这个", "那个", "我们", "他们", "你们",
    "自己", "已经", "还是", "这样", "那样", "因为", "所以", "但是", "如果", "可以", "不能",
    "什么", "怎么", "时候", "现在", "已经", "之后", "之前", "起来", "出来", "过来", "过去",
    "似乎", "可能", "忽然", "依然", "更加", "非常", "真的", "知道", "觉得", "看见", "听见",
    "对方", "这里", "那里", "这些", "那些", "然后", "并且", "以及", "只是", "一下", "一点",
}


def split_text_for_lib(raw_text):
    """切分长文本"""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=450, chunk_overlap=70,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    return splitter.split_text(raw_text)


def split_memory_text(text):
    """按 250 字一段、重叠 50 字切分小说记忆文本。"""
    if not text:
        return []

    text = str(text).strip()
    if not text:
        return []

    chunk_size = 250
    overlap = 50
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def encode_texts_batched(model_embed, texts, batch_size=50, normalize_embeddings=True):
    """分批编码文本，避免大文本一次性 encode 导致内存溢出。"""
    if batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    if not texts:
        return np.empty((0, 0), dtype="float32")

    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        vectors.append(model_embed.encode(batch, normalize_embeddings=normalize_embeddings))
    return np.vstack(vectors).astype("float32")


def strip_leading_header(text):
    """去掉正文开头混入的排版残留，返回 (新文本, 去掉了什么)。

    只处理两种真正无信息量的情况：
      ① 孤立成行的一小截章节号（「一」「六」「3」）；
      ② 「书名 / ·作者·」这种标题块，如「故乡 … ·鲁迅·」。
    判定很保守：标题块里的每一行都必须是短行，且必须找到署名的两点夹注，
    避免把正文开头的正常短句或对白当成标题删掉。
    """
    lines = str(text or "").splitlines()
    total = len(lines)
    if not total:
        return text, ""

    def next_content(start):
        while start < total and not lines[start].strip():
            start += 1
        return start

    index = next_content(0)
    removed = []

    if index < total and CHAPTER_LINE_RE.match(lines[index].strip()):
        removed.append(f"章节号「{lines[index].strip()}」")
        index = next_content(index + 1)

    author_at = -1
    for offset in range(5):
        position = index + offset
        if position >= total:
            break
        if AUTHOR_LINE_RE.match(lines[position].strip()):
            author_at = position
            break

    if author_at > index:
        block = [lines[position].strip() for position in range(index, author_at) if lines[position].strip()]
        if block and all(len(item) <= 15 for item in block):
            removed.append("标题块「" + " / ".join(block + [lines[author_at].strip()]) + "」")
            index = next_content(author_at + 1)

    if not removed:
        return text, ""
    return "\n".join(lines[index:]), "；".join(removed)


def repair_excerpt(line):
    """修掉编码转换残渣，返回 (修好的行, 各类修正计数)。只做信息无损的改动。"""
    fixes = {"fixed_periods": 0, "removed_backticks": 0, "stripped_quote_fragments": 0}

    line = str(line or "").strip()
    stripped = LEADING_QUOTE_FRAGMENT_RE.sub("", line)
    if stripped != line:
        fixes["stripped_quote_fragments"] = 1
        line = stripped

    periods = len(FULLWIDTH_PERIOD_RE.findall(line))
    if periods:
        line = FULLWIDTH_PERIOD_RE.sub("。", line)
        fixes["fixed_periods"] = periods

    backticks = len(BACKTICK_RE.findall(line))
    if backticks:
        line = BACKTICK_RE.sub("", line)
        fixes["removed_backticks"] = backticks

    return line, fixes


def reflow_wrapped_lines(text):
    """把被硬折行的排版文本拼回整段。

    只在「大部分行都短」时才动手，正常一行一段的 txt 原文不动。
    判定段落起点的依据是行首缩进：中文排版里新段落才缩进，折行是顶格的。
    """
    lines = str(text or "").splitlines()
    content = [line.strip() for line in lines if line.strip()]
    if len(content) < 20:
        return text
    short = sum(1 for line in content if len(line) <= 45)
    if short / len(content) < 0.6:
        return text

    paragraphs = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            paragraphs.append("")
            continue
        if not paragraphs or not paragraphs[-1] or INDENT_RE.match(line):
            paragraphs.append(stripped)
        elif paragraphs[-1][-1] in SENT_END_CHARS:
            # 上一行已经收句，说明是正常的分段，不拼
            paragraphs.append(stripped)
        else:
            paragraphs[-1] += stripped
    return "\n".join(paragraphs)


def clean_uploaded_text(raw_text):
    """ETL 清洗上传语料，返回清洗后文本和质量报告。"""
    report = {
        "raw_chars": len(raw_text),
        "raw_lines": len(raw_text.splitlines()),
        "removed_control_chars": 0,
        "removed_emoji": 0,
        "removed_html_tags": 0,
        "removed_ad_lines": 0,
        "removed_garbled_lines": 0,
        "removed_short_lines": 0,
        "reflowed_lines": 0,
        "split_long_paragraphs": 0,
        "fixed_periods": 0,
        "removed_backticks": 0,
        "stripped_quote_fragments": 0,
        "lines_with_kana": 0,
        "cjk_chars": 0,
        "final_chars": 0,
        "cjk_ratio": 0.0,
    }

    text = CONTROL_RE.sub("", raw_text)
    report["removed_control_chars"] = len(raw_text) - len(text)

    lines_before = len(text.splitlines())
    text = reflow_wrapped_lines(text)
    report["reflowed_lines"] = max(lines_before - len(text.splitlines()), 0)

    before = len(text)
    text = EMOJI_RE.sub("", text)
    report["removed_emoji"] = before - len(text)

    before = len(text)
    text = HTML_RE.sub("", text)
    text = html.unescape(text)
    report["removed_html_tags"] = before - len(text)

    kept = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        line, fixes = repair_excerpt(line)
        for key, value in fixes.items():
            report[key] += value
        if KANA_RE.search(line):
            report["lines_with_kana"] += 1

        if AD_RE.search(line):
            report["removed_ad_lines"] += 1
            continue

        compact = re.sub(r"\s+", "", line)
        if len(compact) < 50:
            report["removed_short_lines"] += 1
            continue

        cjk_count = len(CJK_RE.findall(compact))
        cjk_ratio = cjk_count / len(compact) if compact else 0.0
        if cjk_ratio < 0.5:
            report["removed_garbled_lines"] += 1
            continue

        if len(compact) > 500 and not PUNCT_RE.search(line):
            kept.extend(compact[i:i + 180] for i in range(0, len(compact), 180))
            report["split_long_paragraphs"] += 1
        else:
            kept.append(line)

    cleaned_text = "\n".join(kept)
    compact_clean = re.sub(r"\s+", "", cleaned_text)
    cjk_total = len(CJK_RE.findall(compact_clean))

    report["cjk_chars"] = cjk_total
    report["final_chars"] = len(compact_clean)
    report["cjk_ratio"] = round(cjk_total / len(compact_clean), 4) if compact_clean else 0.0
    report["removed_lines"] = (
        report["removed_ad_lines"]
        + report["removed_garbled_lines"]
        + report["removed_short_lines"]
    )
    report["quality_passed"] = bool(compact_clean)

    return cleaned_text, report


def analyze_style_terms(texts, top_n=30):
    """对风格库语料做 jieba 分词、TF-IDF 权重与词频统计。"""
    if not texts:
        return []

    corpus = " ".join(texts)
    counter = Counter()
    for token in jieba.lcut(corpus):
        token = token.strip()
        if len(token) < 2 or not token.isalpha() or token in STOPWORDS:
            continue
        counter[token] += 1

    weights = dict(jieba.analyse.extract_tags(corpus, topK=max(top_n * 2, 60), withWeight=True))
    ranked = sorted(counter.keys(), key=lambda word: (weights.get(word, 0.0), counter[word]), reverse=True)
    selected = [word for word in ranked if word in weights][:top_n]
    if len(selected) < top_n:
        selected += [word for word, _ in counter.most_common(top_n) if word not in selected]
    selected = selected[:top_n]

    return [
        {
            "word": word,
            "count": counter[word],
            "weight": round(float(weights.get(word, 0.0)), 4),
        }
        for word in selected
    ]


TFIDF_POS = ("ns", "n", "vn", "v", "a", "ad", "an")
TEXTRANK_POS = ("ns", "n", "vn", "v")


def _valid_keyword(word):
    return (
        isinstance(word, str)
        and len(word.strip()) >= 2
        and word.strip().isalpha()
        and word.strip() not in STOPWORDS
        and bool(CJK_RE.search(word.strip()))
    )


def _unique_keywords(words, limit):
    result = []
    for word in words:
        word = word.strip()
        if _valid_keyword(word) and word not in result:
            result.append(word)
        if len(result) >= limit:
            break
    return result


def _parse_portrait_response(raw, candidates):
    """解析 LLM 返回的 JSON，失败时退回算法候选词。"""
    if not raw:
        return None
    text = str(raw).strip()
    if not text or text.startswith("【"):
        return None

    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    data = None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                data = json.loads(match.group(0))
            except (ValueError, TypeError):
                return None
    if not isinstance(data, dict):
        return None

    raw_tags = data.get("tags") or data.get("keywords") or data.get("words") or []
    if isinstance(raw_tags, str):
        raw_tags = [part.strip() for part in re.split(r"[,，、;；]", raw_tags)]
    if not isinstance(raw_tags, list):
        return None

    tags = [word for word in raw_tags if isinstance(word, str) and word.strip()]
    candidate_pool = set(candidates)
    in_pool = [word for word in tags if word.strip() in candidate_pool]
    if in_pool:
        tags = in_pool
    tags = _unique_keywords(tags, 8)
    if len(tags) < 5:
        tags = _unique_keywords(tags + candidates, 8)
    if len(tags) < 5:
        return None

    summary = str(data.get("summary") or data.get("analysis") or "").strip()
    if not summary:
        return None
    return tags, summary[:160]


# 风格关键词抽样上限：几百万字的风格库全量跑 TF-IDF + TextRank 要几分钟，
# 首次润色会被卡住；按固定步长均匀抽到约 12 万字，提取出的高频词基本一致。
PORTRAIT_SAMPLE_CHARS = 120000


def _sample_portrait_texts(texts, max_chars=PORTRAIT_SAMPLE_CHARS):
    """确定性均匀抽样：跨整库按步长取片段，直到接近字数上限。"""
    total_chars = sum(len(str(text or "")) for text in texts)
    if max_chars <= 0 or total_chars <= max_chars:
        return [str(text or "") for text in texts]
    stride = max(1, total_chars // max_chars)
    picked = []
    used = 0
    for index in range(0, len(texts), stride):
        if used >= max_chars:
            break
        text = str(texts[index] or "")
        picked.append(text)
        used += len(text)
    return picked


def extract_style_portrait(texts, style_name, llm_summarize=None, top_n=30, max_chars=PORTRAIT_SAMPLE_CHARS):
    """
    风格特征解释器：TF-IDF + TextRank 提取候选词，LLM 凝练标签与风格总结。
    llm_summarize 为可调用对象，接收 prompt 并返回模型文本；不传则只做算法提取。
    max_chars 限制参与分词的总字数，避免大风格库首次调用等待过久。
    """
    if not texts:
        return {
            "style": style_name,
            "tfidf_words": [],
            "textrank_words": [],
            "candidate_words": [],
            "tags": [],
            "summary": "该风格库暂无语料，无法生成风格画像。",
            "source": "empty",
        }

    full_text = "".join(_sample_portrait_texts(texts, max_chars=max_chars))
    tfidf_words = _unique_keywords(
        jieba.analyse.extract_tags(
            full_text, topK=top_n * 3, withWeight=False, allowPOS=TFIDF_POS
        ),
        top_n,
    )
    textrank_words = _unique_keywords(
        jieba.analyse.textrank(
            full_text, topK=top_n * 3, withWeight=False, allowPOS=TEXTRANK_POS
        ),
        top_n,
    )
    candidates = _unique_keywords(tfidf_words[:20] + textrank_words[:20], top_n)

    tags = _unique_keywords(candidates, 8)
    summary = (
        f"该风格库的高频语义集中在「{'、'.join(tags[:5])}」等要素，"
        f"呈现出较为稳定的「{style_name}」表达倾向。"
    )
    source = "tfidf+textrank"

    if llm_summarize and candidates:
        prompt = f"""你是一位资深文学风格分析师。请基于算法提取的候选词，分析小说风格库【{style_name}】的写作特征。

TF-IDF 候选词：{', '.join(tfidf_words[:20])}
TextRank 候选词：{', '.join(textrank_words[:20])}
综合候选词：{', '.join(candidates)}

要求：
1. tags 只能从综合候选词中选择 5 到 8 个最能代表该风格的词；
2. summary 用 50 字左右中文概括该风格的写作特征，避免复述候选词；
3. 严格只输出 JSON，格式为 {{"tags": ["词1", "词2"], "summary": "分析文本"}}。"""

        parsed = _parse_portrait_response(llm_summarize(prompt), candidates)
        if parsed:
            tags, summary = parsed
            source = "tfidf+textrank+llm"

    return {
        "style": style_name,
        "tfidf_words": tfidf_words,
        "textrank_words": textrank_words,
        "candidate_words": candidates,
        "tags": tags,
        "summary": summary,
        "source": source,
    }
