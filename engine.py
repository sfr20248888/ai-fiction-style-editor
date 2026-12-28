import os
import re
import difflib
import threading
import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional

def _hf_model_is_cached(model_name="BAAI/bge-small-zh-v1.5"):
    """检查本地 HF 缓存里是否已有该模型，避免每次启动都联网校验。"""
    cache_root = Path(os.getenv("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    return (cache_root / "hub" / ("models--" + model_name.replace("/", "--"))).exists()


# 模型缓存存在时自动离线加载；没有缓存则允许首次启动联网下载（新部署机器用）。
# 也可通过 NOVEL_HF_OFFLINE=1/0 强制开关。
_hf_offline_env = str(os.getenv("NOVEL_HF_OFFLINE", "")).strip().lower()
if _hf_offline_env in {"1", "true", "yes", "on"} or (
    _hf_offline_env not in {"0", "false", "no", "off"} and _hf_model_is_cached()
):
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib
import json
import random
import jieba
import numpy as np
import requests

from config import (
    MEMORY_MIN_RELEVANCE,
    RETRIEVAL_MIN_RELEVANCE,
    RETRIEVAL_MODE,
    estimate_cost_usd,
    get_multi_style_reference_k,
    get_retrieval_min_relevance,
    get_style_reference_k,
)
from database import (
    add_memory_items as db_add_memory_items,
    create_memory as db_create_memory,
    delete_memory as db_delete_memory,
    dense_search as db_dense_search,
    fulltext_search as db_fulltext_search,
    get_all_records as db_get_all_records,
    get_memory_list as db_get_memory_list,
    get_memory_record as db_get_memory_record,
    get_style_card as db_get_style_card,
    get_work_memory_profile as db_get_work_memory_profile,
    list_memory_chapters_for_export as db_list_memory_chapters_for_export,
    save_work_memory_profile as db_save_work_memory_profile,
    get_style_embeddings as db_get_style_embeddings,
    get_style_keywords as db_get_style_keywords,
    get_styles as db_get_styles,
    log_llm_usage as db_log_llm_usage,
    memory_dense_search as db_memory_dense_search,
    memory_search_candidates as db_memory_search_candidates,
    save_style_card as db_save_style_card,
    save_style_keywords as db_save_style_keywords,
    update_llm_usage_metadata as db_update_llm_usage_metadata,
)
from library_manager import encode_texts_batched, extract_style_portrait
from quality_gate import evaluate_gate_reasons, resolve_gate_thresholds
from retrieval_utils import (
    MEMORY_EXCERPT_MAX_CHARS,
    RRF_K,
    clip_excerpt,
    fuse_rrf_rows,
    is_system_panel,
)
import style_card_store
from work_memory import build_memory_prompt, build_profile
from style_retrieval import (
    STYLE_CARD_PROMPT_VERSION,
    allocate_style_quotas,
    build_style_card_prompt,
    build_style_profile,
    describe_style_profile,
    detect_scene,
    extract_entities,
    feature_profile_similarity,
    score_style_candidates,
    select_style_candidates,
    select_style_exemplars,
    shingle_hashes,
    shingle_jaccard,
    text_features,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "core_assets"
CLASSIFIER_FILE = ASSETS_DIR / "style_classifier_bge.pkl"
ENSEMBLE_CLASSIFIER_FILE = ASSETS_DIR / "style_classifier_ensemble.pkl"



FULL_SENTENCE_SPLIT_RE = re.compile(r"[。？?！!]+")
CLAUSE_SPLIT_RE = re.compile(r"[，,。？?！!；;]+")
DIALOGUE_RE = re.compile(r"[“\"]([^”\"]+)[”\"]")


class DeepSeekError(RuntimeError):
    """DeepSeek 调用失败（未配置 Key、HTTP 异常或响应结构异常）。"""


INSPIRATION_FALLBACK_TEXT = "暂未生成该分支灵感，请调整前文后重试。"

DEEPSEEK_MAX_TOKENS = 2048
DEEPSEEK_MAX_ATTEMPTS = 3
DEEPSEEK_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
DEEPSEEK_RETRY_BASE_DELAY = 1.0

_WHITESPACE_RE = re.compile(r"\s+")

logger = logging.getLogger(__name__)


class PolishingEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        # 演示模式使用浅拷贝的只读引擎：不写用量日志、不写风格卡/关键词缓存
        self.persist_usage = True
        self.read_only = False
        self._data_lock = threading.RLock()
        self._style_keywords_locks: Dict[str, threading.Lock] = {}
        from sentence_transformers import SentenceTransformer

        self.model_embed = SentenceTransformer('BAAI/bge-small-zh-v1.5')
        self._load_shared_assets()
        self._load_classifier()

    def _load_classifier(self):
        """加载最新训练的分类器；集成模型采用拆分加载后重新组装。"""
        import joblib
        from models import MultiViewStackingClassifier

        with self._data_lock:
            candidates = []
            for kind, path in (
                ("ensemble", ENSEMBLE_CLASSIFIER_FILE),
                ("legacy", CLASSIFIER_FILE),
            ):
                if path.exists():
                    candidates.append((path.stat().st_mtime, kind, path))

            if not candidates:
                # 新部署 / 空库时没有分类器文件：降级为「按用户选择的风格润色」，
                # 不再阻止服务启动；上传语料并训练后调用 reload_classifier 即可恢复自动建议。
                logger.warning("未找到分类器文件，先按用户选择的风格运行；上传语料后可重新训练")
                self.style_clf = None
                self.tfidf_model = None
                self.struct_scaler = None
                self.classifier_kind = "none"
                self.classifier_path = None
                return

            _, kind, path = max(candidates, key=lambda item: item[0])

            if kind == "ensemble":
                artifacts = joblib.load(str(path))
                if "svc" not in artifacts and "classifier" in artifacts:
                    old_clf = artifacts["classifier"]
                    artifacts = {
                        "svc": old_clf.svc,
                        "rf": old_clf.rf,
                        "meta_clf": old_clf.meta_clf,
                        "classes_": old_clf.classes_,
                        "tfidf": artifacts.get("tfidf"),
                        "scaler": artifacts.get("scaler"),
                    }

                required = ("svc", "rf", "meta_clf", "classes_", "tfidf", "scaler")
                missing = [key for key in required if key not in artifacts]
                if missing:
                    raise ValueError(f"集成分类器文件缺少字段：{', '.join(missing)}")

                self.style_clf = MultiViewStackingClassifier()
                self.style_clf.svc = artifacts["svc"]
                self.style_clf.rf = artifacts["rf"]
                self.style_clf.meta_clf = artifacts["meta_clf"]
                self.style_clf.classes_ = np.asarray(artifacts["classes_"])
                self.tfidf_model = artifacts["tfidf"]
                self.struct_scaler = artifacts["scaler"]
                self.classifier_kind = "ensemble"
            else:
                self.style_clf = joblib.load(str(path))
                self.tfidf_model = None
                self.struct_scaler = None
                self.classifier_kind = "legacy"

            self.classifier_path = str(path)

    def _load_shared_assets(self):
        """从 PostgreSQL 刷新语料缓存；检索本身实时查询数据库。"""
        with self._data_lock:
            self.library_records = db_get_all_records()
            self._style_keywords_cache = {}
            # 语料片段的向量缓存：相关性过滤时同一片段不必每段重算一次
            self._excerpt_vector_cache = {}
            # 文风画像缓存：每个风格的质心、文风特征与预计算片段信息
            self._style_profile_cache = {}
            # 文风说明书缓存：按风格缓存大模型总结的写法要求
            self._style_card_cache = {}

    def get_memory_list(self):
        return db_get_memory_list()

    def _get_memory_record(self, mem_id):
        return db_get_memory_record(mem_id)

    def create_memory(self, name):
        """创建一个新的小说记忆库。"""
        return db_create_memory(name)

    def delete_memory(self, mem_id):
        """删除指定记忆库及其全部记忆片段。"""
        if not db_get_memory_record(mem_id):
            raise ValueError(f"未找到记忆库：{mem_id}")
        return db_delete_memory(mem_id)

    def add_novel_memory(self, mem_id, texts, chapter_id=None):
        """向指定记忆库追加文本，并把 BGE 向量写入 PostgreSQL。"""
        texts = [str(text).strip() for text in (texts or []) if str(text).strip()]
        if not texts:
            return 0
        if not db_get_memory_record(mem_id):
            raise ValueError(f"未找到记忆库：{mem_id}")

        vectors = encode_texts_batched(self.model_embed, texts, batch_size=50)
        return db_add_memory_items(mem_id, texts, vectors, chapter_id=chapter_id)

    def refresh_work_memory(self, mem_id):
        """根据已保存章节重建作品结构化记忆，并保留用户补充的字段。"""
        if not mem_id:
            return None
        existing = db_get_work_memory_profile(mem_id) or {}
        chapters = db_list_memory_chapters_for_export(mem_id)
        manual = {
            "notes": existing.get("notes") or "",
            "manual_characters": existing.get("manual_characters") or [],
            "manual_places": existing.get("manual_places") or [],
            "manual_relationships": existing.get("manual_relationships") or [],
        }
        profile = build_profile(chapters, manual=manual)
        if getattr(self, "read_only", False):
            return profile
        return db_save_work_memory_profile(mem_id, profile)

    def get_work_memory(self, mem_id, refresh_if_missing=True):
        if not mem_id:
            return None
        profile = db_get_work_memory_profile(mem_id)
        if profile is None and refresh_if_missing:
            profile = self.refresh_work_memory(mem_id)
        return profile

    def build_work_memory_prompt(self, mem_id, query_text=""):
        """生成注入润色提示词的【作品记忆】块。"""
        try:
            profile = self.get_work_memory(mem_id, refresh_if_missing=True)
        except Exception as error:  # noqa: BLE001 记忆读取失败不阻塞润色
            logger.warning("读取作品记忆失败（%s）：%s", mem_id, error)
            return ""
        return build_memory_prompt(profile, query_text=query_text)

    def retrieve_novel_memory(self, mem_id, query, k=2):
        """检索指定记忆库：人名/设定词命中优先 + 最近章节优先 + 语义补充。"""
        record = db_get_memory_record(mem_id)
        if not record:
            return {"memories": [], "last_context": ""}
        last_context = record.get("last_context", "")
        query_text = str(query or "").strip()
        if not query_text:
            return {"memories": [], "last_context": last_context}

        query_vec = self.model_embed.encode([query_text], normalize_embeddings=True).astype("float32")
        entities = set(extract_entities(query_text))
        # 精确人名/地名优先：把作品记忆里出现、且当前段确实提到的人物/地点加入关键词
        try:
            profile = db_get_work_memory_profile(mem_id) or {}
            known_terms = [item.get("name") for item in (profile.get("characters") or [])]
            known_terms += [item.get("name") for item in (profile.get("places") or [])]
            known_terms += list(profile.get("manual_characters") or [])
            known_terms += list(profile.get("manual_places") or [])
            for term in known_terms:
                if term and str(term) in query_text:
                    entities.add(str(term))
        except Exception:  # noqa: BLE001 结构化记忆不可用时退回词性实体
            pass
        entities = sorted(entities)
        try:
            candidates = db_memory_search_candidates(
                mem_id,
                query_vec,
                keywords=entities,
                dense_limit=max(20, int(k) * 8),
                keyword_limit=max(20, int(k) * 8),
                recent_limit=max(8, int(k) * 4),
            )
        except Exception as error:  # noqa: BLE001 数据库异常时退回旧语义检索
            logger.warning("记忆库混合检索失败，退回语义检索：%s", error)
            candidates = [{"excerpt": text} for text in db_memory_dense_search(mem_id, query_vec, k=k)]
        if not candidates:
            return {"memories": [], "last_context": last_context}

        chapter_values = [int(item.get("chapter_id") or 0) for item in candidates]
        max_chapter = max(chapter_values) if chapter_values else 0
        scored = []
        for item in candidates:
            excerpt = str(item.get("excerpt") or "").strip()
            if not excerpt:
                continue
            distance = item.get("distance")
            similarity = 0.0 if distance is None else self._similarity_from_l2_distance(float(distance))
            entity_hits = sum(1 for entity in entities if entity in excerpt)
            entity_score = min(1.0, entity_hits / max(len(entities), 1)) if entities else 0.0
            chapter = int(item.get("chapter_id") or 0)
            recency = 0.85 ** max(max_chapter - chapter, 0) if max_chapter else 1.0
            if entities:
                score = 0.55 * similarity + 0.30 * entity_score + 0.15 * recency
            else:
                score = 0.75 * similarity + 0.25 * recency
            if entity_hits == 0 and similarity < MEMORY_MIN_RELEVANCE:
                continue
            scored.append({
                "id": item.get("id"),
                "chapter_id": item.get("chapter_id"),
                "excerpt": excerpt,
                "similarity": round(similarity, 4),
                "entity_hits": entity_hits,
                "score": round(score, 4),
                "shingles": shingle_hashes(excerpt),
            })
        if not scored:
            return {"memories": [], "last_context": last_context}

        scored.sort(key=lambda item: (item["score"], item["similarity"]), reverse=True)
        selected = []
        selected_shingles = []
        used_chapters = set()
        overflow = []
        for item in scored:
            if len(selected) >= int(k):
                break
            if any(shingle_jaccard(item["shingles"], existing) >= 0.8 for existing in selected_shingles):
                continue
            if item.get("chapter_id") in used_chapters:
                overflow.append(item)
                continue
            selected.append(item)
            selected_shingles.append(item["shingles"])
            used_chapters.add(item.get("chapter_id"))
        if len(selected) < int(k):
            for item in overflow:
                if len(selected) >= int(k):
                    break
                if any(shingle_jaccard(item["shingles"], existing) >= 0.8 for existing in selected_shingles):
                    continue
                selected.append(item)
                selected_shingles.append(item["shingles"])

        return {
            "memories": [item["excerpt"] for item in selected],
            "last_context": last_context,
            "details": [
                {
                    "chapter_id": item.get("chapter_id"),
                    "similarity": item["similarity"],
                    "entity_hits": item["entity_hits"],
                    "score": item["score"],
                }
                for item in selected
            ],
        }

    def reload_classifier(self):
        """仅热加载最新训练的分类器。"""
        self._load_classifier()

    def invalidate_caches(self):
        """风格库发生增删改后调用：刷新语料快照并清空风格关键词缓存。"""
        self._load_shared_assets()

    def get_library_records(self):
        return db_get_all_records()

    def get_all_styles(self):
        """获取当前库中所有的风格标签"""
        return db_get_styles()

    def get_style_keywords(self, style, top_n=8):
        """获取风格算法标签，用于 Prompt 元数据注入。

        结果按「风格 + 语料指纹」持久化到数据库，同一风格只算一次；
        同一风格的并发首次调用共用一把锁，避免 3 个线程各算一遍把首次等待放大 3 倍。
        """
        style = str(style or "").strip()
        if not style:
            return []
        with self._data_lock:
            cached = self._style_keywords_cache.get(style)
        if cached is not None:
            return cached[:top_n]

        with self._data_lock:
            texts = [
                record.get('excerpt', '')
                for record in self.library_records
                if record.get('style_tag') == style
            ]
            lock = self._style_keywords_locks.setdefault(style, threading.Lock())
        if not texts:
            return []

        digest = hashlib.md5()
        for text in sorted(texts):
            digest.update(text.encode("utf-8"))
        source_hash = digest.hexdigest()

        with lock:
            with self._data_lock:
                cached = self._style_keywords_cache.get(style)
            if cached is not None:
                return cached[:top_n]

            tags = None
            try:
                stored = db_get_style_keywords(style)
            except Exception as error:  # noqa: BLE001 缓存读不到就现算
                logger.warning("读取风格关键词缓存失败：%s", error)
                stored = None
            if stored and stored.get("source_hash") == source_hash:
                tags = list(stored.get("keywords") or [])

            if tags is None:
                portrait = extract_style_portrait(texts, style, llm_summarize=None)
                tags = portrait.get('tags', [])
                if not getattr(self, "read_only", False):
                    try:
                        db_save_style_keywords(style, tags, source_hash)
                    except Exception as error:  # noqa: BLE001 保存失败不影响本次返回
                        logger.warning("保存风格关键词缓存失败：%s", error)

            with self._data_lock:
                self._style_keywords_cache[style] = tags
            return tags[:top_n]

    def predict_paragraph_style(self, text):
        """预测段落风格，自动兼容集成模型与旧版单视角模型。"""
        if getattr(self, "classifier_kind", "none") == "none" or getattr(self, "style_clf", None) is None:
            return "通用", 0.0
        with self._data_lock:
            is_ensemble = getattr(self, "classifier_kind", "legacy") == "ensemble"

            if is_ensemble:
                from scipy import sparse
                from models import extract_structural_features

                semantic_vec = self.model_embed.encode(
                    [text], normalize_embeddings=True
                ).astype("float32")
                tfidf_vec = self.tfidf_model.transform([text])
                struct_vec = self.struct_scaler.transform(
                    extract_structural_features([text])
                )
                vocab_struct_vec = sparse.hstack(
                    [tfidf_vec, sparse.csr_matrix(struct_vec)],
                    format="csr",
                )
                probs = self.style_clf.predict_proba(
                    (semantic_vec, vocab_struct_vec)
                )[0]
                classes = getattr(
                    self.style_clf,
                    "classes_",
                    self.style_clf.meta_clf.classes_,
                )
            else:
                vec = self.model_embed.encode([text])
                probs = self.style_clf.predict_proba(vec)[0]
                classes = self.style_clf.classes_

            max_idx = np.argmax(probs)
            predicted_style = classes[max_idx]
            confidence = float(probs[max_idx])

        if confidence < 0.35:
            return "通用", confidence
        return predicted_style, confidence

    def predict_paragraph_styles(self, texts):
        """批量预测段落风格（整章分析用，向量一次编码，避免几百段逐段编码超时）。"""
        items = [str(text or "") for text in (texts or [])]
        if not items:
            return []
        if getattr(self, "classifier_kind", "none") == "none" or getattr(self, "style_clf", None) is None:
            return [("通用", 0.0) for _ in items]
        with self._data_lock:
            is_ensemble = getattr(self, "classifier_kind", "legacy") == "ensemble"
            if is_ensemble:
                from scipy import sparse
                from models import extract_structural_features

                semantic_vec = self.model_embed.encode(items, normalize_embeddings=True).astype("float32")
                tfidf_vec = self.tfidf_model.transform(items)
                struct_vec = self.struct_scaler.transform(extract_structural_features(items))
                vocab_struct_vec = sparse.hstack(
                    [tfidf_vec, sparse.csr_matrix(struct_vec)],
                    format="csr",
                )
                probs = self.style_clf.predict_proba((semantic_vec, vocab_struct_vec))
                classes = getattr(self.style_clf, "classes_", self.style_clf.meta_clf.classes_)
            else:
                vectors = self.model_embed.encode(items)
                probs = self.style_clf.predict_proba(vectors)
                classes = self.style_clf.classes_
        results = []
        for row in probs:
            max_idx = int(np.argmax(row))
            confidence = float(row[max_idx])
            if confidence < 0.35:
                results.append(("通用", confidence))
            else:
                results.append((str(classes[max_idx]), confidence))
        return results

    def analyze_chapter_rhythm(self, text, trace_id=None):
        """扫描整章文本，生成节奏体检报告。"""
        raw_text = str(text or "")
        paragraphs = [p.strip() for p in re.split(r"\n+", raw_text.strip()) if p.strip()]
        compact_text = re.sub(r"\s+", "", raw_text)
        total_chars = len(compact_text)

        if not paragraphs or total_chars == 0:
            return {
                "paragraphs": 0,
                "avg_sentence_length": 0.0,
                "dialogue_ratio": 0.0,
                "short_sentence_ratio": 0.0,
                "sentence_count": 0,
                "clause_count": 0,
                "short_clause_count": 0,
                "dominant_style": "通用",
                "pacing_feedback": [{"level": "warning", "message": "未识别到有效正文，无法生成节奏报告"}],
            }

        sentences = [
            sentence.strip()
            for sentence in FULL_SENTENCE_SPLIT_RE.split(compact_text)
            if sentence.strip()
        ]
        if not sentences:
            sentences = [compact_text]

        clauses = [
            clause.strip()
            for clause in CLAUSE_SPLIT_RE.split(compact_text)
            if clause.strip()
        ]
        if not clauses:
            clauses = [compact_text]

        short_clause_count = sum(1 for clause in clauses if len(clause) <= 15)
        avg_sentence_length = round(total_chars / len(sentences), 2)
        short_sentence_ratio = round(short_clause_count / len(clauses), 4)

        dialogue_chars = sum(len(match) for match in DIALOGUE_RE.findall(raw_text))
        dialogue_ratio = round(dialogue_chars / total_chars, 4) if total_chars else 0.0

        style_counter = {}
        for paragraph in paragraphs:
            style, _ = self.predict_paragraph_style(paragraph)
            style_counter[style] = style_counter.get(style, 0) + 1
        dominant_style = max(style_counter.items(), key=lambda item: item[1])[0]

        objective_metrics = {
            "paragraphs": len(paragraphs),
            "total_chars": total_chars,
            "sentence_count": len(sentences),
            "clause_count": len(clauses),
            "short_clause_count": short_clause_count,
            "avg_sentence_length": avg_sentence_length,
            "dialogue_ratio": dialogue_ratio,
            "short_sentence_ratio": short_sentence_ratio,
            "dominant_style": dominant_style,
            "style_distribution": style_counter,
        }

        if total_chars < 100:
            return {
                **objective_metrics,
                "pacing_feedback": [{
                    "level": "info",
                    "message": "文本篇幅较短，暂不输出宏观节奏结论。",
                }],
                "pacing_source": "skipped_short_text",
            }

        rhythm_prompt = f"""你是一个资深的网文金牌主编。请根据以下客观数据和文本片段，给作者出具一份 100 字左右的“章节节奏体检报告”。

【客观数据】：
- 总字数：{total_chars}
- 平均句长：{avg_sentence_length} 字
- 对话占比：{dialogue_ratio * 100:.1f}%
- 短句占比：{short_sentence_ratio * 100:.1f}%

【文本片段】（节选前500字）：
{raw_text[:500]}

【要求】：
1. 结合数据和文本，指出该章节在“节奏掌控、描写密度、对话张力”上的优缺点。
2. 给出 1-2 条具体的修改建议。
3. 直接输出评语内容，不要任何解释。开头用【主编点评】。
"""
        try:
            raw_feedback = str(self.call_deepseek(
                rhythm_prompt,
                task_type="rhythm",
                trace_id=trace_id,
                metadata={
                    "retrieval_mode": "none",
                    "top_k": 0,
                    "rrf_k": 0,
                    "hyde": False,
                    "parent_document": False,
                    "compression": False,
                    "prototype_rerank": False,
                },
            ) or "").strip()
            pacing_source = "llm"
        except DeepSeekError:
            raw_feedback = ""
            pacing_source = "fallback"

        if not raw_feedback:
            raw_feedback = (
                "【主编点评】本次未能完成智能研判，请优先参考客观指标："
                f"平均句长 {avg_sentence_length} 字，对话占比 {dialogue_ratio * 100:.1f}%，"
                f"短句占比 {short_sentence_ratio * 100:.1f}%。"
            )
            pacing_source = "fallback"

        if not raw_feedback.startswith("【主编点评】"):
            raw_feedback = f"【主编点评】{raw_feedback}"

        warning_keywords = ("建议", "注意", "偏慢", "偏快", "过多", "不足", "拖沓", "缺少", "压缩", "避免")
        level = "warning" if any(word in raw_feedback for word in warning_keywords) else "info"

        return {
            **objective_metrics,
            "pacing_feedback": [{"level": level, "message": raw_feedback}],
            "pacing_source": pacing_source,
        }

    @staticmethod
    def _similarity_from_l2_distance(distance):
        """pgvector 的 `<->` 在归一化向量上即欧氏距离，可按 1 - d²/2 换算成余弦相似度。"""
        try:
            value = float(distance)
        except (TypeError, ValueError):
            return None
        return max(-1.0, min(1.0, 1.0 - (value * value) / 2.0))

    def _fill_similarities(self, query_flat, items, fill=False):
        """给缺少相似度的候选补算向量余弦相似度，命中缓存则直接复用。"""
        missing = [item for item in items if item.get("similarity") is None]
        if not missing:
            return {}
        computed = {}
        with self._data_lock:
            need = [
                item for item in missing
                if item["text"] not in self._excerpt_vector_cache
            ]
            if need:
                vectors = self.model_embed.encode(
                    [item["text"] for item in need], normalize_embeddings=True
                ).astype("float32")
                for item, vector in zip(need, vectors):
                    self._excerpt_vector_cache[item["text"]] = np.asarray(vector, dtype="float32").reshape(-1)
            for item in missing:
                vector = self._excerpt_vector_cache.get(item["text"])
                if vector is not None:
                    computed[item["chunk_id"]] = float(np.dot(vector, query_flat))
        if fill:
            for item in items:
                if item.get("similarity") is None and item["chunk_id"] in computed:
                    item["similarity"] = computed[item["chunk_id"]]
        return computed

    def _filter_by_relevance(self, query_vec, candidates, min_relevance):
        """按「原文 ↔ 参考片段」余弦相似度过滤候选，保持原始排序。

        candidates 每项是融合后的候选字典，similarity 为 None 时补算一次向量。
        低于下限的片段一律丢弃；全部不达标时返回空列表（宁可不给参考，也不给跑题的参考）。
        """
        if min_relevance is None or min_relevance <= 0:
            return candidates

        query_flat = np.asarray(query_vec, dtype="float32").reshape(-1)
        computed = self._fill_similarities(query_flat, candidates)
        kept = []
        for item in candidates:
            actual = item.get("similarity")
            if actual is None:
                actual = computed.get(item["chunk_id"])
            if actual is not None and actual >= min_relevance:
                kept.append({**item, "similarity": actual})
        return kept

    def get_retrieval_mode(self) -> str:
        """返回当前检索模式：style（文风优先）或 hybrid（旧混合检索）。"""
        mode = str(RETRIEVAL_MODE or "style").strip().lower()
        return "hybrid" if mode == "hybrid" else "style"

    def _get_style_profile(self, target_style):
        """构建并缓存某个风格的文风画像：质心、文风特征和预计算片段信息。"""
        style = str(target_style or "").strip()
        if not style:
            return None
        with self._data_lock:
            if style in self._style_profile_cache:
                return self._style_profile_cache[style]
            records = [
                record for record in self.library_records
                if record.get("style_tag") == style and str(record.get("excerpt") or "").strip()
            ]
            if not records:
                self._style_profile_cache[style] = None
                return None

            texts = [str(record.get("excerpt") or "").strip() for record in records]
            stored_vectors = {}
            try:
                stored_vectors = db_get_style_embeddings(style)
            except Exception as error:  # noqa: BLE001 数据库取不到向量时回退到现场编码
                logger.warning("读取风格向量失败，回退现场编码：%s", error)

            missing_texts = []
            for record, text in zip(records, texts):
                vector = stored_vectors.get(record.get("id"))
                if vector is not None:
                    self._excerpt_vector_cache[text] = np.asarray(vector, dtype="float32").reshape(-1)
                elif text not in self._excerpt_vector_cache:
                    missing_texts.append(text)
            if missing_texts:
                unique_missing = list(dict.fromkeys(missing_texts))
                vectors = encode_texts_batched(self.model_embed, unique_missing)
                for text, vector in zip(unique_missing, vectors):
                    self._excerpt_vector_cache[text] = np.asarray(vector, dtype="float32").reshape(-1)

            entries = []
            matrix = []
            for record, text in zip(records, texts):
                vector = self._excerpt_vector_cache[text]
                features = text_features(text)
                entries.append({
                    "id": record.get("id"),
                    "text": text,
                    "source": record.get("source_file") or record.get("source") or "未知来源",
                    "vector": vector,
                    "features": features,
                    "scene": detect_scene(text, features),
                })
                matrix.append(vector)

            matrix_array = np.vstack(matrix).astype("float32")
            centroid = matrix_array.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm <= 0:
                self._style_profile_cache[style] = None
                return None
            centroid = (centroid / norm).astype("float32")
            profile_features = build_style_profile(texts)
            for index, entry in enumerate(entries):
                entry["vector"] = matrix_array[index]
                entry["feature_fit"] = feature_profile_similarity(entry["features"], profile_features)
            digest = hashlib.md5()
            for text in sorted(texts):
                digest.update(text.encode("utf-8"))
            profile = {
                "entries": entries,
                "matrix": matrix_array,
                "centroid": centroid,
                "features": profile_features,
                "source_hash": digest.hexdigest(),
            }
            self._style_profile_cache[style] = profile
            return profile

    def _style_profile_description(self, style):
        profile = self._get_style_profile(style)
        if not profile:
            return ""
        return describe_style_profile(profile.get("features") or {})

    def _generate_style_card(self, style, profile):
        exemplars = select_style_exemplars(profile["entries"], profile["centroid"], limit=8)
        if not exemplars:
            return ""
        prompt = build_style_card_prompt(style, profile.get("features") or {}, exemplars)
        try:
            content = self.call_deepseek(
                prompt,
                temperature=0.3,
                task_type="style_card",
                metadata={"style": style, "stage": "style_card"},
            )
        except DeepSeekError as error:
            logger.warning("生成文风说明书失败（%s）：%s", style, error)
            return ""
        content = str(content or "").strip()
        # 防止样例人名、地名被写进文风卡后在润色时被模型照搬；
        # 跳过风格名本身（如「修仙」常被分词误判成人名）和已有占位词。
        style_tokens = {
            token for token in re.split(r"[·+＋\s/|、]+", str(style or "")) if len(token) >= 2
        }
        entities = sorted(
            (
                entity
                for entity in extract_entities("".join(exemplars))
                if len(entity) >= 2 and entity not in style_tokens and entity not in {"某人", "某地"}
            ),
            key=len,
            reverse=True,
        )
        for entity in entities:
            content = content.replace(entity, "某人")
        return content[:2000]

    def _current_style_card_hash(self, style):
        profile = self._get_style_profile(style)
        if not profile:
            return ""
        return f"{profile.get('source_hash') or ''}:{STYLE_CARD_PROMPT_VERSION}"

    def _cache_style_card(self, style, current_hash, content):
        with self._data_lock:
            self._style_card_cache[style] = {
                "source_hash": current_hash,
                "content": content,
            }

    def _merge_style_card_with_edits(self, style, new_card, edits):
        """把用户之前对旧风格卡的修改合并进新卡；冲突项不硬合并。"""
        if not edits:
            return new_card, []
        new_sections = {item["title"]: item["body"] for item in style_card_store.parse_card_sections(new_card)}
        fallback_specs = [
            {
                "edit_id": edit.get("id"),
                "reason": "自动判断不可用，已按冲突处理，请人工确认",
                "new_card_text": new_sections.get(edit.get("section"), ""),
            }
            for edit in edits
        ]
        edits_payload = [
            {
                "edit_id": edit.get("id"),
                "section": edit.get("section"),
                "before": edit.get("before"),
                "after": edit.get("after"),
            }
            for edit in edits
        ]
        prompt = f"""你是文风卡合并助手。系统根据风格库重新生成了【{style}】的新文风卡，但用户之前对旧文风卡做过一些修改。请逐条判断旧修改与新卡是否冲突：
- 不冲突：把旧修改自然合并进新卡对应位置，保留新卡其余内容；旧修改的原文要尽量原样保留，方便核对。
- 冲突：新卡与旧修改在同一处给出明显不同或矛盾的要求，不要强行合并，保持新卡该处不变，并列入 conflicts。
- 不要新增新卡和旧修改都没有的内容，不要删除新卡里的其他维度。

【新文风卡】
{new_card}

【用户旧修改列表（JSON）】
{json.dumps(edits_payload, ensure_ascii=False)}

只输出 JSON，不要解释、不要 Markdown 代码块：
{{"merged_card": "合并后的完整新卡", "conflicts": [{{"edit_id": "对应的edit_id", "reason": "冲突原因"}}]}}
要求：merged_card 保留新卡的全部固定标题；不冲突的修改必须体现在 merged_card 里。"""
        try:
            raw = self.call_deepseek(
                prompt,
                temperature=0.2,
                task_type="style_card_merge",
                metadata={"style": style, "stage": "style_card_merge"},
            )
            data = self._parse_json_object(raw)
        except Exception as error:  # noqa: BLE001 模型不可用时按冲突处理，避免丢修改
            logger.warning("合并风格卡修改失败（%s）：%s", style, error)
            return new_card, fallback_specs
        if not isinstance(data, dict):
            return new_card, fallback_specs
        merged = str(data.get("merged_card") or "").strip()
        if not merged or len(style_card_store.parse_card_sections(merged)) < 3:
            return new_card, fallback_specs
        conflict_map = {}
        for item in data.get("conflicts") or []:
            if not isinstance(item, dict):
                continue
            edit_id = item.get("edit_id") or item.get("id")
            if edit_id:
                conflict_map[edit_id] = str(item.get("reason") or "与新卡冲突")
        specs = []
        for edit in edits:
            edit_id = edit.get("id")
            after = str(edit.get("after") or "").strip()
            if edit_id not in conflict_map and after and after not in merged:
                conflict_map[edit_id] = "合并结果未保留这条修改"
            if edit_id in conflict_map:
                specs.append({
                    "edit_id": edit_id,
                    "reason": conflict_map[edit_id],
                    "new_card_text": new_sections.get(edit.get("section"), ""),
                })
        return merged, specs

    @staticmethod
    def _parse_json_object(raw):
        text = str(raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            return None

    def style_card_state(self, style):
        """返回风格卡当前状态：内容、是否过期、待确认冲突、修改历史。"""
        current_hash = self._current_style_card_hash(style)
        try:
            stored = db_get_style_card(style)
        except Exception as error:  # noqa: BLE001
            logger.warning("读取风格卡失败：%s", error)
            stored = None
        content = str((stored or {}).get("content") or "")
        stored_hash = str((stored or {}).get("source_hash") or "")
        stale = (not content) or (style_card_store.base_source_hash(stored_hash) != current_hash)
        return {
            "style": style,
            "content": content,
            "exists": bool(content),
            "stale": bool(stale),
            "updated_at": (stored or {}).get("updated_at"),
            "pending_conflicts": style_card_store.pending_conflicts(style),
            "active_edit_count": len(style_card_store.active_edits(style)),
            "edits": style_card_store.history(style),
        }

    def _store_style_card(self, style, current_hash, content, source_hash):
        self._cache_style_card(style, current_hash, content)
        if getattr(self, "read_only", False):
            return
        try:
            db_save_style_card(style, content, source_hash)
        except Exception as error:  # noqa: BLE001 保存失败不影响本次返回
            logger.warning("保存风格卡失败：%s", error)

    def regenerate_style_card(self, style, allow_llm=True):
        """按当前风格库重新生成风格卡，并自动合并用户旧修改。"""
        profile = self._get_style_profile(style)
        if not profile:
            return {"status": "error", "message": "未找到该风格的语料，无法生成风格卡", "content": "", "conflicts": []}
        current_hash = f"{profile.get('source_hash') or ''}:{STYLE_CARD_PROMPT_VERSION}"
        pending = style_card_store.pending_conflicts(style)
        if pending:
            state = self.style_card_state(style)
            return {
                "status": "conflict_pending",
                "message": "还有待确认的风格卡修改冲突，请先处理",
                "content": state.get("content") or "",
                "conflicts": pending,
                "stale": state.get("stale", False),
            }
        if not allow_llm or not getattr(self, "api_key", None):
            return {"status": "error", "message": "未配置大模型密钥，无法生成风格卡", "content": "", "conflicts": []}
        new_card = self._generate_style_card(style, profile)
        if not new_card:
            return {"status": "error", "message": "生成风格卡失败，请稍后重试", "content": "", "conflicts": []}
        edits = style_card_store.active_edits(style)
        if edits:
            merged, conflict_specs = self._merge_style_card_with_edits(style, new_card, edits)
        else:
            merged, conflict_specs = new_card, []
        if conflict_specs:
            conflicts = style_card_store.set_pending_conflicts(style, conflict_specs)
            source_hash = f"pending:{current_hash}"
            status = "conflict_pending"
            message = "风格卡已更新，但有几处旧修改与新卡冲突，需要你确认后才能继续润色"
        else:
            conflicts = []
            source_hash = f"manual:{current_hash}" if edits else current_hash
            status = "ok"
            message = "风格卡已更新"
        self._store_style_card(style, current_hash, merged, source_hash)
        return {
            "status": status,
            "message": message,
            "content": merged,
            "conflicts": conflicts,
            "stale": False,
            "source_hash": source_hash,
        }

    def save_style_card(self, style, content, source="user", reason=""):
        """手动或助手保存风格卡，同时记录修改内容。"""
        content = str(content or "").strip()
        if not content:
            raise ValueError("风格卡内容不能为空")
        if len(content) > 6000:
            raise ValueError("风格卡内容过长，请控制在 6000 字以内")
        current_hash = self._current_style_card_hash(style)
        if not current_hash:
            raise ValueError("未找到该风格，无法保存风格卡")
        try:
            stored = db_get_style_card(style) or {}
        except Exception:  # noqa: BLE001
            stored = {}
        before = str(stored.get("content") or "")
        if before.strip() == content:
            state = self.style_card_state(style)
            state["status"] = "unchanged"
            return state
        style_card_store.clear_pending_conflicts(style)
        style_card_store.record_edit(
            style,
            before,
            content,
            source=source,
            reason=reason,
            base_hash=current_hash,
        )
        source_hash = f"manual:{current_hash}"
        self._store_style_card(style, current_hash, content, source_hash)
        state = self.style_card_state(style)
        state["status"] = "ok"
        return state

    def resolve_style_card_conflict(self, style, conflict_id, choice):
        current_hash = self._current_style_card_hash(style)
        if not current_hash:
            raise ValueError("未找到该风格")
        try:
            stored = db_get_style_card(style) or {}
        except Exception:  # noqa: BLE001
            stored = {}
        card_content = str(stored.get("content") or "")
        result = style_card_store.resolve_conflict(style, card_content, conflict_id, choice)
        if result is None:
            raise ValueError("未找到这条待确认冲突，可能已经处理过了")
        updated, remaining, resolved = result
        source_hash = f"pending:{current_hash}" if remaining else f"manual:{current_hash}"
        self._store_style_card(style, current_hash, updated, source_hash)
        return {
            "status": "ok",
            "content": updated,
            "remaining_conflicts": remaining,
            "resolved": resolved,
        }

    def _get_style_card(self, style, allow_llm=True):
        """读取或生成某个风格的结构化文风卡，只描述写法，不写剧情。"""
        if getattr(self, "read_only", False):
            allow_llm = False
        profile = self._get_style_profile(style)
        if not profile:
            return ""
        source_hash = f"{profile.get('source_hash') or ''}:{STYLE_CARD_PROMPT_VERSION}"
        with self._data_lock:
            cached = self._style_card_cache.get(style)
        if cached and cached.get("source_hash") == source_hash:
            return cached.get("content") or ""
        try:
            stored = db_get_style_card(style)
        except Exception as error:  # noqa: BLE001 数据库不可用时继续尝试现场生成
            logger.warning("读取文风说明书失败：%s", error)
            stored = None
        if stored and stored.get("content") and style_card_store.base_source_hash(stored.get("source_hash")) == source_hash:
            self._cache_style_card(style, source_hash, stored["content"])
            return stored["content"]
        if not allow_llm or not getattr(self, "api_key", None):
            return str((stored or {}).get("content") or "")
        result = self.regenerate_style_card(style, allow_llm=True)
        content = str(result.get("content") or "")
        if content:
            return content
        return str((stored or {}).get("content") or "")

    def get_style_profile_description(self, style):
        """对外提供风格画像描述，供 Agent 运行时拼提示词。"""
        return self._style_profile_description(style)

    def get_style_card(self, style, allow_llm=True):
        """对外提供文风说明书，供 Agent 运行时拼提示词。"""
        return self._get_style_card(style, allow_llm=allow_llm)

    def _retrieve_style_evidence(self, query, target_style, k=5, diversify=True):
        """文风优先检索：同场景优先、按文风贴合度打分、防抄内容与去重限流。"""
        profile = self._get_style_profile(target_style)
        if not profile:
            return []
        scored = score_style_candidates(
            query,
            profile["entries"],
            profile["centroid"],
            profile["features"],
            vectors=profile.get("matrix"),
        )
        if not scored:
            return []
        selected = select_style_candidates(
            scored,
            k=max(int(k), 1),
            source_scene=detect_scene(query),
            diversify=bool(diversify),
            query=query,
        )
        return [
            {
                "chunk_id": f"style:{item.get('id')}",
                "id": item.get("id"),
                "source": "styles",
                "style": target_style,
                "text": item["text"],
                "score": float(item.get("score") or 0.0),
                "style_fit": float(item.get("style_fit") or 0.0),
                "feature_fit": float(item.get("feature_fit") or 0.0),
                "scene": item.get("scene"),
                "scene_match": float(item.get("scene_match") or 0.0),
                "source_book": item.get("source"),
                "copy_overlap": float(item.get("copy_overlap") or 0.0),
                "rrf_score": float(item.get("score") or 0.0),
                "dense_rank": None,
                "sparse_rank": None,
            }
            for item in selected
        ]

    def retrieve_hybrid_evidence(self, query, target_style, k=5, top_max=50, diversify=True,
                                 min_relevance=None):
        """按配置选择检索方式：默认文风优先，设 NOVEL_RETRIEVAL_MODE=hybrid 可回退旧逻辑。"""
        if self.get_retrieval_mode() == "hybrid":
            return self._retrieve_hybrid_evidence_legacy(
                query,
                target_style,
                k=k,
                top_max=top_max,
                diversify=diversify,
                min_relevance=min_relevance,
            )
        return self._retrieve_style_evidence(
            query,
            target_style,
            k=k,
            diversify=diversify,
        )

    def _retrieve_hybrid_evidence_legacy(self, query, target_style, k=5, top_max=50, diversify=True,
                                         min_relevance=None):
        """旧版 PostgreSQL 稠密检索 + 全文检索 + RRF 融合，保留用于 A/B 对比。"""
        search_limit = max(int(top_max), int(k), 1)
        query_text = f"为这个句子生成表示以用于检索相关文章：{query}"
        query_vec = self.model_embed.encode([query_text], normalize_embeddings=True).astype('float32')

        dense_rows = db_dense_search(query_vec, target_style, search_limit)
        sparse_rows = db_fulltext_search(query, target_style, search_limit)

        candidates = fuse_rrf_rows(dense_rows, sparse_rows, rrf_k=RRF_K)
        if not candidates:
            return []

        for item in candidates:
            if item.get("dense_distance") is not None:
                item["similarity"] = self._similarity_from_l2_distance(item["dense_distance"])

        effective_min = get_retrieval_min_relevance(target_style, min_relevance)
        candidates = self._filter_by_relevance(query_vec, candidates, effective_min)
        if not candidates:
            return []

        if not diversify or k <= 1:
            selected = candidates[:k]
        else:
            fixed_count = k // 2
            selected = candidates[:fixed_count]
            pool_limit = min(len(candidates), search_limit)
            tail_pool = candidates[fixed_count:pool_limit]
            remaining = k - len(selected)

            if remaining > 0:
                # 固定随机种子，保证同一输入两次检索结果一致，方便评测复现
                rng = random.Random(42)
                if len(tail_pool) >= remaining:
                    selected += rng.sample(tail_pool, remaining)
                else:
                    selected += tail_pool
                    extra_pool = candidates[pool_limit:]
                    still_needed = remaining - len(tail_pool)
                    if still_needed > 0 and extra_pool:
                        selected += rng.sample(extra_pool, min(still_needed, len(extra_pool)))

            if len(selected) < k:
                used = {item["chunk_id"] for item in selected}
                selected += [item for item in candidates if item["chunk_id"] not in used][:k - len(selected)]

        query_flat = np.asarray(query_vec, dtype="float32").reshape(-1)
        self._fill_similarities(query_flat, selected, fill=True)

        return [
            {
                "chunk_id": item["chunk_id"],
                "id": item["id"],
                "source": "styles",
                "style": target_style,
                "text": item["text"],
                "score": float(item["similarity"]) if item.get("similarity") is not None else 0.0,
                "rrf_score": float(item["rrf_score"]),
                "dense_rank": item["dense_rank"],
                "sparse_rank": item["sparse_rank"],
            }
            for item in selected
        ]

    def retrieve_hybrid_filtered(self, query, target_style, k=5, top_max=50, diversify=True,
                                 min_relevance=None):
        """兼容旧调用：只返回片段文本；需要 ID/排名时改用 retrieve_hybrid_evidence。"""
        return [
            item["text"]
            for item in self.retrieve_hybrid_evidence(
                query,
                target_style,
                k=k,
                top_max=top_max,
                diversify=diversify,
                min_relevance=min_relevance,
            )
        ]

    def retrieve_multi_weighted_labeled_evidence(self, query, style_weights, total_k=5, top_max=50,
                                                 diversify=True, min_relevance=None):
        """多风格加权检索，返回带来源风格的证据字典列表。"""
        weights = {
            style.strip(): float(weight)
            for style, weight in (style_weights or {}).items()
            if style and style.strip() and float(weight) > 0
        }
        if not weights:
            return []

        total_weight = sum(weights.values())
        normalized = {style: weight / total_weight for style, weight in weights.items()}
        quotas = allocate_style_quotas(normalized, total_k)

        results = []
        for style, k in quotas.items():
            if k > 0:
                results.extend(self.retrieve_hybrid_evidence(
                    query,
                    style,
                    k=k,
                    top_max=top_max,
                    diversify=diversify,
                    min_relevance=min_relevance,
                ))
        return results

    def retrieve_multi_weighted_labeled(self, query, style_weights, total_k=5, top_max=50, diversify=True,
                                        min_relevance=None):
        """兼容旧调用：返回 (风格名, 片段) 列表。"""
        return [
            (item["style"], item["text"])
            for item in self.retrieve_multi_weighted_labeled_evidence(
                query,
                style_weights,
                total_k=total_k,
                top_max=top_max,
                diversify=diversify,
                min_relevance=min_relevance,
            )
        ]

    def retrieve_multi_weighted(self, query, style_weights, total_k=5, top_max=50, diversify=True,
                                min_relevance=None):
        """多风格加权检索，按权重分配 Top-K 名额后融合结果，并启用多样性采样。"""
        return [
            text
            for _, text in self.retrieve_multi_weighted_labeled(
                query,
                style_weights,
                total_k=total_k,
                top_max=top_max,
                diversify=diversify,
                min_relevance=min_relevance,
            )
        ]

    @staticmethod
    def build_polish_mode_constraint(polish_mode):
        """根据润色模式生成第 4 条字数限制。"""
        mode_constraints = {
            "expand": "4. 【字数限制】：请丰富感官细节与环境层次，字数一般不超过原文的1.5倍（原文不足60字时不超过3倍）；允许按文风说明书使用夸张、吐槽、反讽等风格性修辞，但严禁改变核心剧情、新增原文没有的情节/人物关系/设定，严禁照搬样例的人名、地名与具体意象。",
            "condense": "4. 【字数限制】：请在保留核心动作和剧情的前提下，删减冗余修饰词，润色后的字数不得超过原文的80%。",
            "normal": "4. 【字数限制】：保持原意，字数与原文相近，不要过度扩写。",
        }
        return mode_constraints.get(polish_mode, mode_constraints["normal"])

    @staticmethod
    def resolve_gate_thresholds(quality_gate, polish_mode, source_length):
        """兼容旧调用：阈值规则见 quality_gate.resolve_gate_thresholds。"""
        return resolve_gate_thresholds(quality_gate, polish_mode, source_length)

    @staticmethod
    def build_system_role_section(system_role):
        """根据 AI 角色定位生成 Prompt 前缀约束。"""
        role_map = {
            "master_writer": "你是资深网文写手，语言有画面感、叙事老练、擅设钩子。",
            "strict_editor": "你是严谨文学编辑，重逻辑、节奏、人物一致与语言精度，避免空泛修辞。",
            "shuangwen_writer": "你是爽文写手，用词直白、节奏明快、情绪到位。",
        }
        constraint = role_map.get(system_role, role_map["master_writer"])
        return f"【AI 角色定位】：{constraint}\n\n"

    @staticmethod
    def build_chapter_health_constraint(chapter_health):
        """把章节体检报告转换成 Prompt 开头的全局宏观约束。"""
        if not isinstance(chapter_health, dict) or not chapter_health:
            return ""

        feedback_items = chapter_health.get("pacing_feedback") or []
        messages = []
        for item in feedback_items:
            if isinstance(item, dict):
                message = str(item.get("message") or "")
            else:
                message = str(item)
            if message:
                messages.append(message)

        dialogue_ratio = float(chapter_health.get("dialogue_ratio") or 0)
        avg_sentence_length = float(chapter_health.get("avg_sentence_length") or 0)
        short_sentence_ratio = float(chapter_health.get("short_sentence_ratio") or 0)

        constraints = []
        if any("节奏偏慢" in message or "描写过多" in message for message in messages):
            constraints.append(
                f"本章整体节奏偏慢，对话占比仅 {dialogue_ratio * 100:.0f}%，"
                "请在润色当前段落时适当压缩环境描写，可增加一些短句或动作细节来提升节奏。"
            )
        if any("对话驱动" in message or "对话过多" in message for message in messages):
            constraints.append(
                "本章对话较多，请确保人物对话的张力，并注意非对话部分的描写不要过于干瘪。"
            )
        if any("节奏极快" in message or "张力足" in message for message in messages):
            constraints.append(
                f"本章短句占比约 {short_sentence_ratio * 100:.0f}%，节奏极快、张力足，"
                "请保留这种推进感，但避免关键情绪或场景交代被完全省略。"
            )
        if avg_sentence_length > 30:
            constraints.append(
                f"全章平均句长为 {avg_sentence_length:.1f} 字，偏长；当前段落请优先拆长句为短句。"
            )

        if not constraints:
            return ""

        body = "\n".join(f"- {item}" for item in constraints)
        return f"【全局宏观约束】：\n{body}\n\n"

    def _target_style_probability(self, text, target_style):
        """计算指定文本属于目标风格的概率。"""
        if getattr(self, "classifier_kind", "none") == "none" or getattr(self, "style_clf", None) is None:
            return 0.0
        with self._data_lock:
            is_ensemble = getattr(self, "classifier_kind", "legacy") == "ensemble"

            if is_ensemble:
                from scipy import sparse
                from models import extract_structural_features

                semantic_vec = self.model_embed.encode(
                    [text], normalize_embeddings=True
                ).astype("float32")
                tfidf_vec = self.tfidf_model.transform([text])
                struct_vec = self.struct_scaler.transform(
                    extract_structural_features([text])
                )
                vocab_struct_vec = sparse.hstack(
                    [tfidf_vec, sparse.csr_matrix(struct_vec)],
                    format="csr",
                )
                probs = self.style_clf.predict_proba(
                    (semantic_vec, vocab_struct_vec)
                )[0]
                classes = getattr(
                    self.style_clf,
                    "classes_",
                    self.style_clf.meta_clf.classes_,
                )
            else:
                vec = self.model_embed.encode([text])
                probs = self.style_clf.predict_proba(vec)[0]
                classes = self.style_clf.classes_

        class_list = list(classes)
        if target_style not in class_list:
            return 0.0
        return float(probs[class_list.index(target_style)])

    def evaluate_polish(self, original_text, polished_text, target_style):
        """评估润色结果的字数比例、语义相似度、字符相似度与目标风格得分。

        content_similarity 是向量语义相似度，用来判断「意思有没有跑偏」；
        char_similarity 是字符级相似度，用来判断「到底改没改」——后者不受
        「删几个虚词意思不变」的影响，是拦截原样返回的依据。
        """
        original_text = str(original_text or "")
        polished_text = str(polished_text or "")

        original_len = len(original_text)
        polished_len = len(polished_text)
        length_ratio = round(polished_len / original_len, 4) if original_len else 0.0

        if not original_text or not polished_text:
            content_similarity = 0.0
        else:
            vectors = self.model_embed.encode(
                [original_text, polished_text],
                normalize_embeddings=True,
            )
            content_similarity = round(float(np.dot(vectors[0], vectors[1])), 4)

        char_similarity = 0.0
        if original_text and polished_text:
            char_similarity = round(
                difflib.SequenceMatcher(
                    None,
                    _WHITESPACE_RE.sub("", original_text),
                    _WHITESPACE_RE.sub("", polished_text),
                ).ratio(),
                4,
            )

        style_score = round(
            self._target_style_probability(polished_text, target_style),
            4,
        )

        return {
            "length_ratio": length_ratio,
            "content_similarity": content_similarity,
            "char_similarity": char_similarity,
            "style_score": style_score,
        }

    @staticmethod
    def build_retry_prompt(base_prompt, retry_reasons):
        """在原始 Prompt 前加入上一版失败原因警告。"""
        reasons = "；".join(retry_reasons) or "输出质量未达标"
        warning = (
            "【系统自动纠错警告】：你上一版生成未通过质量校验。"
            f"失败原因：{reasons}。请立即修正，并严格遵守下方全部要求。"
        )
        return f"{warning}\n\n{base_prompt}"

    @staticmethod
    def describe_style_weights(style_weights):
        """把权重字典转成人类可读的风格描述。"""
        return " 和 ".join(
            f"{int(round(float(weight) * 100))}%的【{style}】"
            for style, weight in (style_weights or {}).items()
            if float(weight) > 0
        )

    def build_multi_style_prompt(self, original_text, examples, style_weights, base_style=None, polish_mode="normal"):
        """组装复合风格 Prompt。"""
        style_desc = self.describe_style_weights(style_weights)
        feature_parts = []
        for style in (style_weights or {}):
            features = self.get_style_keywords(style)
            if features:
                feature_parts.append(f"【{style}】特征：{', '.join(features)}")
            profile_description = self._style_profile_description(style)
            if profile_description:
                feature_parts.append(f"【{style}】{profile_description}")
            style_card = self._get_style_card(style)
            if style_card:
                feature_parts.append(f"【{style}】文风说明书：{style_card}")
        feature_line = "\n".join(feature_parts)
        if feature_line:
            feature_line += "\n"

        example_text = "\n".join(
            clip_excerpt(example) for example in examples
        )
        base_line = f"\n系统路由的主风格为【{base_style}】。\n" if base_style else "\n"

        return f"""你是一个专业的小说润色助手。请对【当前文本】进行润色。
当前文本被系统识别为复合风格：{style_desc}。{base_line}
{feature_line}【严格限制】：
1. 上面的【文风样例】只是目标风格的写法示范，题材、人物、情节与当前文本不同是正常的；不要为了贴近样例而改剧情、换场景或新增人物。
2. 绝对禁止照抄文风样例中的具体人名、地名、专有名词（如“祖父”、“呼兰河”等）和具体意象；只学写法，不学内容。
3. 按风格需要可适度扩写，但严格遵守下方字数限制，不得将短句扩写成独立的故事或段落，不得新增情节、人物关系与设定。
4. 只借鉴文风样例的句式、节奏、用词、标点和手法，可模仿其风格性修辞（夸张、吐槽、反讽、冷幽默等），但必须完全用自己的话重组；不得照搬样例的具体意象、人名、地名与情节。
{self.build_polish_mode_constraint(polish_mode)}

【文风样例（只学写法，不学内容）】：
{example_text}

【当前文本原文】：
{original_text}

要求：直接输出润色后的纯文本，不要任何解释。
"""

    def _write_llm_usage(self, **fields) -> Optional[int]:
        """写入观测记录；失败只记一条警告，绝不影响主流程。"""
        if not getattr(self, "persist_usage", True):
            return None
        try:
            return db_log_llm_usage(**fields)
        except Exception as error:
            logger.warning("llm_usage_logs 写入失败：%s", error)
            return None

    def _patch_llm_usage(self, log_id, metadata_patch) -> None:
        """把后续产生的字段（如质量指标）补写进已落库的观测记录。"""
        if not log_id or not metadata_patch:
            return
        try:
            db_update_llm_usage_metadata(log_id, metadata_patch)
        except Exception as error:
            logger.warning("llm_usage_logs 补写失败：%s", error)

    def call_deepseek(self, prompt_text, temperature=0.7, task_type="unknown",
                      trace_id=None, metadata=None, usage_sink=None, system=None,
                      response_format=None):
        """调用大模型；temperature 由系统设置动态注入。

        - 429、5xx、网络异常、空返回与响应解析失败按指数退避重试（最多 3 次尝试，即重试 2 次）；
        - 其他 4xx（如 Key 无效、请求非法）直接失败，不浪费重试次数；
        - 请求体固定携带 max_tokens，避免长章节生成被默认上限截断；
        - 失败时抛出 DeepSeekError，不再把错误文案当作生成结果返回；
        - 观测：提取 usage 与 finish_reason，记录 token、延迟、retry_count、
          成功与否与估算成本并写入 llm_usage_logs；写入失败不影响主流程。
        usage_sink 为可选的可变字典，调用结束后回填本次调用的观测数据。
        """
        if not self.api_key:
            raise DeepSeekError("未配置 DEEPSEEK_API_KEY")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        safe_temperature = float(temperature) if 0.1 <= float(temperature) <= 1.0 else 0.7
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt_text})
        data = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": safe_temperature,
            "max_tokens": DEEPSEEK_MAX_TOKENS,
        }
        if response_format:
            data["response_format"] = response_format

        base_metadata = dict(metadata or {})
        started_at = time.perf_counter()
        retry_count = 0

        def _record(success, error_text="", usage=None, finish_reason=None):
            usage = usage or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            cache_hit_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
            cache_miss_tokens = int(usage.get("prompt_cache_miss_tokens") or 0)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            cost_usd = estimate_cost_usd(prompt_tokens, completion_tokens, cache_hit_tokens)

            log_metadata = dict(base_metadata)
            log_metadata["attempts"] = retry_count + 1
            if cache_hit_tokens or cache_miss_tokens:
                log_metadata["prompt_cache_hit_tokens"] = cache_hit_tokens
                log_metadata["prompt_cache_miss_tokens"] = cache_miss_tokens
            if finish_reason:
                log_metadata["finish_reason"] = finish_reason

            log_id = self._write_llm_usage(
                task_type=task_type,
                model="deepseek-chat",
                temperature=safe_temperature,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                retry_count=retry_count,
                success=bool(success),
                error=error_text or None,
                cost_usd=cost_usd,
                trace_id=trace_id,
                metadata=log_metadata,
            )

            if usage_sink is not None:
                usage_sink.update({
                    "log_id": log_id,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cache_hit_tokens": cache_hit_tokens,
                    "cache_miss_tokens": cache_miss_tokens,
                    "latency_ms": latency_ms,
                    "retry_count": retry_count,
                    "cost_usd": cost_usd,
                    "success": bool(success),
                    "finish_reason": finish_reason,
                })

        last_error = "重试次数已用尽"
        last_usage = {}
        last_finish_reason = None

        def _wait_before_retry(attempt):
            time.sleep(DEEPSEEK_RETRY_BASE_DELAY * (2 ** attempt))

        for attempt in range(DEEPSEEK_MAX_ATTEMPTS):
            try:
                response = requests.post(
                    "https://api.deepseek.com/v1/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=30,
                )
            except requests.RequestException as error:
                last_error = f"网络异常：{error}"
                if attempt < DEEPSEEK_MAX_ATTEMPTS - 1:
                    retry_count += 1
                    _wait_before_retry(attempt)
                    continue
                _record(False, last_error)
                raise DeepSeekError(f"大模型调用失败：{error}") from error

            if response.status_code in DEEPSEEK_RETRY_STATUS:
                last_error = f"HTTP {response.status_code}"
                if attempt < DEEPSEEK_MAX_ATTEMPTS - 1:
                    retry_count += 1
                    _wait_before_retry(attempt)
                    continue
                _record(False, last_error)
                raise DeepSeekError(f"大模型调用失败：HTTP {response.status_code}")

            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                last_error = f"HTTP {response.status_code}：{error}"
                _record(False, last_error)
                raise DeepSeekError(f"大模型调用失败：{error}") from error

            try:
                payload = response.json()
                choice = (payload.get("choices") or [{}])[0]
                content = choice["message"]["content"]
            except Exception as error:
                last_error = f"响应解析失败：{error}"
                if attempt < DEEPSEEK_MAX_ATTEMPTS - 1:
                    retry_count += 1
                    _wait_before_retry(attempt)
                    continue
                _record(False, last_error)
                raise DeepSeekError(f"大模型调用失败：{error}") from error

            usage = payload.get("usage") or {}
            finish_reason = choice.get("finish_reason")
            last_usage = usage
            last_finish_reason = finish_reason

            if not str(content).strip():
                last_error = "大模型返回内容为空"
                if attempt < DEEPSEEK_MAX_ATTEMPTS - 1:
                    retry_count += 1
                    _wait_before_retry(attempt)
                    continue
                _record(False, last_error, usage=usage, finish_reason=finish_reason)
                raise DeepSeekError("大模型返回内容为空")

            _record(True, usage=usage, finish_reason=finish_reason)
            return content

        _record(False, last_error, usage=last_usage, finish_reason=last_finish_reason)
        raise DeepSeekError(f"大模型调用失败：{last_error}")

    @staticmethod
    def parse_inspiration_response(raw_text):
        """解析灵感 JSON；失败时用正则兜底提取 A/B/C。

        只返回成功解析到的分支，未命中的分支不补占位文案，由调用方标记 ok=False。
        """
        text = str(raw_text or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)

        result = {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                result = {
                    key: str(parsed.get(key, "")).strip()
                    for key in ("A", "B", "C")
                }
        except (ValueError, TypeError):
            pass

        for key in ("A", "B", "C"):
            if result.get(key):
                continue
            patterns = [
                rf'["“]?{key}["”]?\s*[:：]\s*["“](.*?)["”]',
                rf'{key}[.、]\s*(.*?)(?=(?:[ABC][.、])|$)',
                rf'["“]?{key}["”]?\s*[:：]\s*(.*?)(?=(?:["“]?[ABC]["”]?\s*[:：])|$)',
            ]
            for pattern in patterns:
                match = re.search(pattern, text, re.S | re.I)
                if match:
                    result[key] = match.group(1).strip()
                    break

        for key in ("A", "B", "C"):
            if not result.get(key):
                result.pop(key, None)
        return result

    def generate_inspirations(self, context_text, memory_id=None, style="通用", trace_id=None):
        """基于前文与记忆库生成三种剧情走向的灵感。

        返回结构：每个分支为 {"ok": bool, "text": str}，ok=False 表示该分支生成失败，
        前端据此禁用「采用此灵感」，避免占位文案被写入正文。
        """
        context_text = str(context_text or "").strip()
        if not context_text:
            return {
                **{
                    key: {"ok": False, "text": "请先提供前文内容。"}
                    for key in ("A", "B", "C")
                },
                "memory_id": memory_id,
                "memory_context": "",
                "error": "未提供前文内容",
            }

        memory_context = ""
        if memory_id:
            payload = self.retrieve_novel_memory(memory_id, context_text, k=3)
            memories = list(payload.get("memories") or [])
            last_context = payload.get("last_context") or ""
            merged = []
            for item in memories + [last_context]:
                if item and item not in merged:
                    merged.append(item)
            memory_context = "\n".join(merged)

        prompt = f"""【背景设定（如有）】：{memory_context or "无"}
你是一个资深的网文主编。请基于以下前文，续写三种完全不同走向的剧情灵感，每段约 80-100 字：
A. 突发变故与冲突（节奏紧凑，制造悬念）
B. 人物内心的情感反转（侧重心理描写，展现人物弧光）
C. 环境氛围烘托与过渡（侧重五感描写，渲染氛围，适合承上启下）

当前目标风格倾向：{style or "通用"}。

请直接以 JSON 数组格式返回这三个结果，格式如：{{"A": "...", "B": "...", "C": "..."}}，不要任何其他解释。
【前文】：
{context_text[-500:]}
"""
        raw = None
        error_message = ""
        try:
            raw = self.call_deepseek(
                prompt,
                temperature=0.8,
                task_type="inspire",
                trace_id=trace_id,
                metadata={
                    "retrieval_mode": "memory_dense" if memory_id else "none",
                    "top_k": 3 if memory_id else 0,
                    "rrf_k": 0,
                    "memory_id": memory_id,
                    "style": style,
                    "hyde": False,
                    "parent_document": False,
                    "compression": False,
                    "prototype_rerank": False,
                },
            )
        except DeepSeekError as error:
            error_message = str(error)
        parsed = self.parse_inspiration_response(raw)
        return {
            **{
                key: {
                    "ok": bool(parsed.get(key)),
                    "text": parsed.get(key) or INSPIRATION_FALLBACK_TEXT,
                }
                for key in ("A", "B", "C")
            },
            "memory_id": memory_id,
            "memory_context": memory_context,
            "error": error_message,
        }

    def process_single_paragraph(self, args, task_type="execute", trace_id=None,
                                 context_strategy="parallel", retrieval_diversify=True,
                                 retrieval_min_relevance=None):
        """处理单个段落（供多线程调用）。

        兼容旧参数：
        - 4 项：(idx, text, fallback_style, forced_style)
        - 5 项：上述 + style_weights
        - 6 项：上述 + context_text
        - 7 项：上述 + use_memory
        - 8 项：上述 + memory_id
        - 9 项：上述 + polish_mode
        - 10 项：上述 + chapter_health
        - 13 项：上述 + quality_gate + temperature + system_role
        - 14 项：上述 + previous_context
        """
        if len(args) >= 13:
            (
                para_idx,
                para_text,
                fallback_style,
                forced_style,
                style_weights,
                context_text,
                use_memory,
                memory_id,
                polish_mode,
                chapter_health,
                quality_gate,
                temperature,
                system_role,
            ) = args[:13]
        elif len(args) >= 10:
            (
                para_idx,
                para_text,
                fallback_style,
                forced_style,
                style_weights,
                context_text,
                use_memory,
                memory_id,
                polish_mode,
                chapter_health,
            ) = args[:10]
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        elif len(args) == 9:
            (
                para_idx,
                para_text,
                fallback_style,
                forced_style,
                style_weights,
                context_text,
                use_memory,
                memory_id,
                polish_mode,
            ) = args[:9]
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        elif len(args) == 8:
            para_idx, para_text, fallback_style, forced_style, style_weights, context_text, use_memory, memory_id = args[:8]
            polish_mode = "normal"
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        elif len(args) == 7:
            para_idx, para_text, fallback_style, forced_style, style_weights, context_text, use_memory = args
            memory_id = None
            polish_mode = "normal"
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        elif len(args) == 6:
            para_idx, para_text, fallback_style, forced_style, style_weights, context_text = args
            use_memory = False
            memory_id = None
            polish_mode = "normal"
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        elif len(args) == 5:
            para_idx, para_text, fallback_style, forced_style, style_weights = args
            context_text = ""
            use_memory = False
            memory_id = None
            polish_mode = "normal"
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"
        else:
            para_idx, para_text, fallback_style, forced_style = args
            style_weights = None
            context_text = ""
            use_memory = False
            memory_id = None
            polish_mode = "normal"
            chapter_health = None
            quality_gate = "medium"
            temperature = 0.7
            system_role = "master_writer"

        previous_context = str(args[13] or "").strip() if len(args) >= 14 else ""

        polish_mode = polish_mode if polish_mode in {"normal", "expand", "condense"} else "normal"
        quality_gate = quality_gate if quality_gate in {"high", "medium", "low"} else "medium"
        try:
            temperature = float(temperature)
            if not 0.1 <= temperature <= 1.0:
                temperature = 0.7
        except (TypeError, ValueError):
            temperature = 0.7
        system_role = system_role if system_role in {"master_writer", "strict_editor", "shuangwen_writer"} else "master_writer"
        if not isinstance(chapter_health, dict):
            chapter_health = None

        if not style_weights:
            style_weights = None

        use_memory = bool(memory_id or use_memory)

        if forced_style:
            final_style = forced_style
            conf = 1.0
        else:
            style, conf = self.predict_paragraph_style(para_text)
            final_style = style if style != "通用" else fallback_style

        if is_system_panel(para_text):
            return {
                "idx": para_idx,
                "original": para_text,
                "style": final_style,
                "confidence": conf,
                "polished": para_text,
                "error": "",
                "style_weights": style_weights,
                "fusion_mode": bool(style_weights),
                "memory_id": memory_id,
                "memory_context": [],
                "used_context": False,
                "used_memory": False,
                "use_memory": False,
                "polish_mode": polish_mode,
                "auto_retried": False,
                "retry_reasons": [],
                "quality_metrics": {},
                "usage": {},
                "chapter_health_applied": False,
                "quality_gate": quality_gate,
                "temperature": temperature,
                "system_role": system_role,
                "previous_context_applied": False,
                "reference_count": 0,
                "reference_ids": [],
                "skipped_system_panel": True,
            }

        style_card_used = False
        style_reference_k = get_style_reference_k()
        multi_reference_k = get_multi_style_reference_k()
        if style_weights:
            evidence_items = self.retrieve_multi_weighted_labeled_evidence(
                para_text, style_weights, total_k=multi_reference_k, diversify=retrieval_diversify,
                min_relevance=retrieval_min_relevance,
            )
            style_desc = self.describe_style_weights(style_weights)
            profile_parts = []
            for style in style_weights:
                description = self._style_profile_description(style)
                if description:
                    profile_parts.append(f"【{style}】{description}")
                card = self._get_style_card(style)
                if card:
                    profile_parts.append(f"【{style}】文风说明书：{card}")
                    style_card_used = True
            style_prompt = (
                f"当前段落要求融合多种风格：{style_desc}。"
                "请重点把握比例最大的主风格，并融入其他风格的特征。"
            )
            if profile_parts:
                style_prompt += "\n" + "\n".join(profile_parts)
                style_prompt += "\n注意：按文风说明书还原风格，可适度使用其招牌修辞（夸张、吐槽、反讽等）与内心活动；不要堆砌口头禅或粗口，不要新增剧情、人物关系与设定，篇幅按字数区间控制。"
        else:
            evidence_items = self.retrieve_hybrid_evidence(
                para_text, final_style, k=style_reference_k, diversify=retrieval_diversify,
                min_relevance=retrieval_min_relevance,
            )
            style_prompt = f"当前段落的风格为：【{final_style}】。"
            profile_description = self._style_profile_description(final_style)
            if profile_description:
                style_prompt += profile_description
            card = self._get_style_card(final_style)
            if card:
                style_prompt += f"\n【{final_style}】文风说明书：{card}"
                style_prompt += "\n注意：按文风说明书还原风格，可适度使用其招牌修辞（夸张、吐槽、反讽等）与内心活动；不要堆砌口头禅或粗口，不要新增剧情、人物关系与设定，篇幅按字数区间控制。"
                style_card_used = True

        examples = [item["text"] for item in evidence_items]
        reference_ids = [item["chunk_id"] for item in evidence_items]
        reference_details = [
            {
                "id": item.get("id"),
                "style": item.get("style"),
                "scene": item.get("scene"),
                "score": item.get("score"),
                "style_fit": item.get("style_fit"),
                "copy_overlap": item.get("copy_overlap"),
                "source_book": item.get("source_book"),
            }
            for item in evidence_items
        ]
        ex_text = "\n".join(clip_excerpt(e) for e in examples)
        if ex_text:
            reference_section = f"""【文风样例（只学写法，不学内容）】：
{ex_text}

"""
        else:
            reference_section = """【文风样例】：当前风格库暂无可用的文风样例，请仅依据原文与风格要求润色，不要凭空添加情节、人物关系与设定。

"""

        memory_payload = (
            self.retrieve_novel_memory(memory_id, para_text, k=2)
            if use_memory and memory_id else {"memories": [], "last_context": ""}
        )

        memory_texts = memory_payload.get("memories", [])
        auto_context = memory_payload.get("last_context", "")
        manual_context = str(context_text or "").strip()
        used_context = auto_context or manual_context

        context_section = ""
        if auto_context:
            context_section = f"【前情提要】：{auto_context}\n\n"
        elif manual_context:
            context_section = f"【前情提要（上一段）】：{manual_context}\n\n"

        memory_section = ""
        if memory_texts:
            memory_text = "\n".join(clip_excerpt(item, MEMORY_EXCERPT_MAX_CHARS) for item in memory_texts)
            memory_section = f"【前文设定提取】：{memory_text}\n\n"
        work_memory_section = ""
        if use_memory and memory_id:
            work_memory_text = self.build_work_memory_prompt(memory_id, query_text=para_text)
            if work_memory_text:
                work_memory_section = work_memory_text + "\n\n"

        previous_section = ""
        if previous_context:
            previous_section = f"""【上文参考（仅核对人物、场景与称谓）】：
{previous_context}

【衔接要求】：
上文只用来核对人物、场景、称谓和叙述口吻，不要照抄或复述前文。不要为了衔接在段首添加“紧接着”“这时”“还未等他反应过来”等过渡词或承接句；直接按当前原文的开头润色，保持原文的信息和顺序。

"""

        mode_constraint = self.build_polish_mode_constraint(polish_mode)
        health_section = self.build_chapter_health_constraint(chapter_health)
        role_section = self.build_system_role_section(system_role)

        para_prompt = f"""{role_section}{health_section}{previous_section}你是一个专业的小说润色助手。请对【当前段落】进行润色。
{style_prompt}

{context_section}{memory_section}{work_memory_section}【严格限制】：
1. 上面的【文风样例】只是目标风格的写法示范，题材、人物、情节与当前段落不同是正常的；不要为了贴近样例而改剧情、换场景或新增人物，也不要把样例里的情节写进来。
2. 绝对禁止照抄文风样例中的具体人名、地名、专有名词（如“祖父”、“呼兰河”等）和具体意象；只学写法，不学内容。
3. 按风格需要可适度扩写，但严格遵守下方字数限制，不得将短句扩写成独立的故事或段落，不得新增情节、人物关系与设定。
{mode_constraint}
5. 只借鉴文风样例的句式、节奏、用词、标点和对话写法，必须完全用自己的话重组；允许按文风说明书使用夸张、比喻、吐槽、反讽等风格性修辞，但不得照搬样例的具体意象，不得新增情节与设定。
6. 润色时务必遵循前情提要与前文设定的逻辑与人物设定，保持连贯。
7. 原文中出现的人名、地名、器物名、店号、年代必须原样保留，不得替换为代词（他/她/那人）或近义词。
8. 必须逐句重组句式与用词，让语言贴近目标风格；禁止只做同义替换、删虚词或改标点这类敷衍改写。不得增加原文没有的信息、情节与描写；风格性修辞与心理吐槽除外。

{reference_section}【当前段落原文】：
{para_text}

要求：直接输出润色后的纯文本，不要任何解释。
"""
        style_mode = self.get_retrieval_mode() == "style"
        if style_mode:
            retrieval_mode = "style_multi_weighted" if style_weights else "style_first"
        else:
            retrieval_mode = "multi_weighted" if style_weights else "hybrid_rrf"
        retrieval_metadata = {
            "retrieval_mode": retrieval_mode,
            "top_k": multi_reference_k if style_weights else style_reference_k,
            "rrf_k": 0 if style_mode else 60,
            "polish_mode": polish_mode,
            "quality_gate": quality_gate,
            "context_strategy": context_strategy,
            "memory_id": memory_id,
            "memory_top_k": 2 if (use_memory and memory_id) else 0,
            "style_weights": style_weights,
            "has_previous_context": bool(previous_context),
            "reference_count": len(examples),
            "reference_ids": reference_ids,
            "reference_details": reference_details,
            "style_card_used": style_card_used,
            "retrieval_min_relevance": (
                RETRIEVAL_MIN_RELEVANCE if retrieval_min_relevance is None
                else float(retrieval_min_relevance)
            ),
            "hyde": False,
            "parent_document": False,
            "compression": False,
            "prototype_rerank": False,
        }

        polished = ""
        error_message = ""
        first_usage = {}
        try:
            polished = self.call_deepseek(
                para_prompt,
                temperature=temperature,
                task_type=task_type,
                trace_id=trace_id,
                metadata=retrieval_metadata,
                usage_sink=first_usage,
            ).strip()
        except DeepSeekError as error:
            error_message = str(error)

        auto_retried = False
        retry_reasons = []
        retry_usage = {}

        if polished:
            quality_metrics = self.evaluate_polish(para_text, polished, final_style)
        else:
            quality_metrics = {
                "length_ratio": 0.0, "content_similarity": 0.0,
                "char_similarity": 0.0, "style_score": 0.0,
            }
        first_attempt_metrics = dict(quality_metrics)

        if polished and quality_gate != "low":
            retry_reasons.extend(
                evaluate_gate_reasons(para_text, quality_metrics, quality_gate, polish_mode)
            )

            if retry_reasons:
                auto_retried = True
                retry_prompt = self.build_retry_prompt(para_prompt, retry_reasons)
                retry_metadata = dict(retrieval_metadata)
                retry_metadata["retry_attempt"] = 1
                try:
                    polished = self.call_deepseek(
                        retry_prompt,
                        temperature=temperature,
                        task_type=task_type,
                        trace_id=trace_id,
                        metadata=retry_metadata,
                        usage_sink=retry_usage,
                    ).strip()
                    quality_metrics = self.evaluate_polish(para_text, polished, final_style)
                except DeepSeekError as error:
                    polished = ""
                    error_message = str(error)
                    quality_metrics = {
                        "length_ratio": 0.0, "content_similarity": 0.0,
                        "char_similarity": 0.0, "style_score": 0.0,
                    }

        # 质量指标在调用之后才产生，这里补写进已落库的观测记录
        self._patch_llm_usage(first_usage.get("log_id"), {
            "quality_metrics": first_attempt_metrics,
            "auto_retried": auto_retried,
        })
        if retry_usage:
            self._patch_llm_usage(retry_usage.get("log_id"), {
                "quality_metrics": quality_metrics,
                "auto_retried": True,
                "retry_reasons": retry_reasons,
            })

        usage_summary = {
            "trace_id": trace_id,
            "task_type": task_type,
            "prompt_tokens": int(first_usage.get("prompt_tokens") or 0) + int(retry_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(first_usage.get("completion_tokens") or 0) + int(retry_usage.get("completion_tokens") or 0),
            "total_tokens": int(first_usage.get("total_tokens") or 0) + int(retry_usage.get("total_tokens") or 0),
            "cache_hit_tokens": int(first_usage.get("cache_hit_tokens") or 0) + int(retry_usage.get("cache_hit_tokens") or 0),
            "cache_miss_tokens": int(first_usage.get("cache_miss_tokens") or 0) + int(retry_usage.get("cache_miss_tokens") or 0),
            "latency_ms": int(first_usage.get("latency_ms") or 0) + int(retry_usage.get("latency_ms") or 0),
            "http_retries": int(first_usage.get("retry_count") or 0) + int(retry_usage.get("retry_count") or 0),
            "quality_retry": auto_retried,
            "cost_usd": round(
                float(first_usage.get("cost_usd") or 0) + float(retry_usage.get("cost_usd") or 0), 8
            ),
        }

        return {
            "idx": para_idx,
            "original": para_text,
            "style": final_style,
            "confidence": conf,
            "polished": polished,
            "error": error_message,
            "style_weights": style_weights,
            "fusion_mode": bool(style_weights),
            "memory_id": memory_id,
            "memory_context": memory_texts,
            "used_context": used_context,
            "used_memory": bool(use_memory and memory_id),
            "use_memory": bool(use_memory and memory_id),
            "polish_mode": polish_mode,
            "auto_retried": auto_retried,
            "retry_reasons": retry_reasons,
            "quality_metrics": quality_metrics,
            "usage": usage_summary,
            "chapter_health_applied": bool(health_section),
            "quality_gate": quality_gate,
            "temperature": temperature,
            "system_role": system_role,
            "previous_context_applied": bool(previous_context),
            "reference_count": len(examples),
            "reference_ids": reference_ids,
        }
