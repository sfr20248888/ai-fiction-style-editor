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

import json
import random
import jieba
import numpy as np
import joblib
import requests
from scipy import sparse
from sentence_transformers import SentenceTransformer

from config import RETRIEVAL_MIN_RELEVANCE, estimate_cost_usd, get_retrieval_min_relevance
from database import (
    add_memory_items as db_add_memory_items,
    create_memory as db_create_memory,
    delete_memory as db_delete_memory,
    dense_search as db_dense_search,
    fulltext_search as db_fulltext_search,
    get_all_records as db_get_all_records,
    get_memory_list as db_get_memory_list,
    get_memory_record as db_get_memory_record,
    get_styles as db_get_styles,
    log_llm_usage as db_log_llm_usage,
    memory_dense_search as db_memory_dense_search,
    update_llm_usage_metadata as db_update_llm_usage_metadata,
)
from library_manager import encode_texts_batched, extract_style_portrait
from models import MultiViewStackingClassifier, extract_structural_features
from quality_gate import evaluate_gate_reasons, resolve_gate_thresholds
from retrieval_utils import (
    MEMORY_EXCERPT_MAX_CHARS,
    RRF_K,
    clip_excerpt,
    fuse_rrf_rows,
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
        self._data_lock = threading.RLock()
        self.model_embed = SentenceTransformer('BAAI/bge-small-zh-v1.5')
        self._load_shared_assets()
        self._load_classifier()

    def _load_classifier(self):
        """加载最新训练的分类器；集成模型采用拆分加载后重新组装。"""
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

    def add_novel_memory(self, mem_id, texts):
        """向指定记忆库追加文本，并把 BGE 向量写入 PostgreSQL。"""
        texts = [str(text).strip() for text in (texts or []) if str(text).strip()]
        if not texts:
            return 0
        if not db_get_memory_record(mem_id):
            raise ValueError(f"未找到记忆库：{mem_id}")

        vectors = encode_texts_batched(self.model_embed, texts, batch_size=50)
        return db_add_memory_items(mem_id, texts, vectors)

    def retrieve_novel_memory(self, mem_id, query, k=2):
        """检索指定记忆库，并同时返回该库的 last_context。"""
        record = db_get_memory_record(mem_id)
        if not record:
            return {"memories": [], "last_context": ""}

        query_vec = self.model_embed.encode([query], normalize_embeddings=True).astype('float32')
        results = db_memory_dense_search(mem_id, query_vec, k=k)
        return {
            "memories": results,
            "last_context": record.get('last_context', ''),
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
        """获取风格算法标签，用于 Prompt 元数据注入。"""
        with self._data_lock:
            cached = self._style_keywords_cache.get(style)
            if cached:
                return cached[:top_n]
            texts = [
                record.get('excerpt', '')
                for record in self.library_records
                if record.get('style_tag') == style
            ]

        portrait = extract_style_portrait(texts, style, llm_summarize=None)
        tags = portrait.get('tags', [])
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

    def retrieve_hybrid_evidence(self, query, target_style, k=5, top_max=50, diversify=True,
                                 min_relevance=None):
        """PostgreSQL + pgvector 稠密检索 + 全文检索，按主键做 RRF 融合。

        返回证据字典列表，包含 chunk_id（style:{数据库id}）、原始片段、相似度、
        RRF 分数以及稠密/全文两路各自的排名，供 Prompt 与 Agent 引用追溯。
        min_relevance 用于过滤「风格对但内容跑题」的参考片段：None 走全局配置，<=0 关闭过滤。
        """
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
        quotas = {}
        for style, weight in normalized.items():
            quotas[style] = int(total_k * weight)
        allocated = sum(quotas.values())
        if allocated < total_k:
            max_style = max(normalized, key=normalized.get)
            quotas[max_style] += total_k - allocated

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
            "expand": "4. 【字数限制】：请丰富感官细节与环境层次，字数一般不超过原文的1.5倍（原文不足60字时不超过3倍），严禁改变核心剧情、严禁新增原文没有的情节与比喻。",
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
1. 绝对禁止照抄参考片段中的具体人名、地名、专属名词（如“祖父”、“呼兰河”等）。
2. 控制扩写幅度，严格遵守下方字数限制，严禁将短句扩写成独立的故事或段落。
3. 只借鉴参考片段的“词句节奏”和“感官手法”，必须完全用自己的话重组。
{self.build_polish_mode_constraint(polish_mode)}

【参考片段】：
{example_text}

【当前文本原文】：
{original_text}

要求：直接输出润色后的纯文本，不要任何解释。
"""

    def _write_llm_usage(self, **fields) -> Optional[int]:
        """写入观测记录；失败只记一条警告，绝不影响主流程。"""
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
                      trace_id=None, metadata=None, usage_sink=None, system=None):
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

        if style_weights:
            evidence_items = self.retrieve_multi_weighted_labeled_evidence(
                para_text, style_weights, total_k=5, diversify=retrieval_diversify,
                min_relevance=retrieval_min_relevance,
            )
            style_desc = self.describe_style_weights(style_weights)
            style_prompt = (
                f"当前段落要求融合多种风格：{style_desc}。"
                "请重点把握比例最大的主风格，并融入其他风格的特征。"
            )
        else:
            evidence_items = self.retrieve_hybrid_evidence(
                para_text, final_style, k=2, diversify=retrieval_diversify,
                min_relevance=retrieval_min_relevance,
            )
            style_prompt = f"当前段落的风格为：【{final_style}】。"

        examples = [item["text"] for item in evidence_items]
        reference_ids = [item["chunk_id"] for item in evidence_items]
        ex_text = "\n".join(clip_excerpt(e) for e in examples)
        if ex_text:
            reference_section = f"""【参考片段】：
{ex_text}

"""
        else:
            reference_section = """【参考片段】：本次未检索到与当前段落足够相关的片段，请仅依据原文与风格要求润色，不要凭空添加情节、比喻或意象。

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

        previous_section = ""
        if previous_context:
            previous_section = f"""【上文衔接（原文）】：
{previous_context}

【衔接要求】：
请在润色当前段落时，注意与前文的逻辑连贯。如果你觉得直接开头有些突兀，请在段首适当添加 1-2 个过渡词或承接短句（如“紧接着”、“这时”、“还未等他反应过来”等），让场景切换更自然。但不要重复前文内容，也不要破坏当前段落的【目标风格】。

"""

        mode_constraint = self.build_polish_mode_constraint(polish_mode)
        health_section = self.build_chapter_health_constraint(chapter_health)
        role_section = self.build_system_role_section(system_role)

        para_prompt = f"""{role_section}{health_section}{previous_section}你是一个专业的小说润色助手。请对【当前段落】进行润色。
{style_prompt}

{context_section}{memory_section}【严格限制】：
1. 绝对禁止照抄参考片段中的具体人名、地名、专属名词（如“祖父”、“呼兰河”等）。
2. 控制扩写幅度，严格遵守下方字数限制，严禁将短句扩写成独立的故事或段落。
3. 只借鉴参考片段的“词句节奏”，必须完全用自己的话重组；严禁新增原文没有的比喻、意象与修辞。
{mode_constraint}
5. 润色时务必遵循前情提要与前文设定的逻辑与人物设定，保持连贯。
6. 原文中出现的人名、地名、器物名、店号、年代必须原样保留，不得替换为代词（他/她/那人）或近义词。
7. 必须逐句重组句式与用词，让语言贴近目标风格；禁止只做同义替换、删虚词或改标点这类敷衍改写。但不得增加原文没有的信息、情节与描写。

{reference_section}【当前段落原文】：
{para_text}

要求：直接输出润色后的纯文本，不要任何解释。
"""
        retrieval_metadata = {
            "retrieval_mode": "multi_weighted" if style_weights else "hybrid_rrf",
            "top_k": 5 if style_weights else 2,
            "rrf_k": 60,
            "polish_mode": polish_mode,
            "quality_gate": quality_gate,
            "context_strategy": context_strategy,
            "memory_id": memory_id,
            "memory_top_k": 2 if (use_memory and memory_id) else 0,
            "style_weights": style_weights,
            "has_previous_context": bool(previous_context),
            "reference_count": len(examples),
            "reference_ids": reference_ids,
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
