import os
import re
from collections import Counter
from pathlib import Path

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import joblib
import numpy as np
from scipy import sparse
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from database import get_all_records as db_get_all_records
from models import (
    MultiViewStackingClassifier,
    extract_structural_features,
    jieba_tokenizer,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "core_assets"
OUTPUT_PATH = ASSETS_DIR / "style_classifier_ensemble.pkl"

# 来源字段的“无效值”：这些值说明入库时没有记录真实书目
UNKNOWN_SOURCE_VALUES = {"", "custom_upload", "web_upload", "manual_input", "unknown"}
SOURCE_UNKNOWN = "unknown"

AUTHOR_SUFFIXES = (
    "老舍", "鲁迅", "萧红", "郁达夫", "巴金", "茅盾", "沈从文",
    "曹雪芹", "罗贯中", "吴承恩", "施耐庵", "张爱玲", "钱钟书",
)


def _clean_source_name(value):
    """把「红楼梦.txt」「《骆驼祥子》老舍」这类文件名清洗成书目名。"""
    name = Path(str(value or "")).stem.strip()
    name = re.sub(r"[《》]", "", name)
    name = re.sub(r"[（(][^)）]*[)）]", "", name).strip()
    for suffix in AUTHOR_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)].strip(" -_")
            break
    return name


def record_source(record):
    """取一条语料的真实来源书：优先 source，缺失时回退 source_file。"""
    raw = str(record.get("source") or "").strip()
    if raw.lower() in UNKNOWN_SOURCE_VALUES:
        raw = str(record.get("source_file") or "").strip()
    if raw.lower() in UNKNOWN_SOURCE_VALUES:
        return SOURCE_UNKNOWN
    return _clean_source_name(raw) or SOURCE_UNKNOWN


def load_corpus():
    """从 PostgreSQL 风格库读取训练语料，并带出每条样本的来源书。"""
    records = db_get_all_records()
    texts = [record["excerpt"] for record in records]
    labels = np.asarray([record["style_tag"] for record in records])
    sources = np.asarray([record_source(record) for record in records])
    return texts, labels, sources


def source_distribution(labels, sources):
    """统计「风格 × 来源书」，用于暴露风格标签与书目绑定的程度。"""
    distribution = {}
    for label, source in zip(labels, sources):
        distribution.setdefault(str(label), Counter())[str(source)] += 1
    return {style: dict(counter.most_common()) for style, counter in sorted(distribution.items())}


def make_cv_splits(y, n_splits=5, seed=42):
    """段落随机分层切分（旧口径，仅作为对照，存在同书泄漏）。"""
    min_class_count = min(Counter(y).values())
    actual_splits = min(n_splits, min_class_count)
    if actual_splits < 2:
        raise ValueError("每个类别至少需要 2 条样本才能进行交叉验证")

    splitter = StratifiedKFold(
        n_splits=actual_splits,
        shuffle=True,
        random_state=seed,
    )
    dummy_X = np.zeros((len(y), 1))
    splits = [
        {"book": f"random_fold_{index + 1}", "train_idx": train_idx, "test_idx": test_idx}
        for index, (train_idx, test_idx) in enumerate(splitter.split(dummy_X, y))
    ]
    return splits, actual_splits


def make_book_holdout_splits(labels, sources, min_test_size=8, books=None):
    """留一书交叉验证：每折留出一本书的全部段落作为测试集。

    只有测试书之外仍有至少 2 个风格类别时该折才有效，否则跳过。
    """
    indices_by_book = {}
    for index, source in enumerate(sources):
        indices_by_book.setdefault(str(source), []).append(index)

    if books is None:
        counts = Counter(str(source) for source in sources if str(source) != SOURCE_UNKNOWN)
        books = [book for book, size in counts.most_common() if size >= min_test_size]

    splits = []
    for book in books:
        test_idx = np.asarray(indices_by_book.get(book, []), dtype=int)
        if len(test_idx) == 0:
            continue
        test_set = set(test_idx.tolist())
        train_idx = np.asarray([i for i in range(len(labels)) if i not in test_set], dtype=int)
        train_classes = set(labels[train_idx].tolist())
        if len(train_classes) < 2:
            continue
        test_classes = set(labels[test_idx].tolist())
        splits.append({
            "book": book,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "unseen_classes": sorted(str(item) for item in test_classes - train_classes),
        })
    return splits


def encode_semantic(texts, model_embed, show_progress_bar=False):
    """BGE 语义向量：逐条编码、不涉及拟合，因此可全量预计算而不产生折间泄漏。"""
    return model_embed.encode(
        texts,
        batch_size=32,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True,
    ).astype(np.float32)


def build_fold_views(texts, semantic_all, struct_all, train_idx, test_idx):
    """折内拟合预处理器：TF-IDF 与标准化只在训练折上 fit，避免测试集信息泄漏。"""
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]

    tfidf_model = TfidfVectorizer(
        max_features=1000,
        tokenizer=jieba_tokenizer,
        token_pattern=None,
    )
    tfidf_model.fit(train_texts)

    struct_scaler = StandardScaler()
    struct_scaler.fit(struct_all[train_idx])

    def make_views(idx, subset_texts):
        vocab_view = tfidf_model.transform(subset_texts)
        struct_view = sparse.csr_matrix(struct_scaler.transform(struct_all[idx]))
        return semantic_all[idx], sparse.hstack([vocab_view, struct_view], format="csr")

    return make_views(train_idx, train_texts), make_views(test_idx, test_texts)


def cross_validate(texts, labels, splits, semantic_all, struct_all):
    """在给定折上同时评估单视角 LR 与多视角 Stacking，返回逐折明细。"""
    records = []
    for split in splits:
        train_idx, test_idx = split["train_idx"], split["test_idx"]
        y_train, y_test = labels[train_idx], labels[test_idx]
        views_train, views_test = build_fold_views(
            texts, semantic_all, struct_all, train_idx, test_idx
        )

        single_model = LogisticRegression(max_iter=1000).fit(views_train[0], y_train)
        single_pred = single_model.predict(views_test[0])
        single_accuracy = accuracy_score(y_test, single_pred)

        stacking_model = MultiViewStackingClassifier().fit(views_train, y_train)
        stacking_pred = stacking_model.predict(views_test)
        stacking_accuracy = accuracy_score(y_test, stacking_pred)

        record = {
            "book": split.get("book", ""),
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "single_view_accuracy": float(single_accuracy),
            "stacking_accuracy": float(stacking_accuracy),
            "single_view_class_recall": _class_recall_stats(y_test, single_pred),
            "stacking_class_recall": _class_recall_stats(y_test, stacking_pred),
            "label_distribution": {str(k): int(v) for k, v in Counter(y_test.tolist()).items()},
            "train_class_count": int(len(set(y_train.tolist()))),
        }
        if "unseen_classes" in split:
            record["unseen_classes"] = split["unseen_classes"]
        records.append(record)
    return records


def weighted_accuracy(records, key):
    """按测试样本数加权，等价于微平均准确率。"""
    total = sum(record["test_size"] for record in records)
    if not total:
        return 0.0
    return float(sum(record[key] * record["test_size"] for record in records) / total)


def _class_recall_stats(y_true, y_pred):
    """按风格统计「命中数 / 总数」，供跨折合并计算宏平均召回。"""
    classes = sorted(set(y_true.tolist()))
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    supports = Counter(y_true.tolist())
    return {
        str(cls): [float(recall), int(supports[cls])]
        for cls, recall in zip(classes, recalls)
    }


def pooled_macro_recall(records, key):
    """跨折合并每个风格的命中率再取宏平均，避免单风格折拉偏结果。"""
    totals = {}
    for record in records:
        for cls, (recall, support) in record.get(key, {}).items():
            hit, total = totals.get(cls, (0.0, 0))
            totals[cls] = (hit + recall * support, total + support)
    class_recalls = [hit / total for hit, total in totals.values() if total > 0]
    if not class_recalls:
        return 0.0
    return float(np.mean(class_recalls))


def build_features(texts, model_embed=None, show_progress_bar=False):
    """全量特征（供最终模型落盘）：语义向量 +（TF-IDF ⊕ 句法结构）。"""
    if model_embed is None:
        model_embed = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    semantic_all = encode_semantic(texts, model_embed, show_progress_bar=show_progress_bar)
    struct_all = extract_structural_features(texts)

    tfidf_model = TfidfVectorizer(
        max_features=1000,
        tokenizer=jieba_tokenizer,
        token_pattern=None,
    )
    vocab_view = tfidf_model.fit_transform(texts)

    struct_scaler = StandardScaler()
    struct_view = sparse.csr_matrix(struct_scaler.fit_transform(struct_all))

    combined = (semantic_all, sparse.hstack([vocab_view, struct_view], format="csr"))
    return combined, tfidf_model, struct_scaler


def train_ensemble(model_embed=None, output_path=None, show_progress_bar=False):
    """训练多视角 Stacking 分类器并原子落盘，返回训练与两种切分口径的评估摘要。

    评估口径：
      random_split   段落随机分层切分（旧口径，同书段落会同时出现在训练与测试集）
      book_holdout   留一书交叉验证（测试书完全不参与训练，衡量跨书泛化）
    两种口径都在折内重新拟合 TF-IDF 与标准化，避免预处理阶段泄漏。
    """
    texts, labels, sources = load_corpus()
    if not texts:
        raise ValueError("风格库为空，无法训练")

    class_counts = Counter(labels)
    if len(class_counts) < 2:
        raise ValueError("至少需要两个风格类别才能训练分类器")

    output_path = Path(output_path) if output_path else OUTPUT_PATH

    if model_embed is None:
        model_embed = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    semantic_all = encode_semantic(texts, model_embed, show_progress_bar=show_progress_bar)
    struct_all = extract_structural_features(texts)

    random_splits, actual_splits = make_cv_splits(labels, n_splits=5, seed=42)
    random_records = cross_validate(texts, labels, random_splits, semantic_all, struct_all)

    book_splits = make_book_holdout_splits(labels, sources)
    book_records = cross_validate(texts, labels, book_splits, semantic_all, struct_all)
    evaluable_records = [record for record in book_records if not record.get("unseen_classes")]

    # 最终模型：在全部数据上拟合预处理器与分类器
    tfidf_model = TfidfVectorizer(
        max_features=1000,
        tokenizer=jieba_tokenizer,
        token_pattern=None,
    )
    vocab_view = tfidf_model.fit_transform(texts)
    struct_scaler = StandardScaler()
    struct_view = sparse.csr_matrix(struct_scaler.fit_transform(struct_all))
    X_combined = (semantic_all, sparse.hstack([vocab_view, struct_view], format="csr"))

    stacking_model = MultiViewStackingClassifier()
    stacking_model.fit(X_combined, labels)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_name(output_path.stem + ".tmp")
    joblib.dump(
        {
            "svc": stacking_model.svc,
            "rf": stacking_model.rf,
            "meta_clf": stacking_model.meta_clf,
            "classes_": stacking_model.classes_,
            "tfidf": tfidf_model,
            "scaler": struct_scaler,
        },
        temp_output,
    )
    os.replace(temp_output, output_path)

    return {
        "total": len(texts),
        "styles": sorted(class_counts.keys()),
        "cv_folds": actual_splits,
        # 兼容字段：保持旧调用方读取的随机切分口径
        "single_view_mean_accuracy": weighted_accuracy(random_records, "single_view_accuracy"),
        "scores": [record["stacking_accuracy"] for record in random_records],
        "mean_accuracy": weighted_accuracy(random_records, "stacking_accuracy"),
        "random_split": {
            "folds": actual_splits,
            "single_view_accuracy": weighted_accuracy(random_records, "single_view_accuracy"),
            "stacking_accuracy": weighted_accuracy(random_records, "stacking_accuracy"),
            "single_view_macro_recall": pooled_macro_recall(random_records, "single_view_class_recall"),
            "stacking_macro_recall": pooled_macro_recall(random_records, "stacking_class_recall"),
            "details": random_records,
        },
        "book_holdout": {
            "books": [record["book"] for record in book_records],
            "single_view_accuracy": (
                weighted_accuracy(book_records, "single_view_accuracy") if book_records else None
            ),
            "stacking_accuracy": (
                weighted_accuracy(book_records, "stacking_accuracy") if book_records else None
            ),
            "single_view_macro_recall": (
                pooled_macro_recall(book_records, "single_view_class_recall") if book_records else None
            ),
            "stacking_macro_recall": (
                pooled_macro_recall(book_records, "stacking_class_recall") if book_records else None
            ),
            # 排除「训练集根本没有该类别」的折：这类折不可评估，会拉低均值但无意义
            "single_view_accuracy_evaluable": (
                weighted_accuracy(evaluable_records, "single_view_accuracy") if evaluable_records else None
            ),
            "stacking_accuracy_evaluable": (
                weighted_accuracy(evaluable_records, "stacking_accuracy") if evaluable_records else None
            ),
            "evaluable_books": [record["book"] for record in evaluable_records],
            "unevaluable_books": [record["book"] for record in book_records if record.get("unseen_classes")],
            "details": book_records,
        },
        "source_distribution": source_distribution(labels, sources),
        "unknown_source_count": int(sum(1 for source in sources if str(source) == SOURCE_UNKNOWN)),
        "output_path": str(output_path),
        "classifier_kind": "ensemble",
    }


def _format_accuracy(value):
    return "—" if value is None else f"{value * 100:.2f}%"


def main():
    print("1. 正在加载风格库语料并训练多视角 Stacking 分类器...")
    result = train_ensemble(show_progress_bar=True)

    print(f"   共 {result['total']} 条语料，{len(result['styles'])} 个风格类别")
    for style in result["styles"]:
        print(f"   - {style}")

    print("\n2. 风格 × 来源书分布（用于检查风格标签与书目是否绑定）")
    for style, books in result["source_distribution"].items():
        detail = "、".join(f"{book}:{count}" for book, count in books.items())
        print(f"   {style:<10} {detail}")
    if result["unknown_source_count"]:
        print(f"   ⚠ 来源未知 {result['unknown_source_count']} 条（source/source_file 均为空或 custom_upload）")

    print(f"\n3. 段落随机切分（旧口径，{result['random_split']['folds']} 折，含同书泄漏）")
    print(f"   单视角逻辑回归（仅 BGE）：{_format_accuracy(result['random_split']['single_view_accuracy'])}")
    print(f"   MultiViewStacking：{_format_accuracy(result['random_split']['stacking_accuracy'])}")

    print("\n4. 留一书交叉验证（跨书泛化，测试书不参与训练）")
    holdout = result["book_holdout"]
    if not holdout["details"]:
        print("   跳过：没有满足条件的书（单本样本量不足或训练折类别不足）")
    for record in holdout["details"]:
        gap = ""
        if record.get("unseen_classes"):
            gap = f" | 训练集缺失类别：{record['unseen_classes']}"
        print(
            f"   {record['book']:<16} 训 {record['train_size']:>3} / 测 {record['test_size']:>3} | "
            f"单视角 {_format_accuracy(record['single_view_accuracy'])} | "
            f"集成 {_format_accuracy(record['stacking_accuracy'])}{gap}"
        )
    print(f"   加权平均（全部书）：单视角 {_format_accuracy(holdout['single_view_accuracy'])} | "
          f"集成 {_format_accuracy(holdout['stacking_accuracy'])}")
    print(f"   宏平均召回（全部书）：单视角 {_format_accuracy(holdout['single_view_macro_recall'])} | "
          f"集成 {_format_accuracy(holdout['stacking_macro_recall'])}")
    if holdout["unevaluable_books"]:
        print(f"   不可评估（训练集缺失该类别）：{holdout['unevaluable_books']}")
        print(f"   加权平均（排除不可评估）：单视角 {_format_accuracy(holdout['single_view_accuracy_evaluable'])} | "
              f"集成 {_format_accuracy(holdout['stacking_accuracy_evaluable'])}")

    if holdout["stacking_accuracy"] is not None:
        drop = result["random_split"]["stacking_accuracy"] - holdout["stacking_accuracy"]
        print(f"\n5. 口径差异（随机切分 − 留一书）：{drop * 100:+.2f} 个百分点")
        print("   该差异近似等于「同书泄漏」带来的虚高幅度。")

    print(f"\n完成：集成分类器已保存至 {result['output_path']}")


if __name__ == "__main__":
    main()
