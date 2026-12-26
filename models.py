import re
from collections import Counter

import jieba
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

SENTENCE_SPLIT_RE = re.compile(r"[。？?！!]+")


def jieba_tokenizer(text):
    """模块级分词函数，可被 joblib pickle；不要直接传 jieba.lcut。"""
    return jieba.lcut(text)


def extract_structural_features(texts):
    """提取句法结构特征：平均句长、逗号密度、感叹号/问号密度。"""
    features = []

    for raw_text in texts:
        text = str(raw_text).strip()
        total_chars = len(text)

        if total_chars == 0:
            features.append([0.0, 0.0, 0.0])
            continue

        sentences = [
            sentence.strip()
            for sentence in SENTENCE_SPLIT_RE.split(text)
            if sentence.strip()
        ]
        sentence_count = len(sentences) if sentences else 1

        avg_sentence_length = total_chars / sentence_count
        comma_count = text.count("，") + text.count(",")
        emphasis_count = sum(text.count(mark) for mark in ("！", "!", "？", "?"))

        features.append([
            avg_sentence_length,
            comma_count / total_chars,
            emphasis_count / total_chars,
        ])

    return np.asarray(features, dtype=np.float32)


class MultiViewStackingClassifier(BaseEstimator, ClassifierMixin):
    """多视角 Stacking 分类器：语义视角 + 词汇/结构视角。

    元学习器的训练特征必须来自基模型在「没见过的样本」上的预测：
    在 fit 时对训练集做内层交叉验证，用折外（out-of-fold）预测喂给元学习器，
    避免基模型拿训练集自身的高置信预测把元学习器教成只会复读。
    三个分类器都开启类别平衡，避免网文样本占比高时压垮古典小类。
    """

    def __init__(self, inner_folds=3, random_state=42):
        self.inner_folds = inner_folds
        self.random_state = random_state
        self.svc = CalibratedClassifierCV(
            SVC(kernel="linear", class_weight="balanced", random_state=random_state),
            cv=3,
        )
        self.rf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=random_state,
        )
        self.meta_clf = LogisticRegression(max_iter=1000, class_weight="balanced")

    def _align_proba(self, model, X_view):
        """对齐不同基学习器的类别列顺序。"""
        proba = model.predict_proba(X_view)
        classes = getattr(self, "classes_", None)
        if classes is None or np.array_equal(model.classes_, classes):
            return proba

        aligned = np.zeros((proba.shape[0], len(classes)), dtype=np.float64)
        for col_idx, label in enumerate(model.classes_):
            target_idx = np.where(classes == label)[0]
            if len(target_idx):
                aligned[:, target_idx[0]] = proba[:, col_idx]
        return aligned

    def _build_meta_features(self, X, svc_model=None, rf_model=None):
        X_semantic, X_vocab_struct = X
        svc_model = svc_model or self.svc
        rf_model = rf_model or self.rf
        svc_proba = self._align_proba(svc_model, X_semantic)
        rf_proba = self._align_proba(rf_model, X_vocab_struct)
        return np.hstack([svc_proba, rf_proba])

    def _oof_meta_features(self, X, y):
        """内层交叉验证生成折外元特征，防止基模型预测泄漏进元学习器。"""
        n_classes = len(self.classes_)
        min_class_count = min(Counter(y.tolist()).values())
        n_splits = min(self.inner_folds, min_class_count)

        if n_splits < 2:
            # 样本太少无法内层切分时退化为直接拟合，仅作兜底
            svc_model = clone(self.svc).fit(X[0], y)
            rf_model = clone(self.rf).fit(X[1], y)
            return self._build_meta_features(X, svc_model, rf_model)

        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        meta_features = np.zeros((len(y), n_classes * 2), dtype=np.float64)
        for train_idx, valid_idx in splitter.split(np.zeros(len(y)), y):
            svc_model = clone(self.svc).fit(X[0][train_idx], y[train_idx])
            rf_model = clone(self.rf).fit(X[1][train_idx], y[train_idx])
            fold_features = self._build_meta_features(
                (X[0][valid_idx], X[1][valid_idx]),
                svc_model,
                rf_model,
            )
            meta_features[valid_idx] = fold_features
        return meta_features

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.asarray(sorted(set(y.tolist())))

        meta_features = self._oof_meta_features(X, y)
        self.meta_clf.fit(meta_features, y)

        self.svc.fit(X[0], y)
        self.rf.fit(X[1], y)
        return self

    def predict_proba(self, X):
        meta_features = self._build_meta_features(X)
        return self.meta_clf.predict_proba(meta_features)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.meta_clf.classes_[np.argmax(proba, axis=1)]
