"""Утилиты кластеризации и сравнения кластеров с истинными метками (лабораторная 4).

Важно: все функции этого модуля, кроме явно помеченных оценочных
(`cluster_label_metrics`, `cluster_fraud_table`, `hungarian_mapping`,
`score_by_cluster_fraud_rate`, `binary_metrics`), не используют целевую метку
`isFraud`. Целевая метка применяется ТОЛЬКО для оценки качества кластеризации
(сравнение меток, полученных без учителя, с истинными метками) — как требует
задание.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    completeness_score,
    confusion_matrix,
    f1_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
    v_measure_score,
)


def knee_point(sorted_values: np.ndarray) -> tuple[int, float]:
    """Колено («knee») монотонно возрастающей кривой: максимум расстояния до хорды.

    Используется для выбора eps в DBSCAN по графику k-расстояний (без учителя).
    Возвращает (индекс, значение) в отсортированном массиве.
    """
    values = np.asarray(sorted_values, dtype=np.float64)
    n = len(values)
    x = np.arange(n, dtype=np.float64)
    p1 = np.array([0.0, values[0]])
    p2 = np.array([n - 1.0, values[-1]])
    chord = p2 - p1
    chord = chord / np.linalg.norm(chord)
    pts = np.stack([x, values], axis=1) - p1
    # модуль векторного произведения (2D) = расстояние до прямой-хорды
    dist = np.abs(pts[:, 0] * chord[1] - pts[:, 1] * chord[0])
    idx = int(np.argmax(dist))
    return idx, float(values[idx])


def cluster_label_metrics(y_true: np.ndarray, labels: np.ndarray) -> dict:
    """Сравнение меток кластеризации с истинными метками (метрики без учителя vs y).

    Метка шума DBSCAN (-1) считается отдельным кластером (как есть); дополнительно
    возвращается доля шума и число кластеров без шума.
    """
    y_true = np.asarray(y_true).astype(np.int64)
    labels = np.asarray(labels).astype(np.int64)
    n = len(labels)
    unique = np.unique(labels)
    n_noise = int((labels == -1).sum())
    n_clusters = int(len(unique) - (1 if -1 in unique else 0))

    # чистота (purity): доля объектов, попавших в «свой» кластер большинства
    purity_num = 0
    for c in unique:
        mask = labels == c
        counts = np.bincount(y_true[mask], minlength=2)
        purity_num += int(counts.max())
    purity = purity_num / n

    return {
        "n": int(n),
        "n_clusters": n_clusters,
        "noise_share": float(n_noise / n),
        "ari": float(adjusted_rand_score(y_true, labels)),
        "ami": float(adjusted_mutual_info_score(y_true, labels)),
        "nmi": float(normalized_mutual_info_score(y_true, labels)),
        "homogeneity": float(homogeneity_score(y_true, labels)),
        "completeness": float(completeness_score(y_true, labels)),
        "v_measure": float(v_measure_score(y_true, labels)),
        "fowlkes_mallows": float(fowlkes_mallows_score(y_true, labels)),
        "purity": float(purity),
        "largest_cluster_share": float(pd.Series(labels).value_counts(normalize=True).iloc[0]),
    }


def cluster_fraud_table(y_true: np.ndarray, labels: np.ndarray,
                        method: str, variant: str) -> pd.DataFrame:
    """Доля мошенничества по кластерам (для интерпретации и сравнения с y)."""
    y_true = np.asarray(y_true).astype(np.int64)
    labels = np.asarray(labels).astype(np.int64)
    base = float(y_true.mean())
    rows = []
    for c in sorted(np.unique(labels)):
        mask = labels == c
        n = int(mask.sum())
        n_fraud = int(y_true[mask].sum())
        rate = n_fraud / n if n else float("nan")
        rows.append({
            "method": method, "variant": variant, "cluster": int(c),
            "n": n, "n_fraud": n_fraud, "fraud_rate": rate,
            "lift": rate / base if base > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def hungarian_mapping(labels_train: np.ndarray, y_train: np.ndarray,
                      labels_eval: np.ndarray) -> np.ndarray:
    """Оптимальное сопоставление кластеров с классами (венгерский алгоритм).

    Для k = 2 (или любого числа кластеров) строит матрицу сопряжённости
    «кластер × класс» на train, находит назначение кластеров классам, максимизирующее
    число совпадений, и применяет его к labels_eval. Возвращает бинарные предсказания
    (1 — мошенничество) для eval-выборки. Использует y только для оценки.
    """
    labels_train = np.asarray(labels_train).astype(np.int64)
    y_train = np.asarray(y_train).astype(np.int64)
    labels_eval = np.asarray(labels_eval).astype(np.int64)
    clusters = np.unique(labels_train)
    n_classes = 2
    cost = np.zeros((len(clusters), n_classes), dtype=np.int64)
    for i, c in enumerate(clusters):
        mask = labels_train == c
        cost[i, 0] = int((y_train[mask] == 0).sum())
        cost[i, 1] = int((y_train[mask] == 1).sum())
    rows, cols = linear_sum_assignment(-cost)
    mapping = {int(clusters[r]): int(col) for r, col in zip(rows, cols)}
    # если кластеров больше двух, остальные получают класс 0 (не мошенничество)
    return np.array([mapping.get(int(c), 0) for c in labels_eval], dtype=np.int8)


def score_by_cluster_fraud_rate(labels_train: np.ndarray, y_train: np.ndarray,
                                labels_eval: np.ndarray) -> np.ndarray:
    """Score для eval = доля мошенничества в соответствующем кластере train.

    Кластеры строятся без учителя; y используется только для оценки риска кластера
    (аналог «профиля риска» кластера). Неизвестные кластеры получают базовую долю.
    """
    labels_train = np.asarray(labels_train).astype(np.int64)
    y_train = np.asarray(y_train).astype(np.int64)
    labels_eval = np.asarray(labels_eval).astype(np.int64)
    base = float(y_train.mean())
    rates: dict[int, float] = {}
    for c in np.unique(labels_train):
        mask = labels_train == c
        rates[int(c)] = float(y_train[mask].mean())
    return np.array([rates.get(int(c), base) for c in labels_eval], dtype=np.float64)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   y_score: np.ndarray | None = None) -> dict:
    """Метрики бинарной классификации: путаница, precision/recall/F1, ROC-AUC/PR-AUC."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_score is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    return out


def top1_fraud_cluster_rule(labels_train: np.ndarray, y_train: np.ndarray,
                            labels_eval: np.ndarray) -> tuple[np.ndarray, int]:
    """Правило «один кластер — мошеннический»: выбирается кластер с максимальной
    долей fraud на train (исключая шум -1), на eval эти объекты помечаются как fraud."""
    labels_train = np.asarray(labels_train).astype(np.int64)
    y_train = np.asarray(y_train).astype(np.int64)
    labels_eval = np.asarray(labels_eval).astype(np.int64)
    best_cluster, best_rate = -2, -1.0
    for c in np.unique(labels_train):
        if c == -1:
            continue
        rate = float(y_train[labels_train == c].mean())
        if rate > best_rate:
            best_cluster, best_rate = int(c), rate
    pred = (labels_eval == best_cluster).astype(np.int8)
    return pred, best_cluster


def silhouette_on_subsample(X: np.ndarray, labels: np.ndarray,
                            sample_idx: np.ndarray) -> float:
    """Силуэт на подвыборке (без учителя); nan, если кластеров < 2."""
    labels = np.asarray(labels)[sample_idx]
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return float("nan")
    return float(silhouette_score(X[sample_idx][mask], labels[mask]))
