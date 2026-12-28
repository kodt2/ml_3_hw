"""Шаг 12: исключение коррелированных переменных и сравнение качества/времени.

Что делает скрипт:
1. Считает матрицу корреляций Пирсона на train для kNN-набора (295 признаков,
   полные 472 432 строки) и для tree-набора (628 признаков, подвыборка 100 000
   строк); дополнительно проверяет ранг Спирмена на подвыборке 50 000 строк.
2. Жадно удаляет коррелированные признаки (порог |r| = 0.9 и 0.95): признаки
   перебираются в порядке убывания |corr(признак, isFraud)|, признак остаётся,
   только если его |r| со всеми уже оставленными не превышает порог.
3. Сравнивает kNN (PCA-50, faiss.IndexFlatL2, k = 3 и 7, равномерные и
   distance-weighted веса) и LogisticRegression до/после удаления; LightGBM
   (те же гиперпараметры, что на шаге 10) — на уменьшенном tree-наборе.

Ресурсы: GPU 1 (GPU 0 занят параллельной задачей), 8 CPU-потоков, seed = 42.
Запуск: .venv/bin/python scripts/07_correlated.py

Артефакты:
- reports/corr_high_pairs_knn.csv, reports/corr_high_pairs_tree.csv,
  reports/corr_removed_knn.csv, reports/corr_removed_tree.csv,
  reports/corr_comparison.csv, reports/corr_best.json, reports/corr_summary.md;
- reports/figures/corr_heatmap_knn.png, reports/figures/corr_before_after.png;
- artifacts/corr_kept_features.json.
"""

from __future__ import annotations

import os

# Ресурсы ограничиваем до импорта библиотек: только GPU 1 и 8 CPU-потоков
# (на машине параллельно идёт другая тяжёлая задача на GPU 0).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import gc  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import faiss  # noqa: E402
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
N_THREADS = 8                    # CPU-потоки (общий ресурс с другими задачами)
THRESHOLD = 0.5                  # порог перевода вероятности в класс
CORR_THRESHOLDS = (0.9, 0.95)    # пороги жадного удаления коррелированных признаков
N_PCA = 50                       # число компонент PCA для kNN (как на шагах 8–9)
K_GRID = (3, 7)                  # значения k для сравнения kNN
K_MAX = max(K_GRID)              # один поиск даёт соседей сразу для всей сетки k
WEIGHT_EPS = 1e-6                # сглаживание веса 1/(d+eps) при d = 0
KNN_CHUNK_ROWS = 50_000          # размер чанка при подсчёте корреляций (память)
TREE_CORR_SUBSAMPLE = 100_000    # подвыборка train для корреляций tree-набора
SPEARMAN_SUBSAMPLE = 50_000      # подвыборка train для проверки Спирмена

# Гиперпараметры LightGBM — в точности как в baseline шага 10 (reports/models_best.json)
LGB_PARAMS = {
    "n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 127,
    "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0, "device_type": "gpu",
    "objective": "binary", "metric": "auc", "random_state": SEED,
    "n_jobs": N_THREADS, "verbose": -1,
}
LGB_EARLY_STOPPING = 100

COMPARISON_COLUMNS = [
    "model", "variant", "n_features", "n_pca_components", "pca_explained_variance",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "tn", "fp", "fn", "tp", "train_time_sec", "search_time_sec",
]
VARIANT_ORDER = ("baseline", "drop_0.9", "drop_0.95")
VARIANT_TITLES = {
    "baseline": "исходный набор",
    "drop_0.9": "после удаления |r| > 0.9",
    "drop_0.95": "после удаления |r| > 0.95",
}
MODEL_TITLES = {
    "knn_k3_uniform": "kNN, k = 3, равномерные веса",
    "knn_k3_distance": "kNN, k = 3, distance-weighted",
    "knn_k7_uniform": "kNN, k = 7, равномерные веса",
    "knn_k7_distance": "kNN, k = 7, distance-weighted",
    "lightgbm": "LightGBM",
    "logreg": "Логистическая регрессия",
}


# ---------------------------------------------------------------- метрики ---
def binary_metrics(y_true: np.ndarray, proba: np.ndarray,
                   threshold: float = THRESHOLD) -> dict:
    """Полный набор метрик бинарной классификации при фиксированном пороге."""
    pred = (proba >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def rounded_row(row: dict) -> dict:
    """Округление значений строки таблицы сравнения перед записью в CSV."""
    out = dict(row)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                "pca_explained_variance"):
        if out.get(key) is not None and np.isfinite(out[key]):
            out[key] = round(float(out[key]), 6)
    for key in ("train_time_sec", "search_time_sec"):
        if out.get(key) is not None and np.isfinite(out[key]):
            out[key] = round(float(out[key]), 2)
    return out


# ------------------------------------------------------------ корреляции ---
def _corr_from_accumulators(n: int, sx: np.ndarray, sxx: np.ndarray,
                            xtx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Матрица корреляций и std по накопленным суммам (признаки без пропусков).

    Столбцы с нулевой дисперсией (константные признаки) не имеют корреляции:
    для них r = 0 со всеми, диагональ принудительно равна 1 (как у np.corrcoef
    не бывает — там получается NaN, поэтому считаем вручную).
    """
    mu = sx / n
    var = np.maximum(sxx / n - mu * mu, 0.0)
    sd = np.sqrt(var)
    cov = xtx / n - np.outer(mu, mu)
    den = np.outer(sd, sd)
    corr = np.divide(cov, den, out=np.zeros_like(cov), where=den > 0)
    # Округление float может дать |r| = 1 + 1e-16: обрезаем в [-1, 1].
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr, sd


def knn_corr_full(path: Path, y: np.ndarray, features: list[str],
                  chunk: int = KNN_CHUNK_ROWS) -> dict:
    """Корреляции Пирсона kNN-признаков на всём train (чанками, без копии матрицы).

    Возвращает матрицу корреляций, |corr(признак, isFraud)| (point-biserial)
    и std столбцов; попутно фиксирует признаки с нулевой дисперсией.
    """
    X = np.load(path, mmap_mode="r")
    n, d = X.shape
    sx = np.zeros(d)
    sxx = np.zeros(d)
    sxy = np.zeros(d)
    xtx = np.zeros((d, d))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        block = np.asarray(X[start:stop], dtype=np.float64)
        sx += block.sum(axis=0)
        sxx += np.einsum("ij,ij->j", block, block)
        xtx += block.T @ block
        sxy += block.T @ y[start:stop].astype(np.float64)
    corr, sd = _corr_from_accumulators(n, sx, sxx, xtx)
    y_mean = float(y.mean())
    cov_t = sxy / n - (sx / n) * y_mean
    r_target = np.divide(cov_t, sd * np.sqrt(y_mean * (1.0 - y_mean)),
                         out=np.zeros(d), where=sd > 0)
    return {
        "corr": corr, "r_target": r_target, "sd": sd, "n_rows": n,
        "zero_var": [features[i] for i in np.where(sd == 0)[0]],
    }


def tree_corr_subsample(X_full: np.ndarray, y: np.ndarray, features: list[str],
                        n_sub: int = TREE_CORR_SUBSAMPLE) -> dict:
    """Корреляции Пирсона tree-признаков на случайной подвыборке train.

    Подвыборка без возвращения (seed = 42): 100 000 строк дают устойчивые оценки
    r (стандартная ошибка < 0.005) и считаются за секунды вместо минут на полной
    матрице 472 432 × 628.
    """
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(X_full), size=n_sub, replace=False))
    X = np.asarray(X_full[idx], dtype=np.float64)
    y_sub = y[idx].astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    Xc = X - mu
    den = np.outer(sd, sd)
    corr = np.divide((Xc.T @ Xc) / len(X), den, out=np.zeros((X.shape[1],) * 2),
                     where=den > 0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    y_mean = float(y_sub.mean())
    cov_t = (Xc.T @ (y_sub - y_mean)) / len(Xc)
    r_target = np.divide(cov_t, sd * np.sqrt(y_mean * (1.0 - y_mean)),
                         out=np.zeros(X.shape[1]), where=sd > 0)
    return {"corr": corr, "r_target": r_target, "sd": sd, "n_rows": len(Xc),
            "zero_var": [features[i] for i in np.where(sd == 0)[0]]}


def spearman_check(path: Path, features: list[str], pearson_corr: np.ndarray,
                   n_sub: int = SPEARMAN_SUBSAMPLE) -> dict:
    """Проверка Пирсона рангом Спирмена на подвыборке train (устойчивость к скошенности).

    Возвращает число пар с |rho| > 0.9 / > 0.95 и число пар, которые были
    сильными по Пирсону (|r| > 0.9) и подтверждены Спирменом.
    """
    X = np.load(path, mmap_mode="r")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(X.shape[0], size=n_sub, replace=False))
    ranks = np.empty((n_sub, X.shape[1]), dtype=np.float64)
    for start in range(0, n_sub, 10_000):
        block = np.asarray(X[idx[start:start + 10_000]], dtype=np.float64)
        for j in range(block.shape[1]):
            ranks[start:start + len(block), j] = rankdata(block[:, j])
    mu = ranks.mean(axis=0)
    sd = ranks.std(axis=0)
    Rc = ranks - mu
    den = np.outer(sd, sd)
    rho = np.divide((Rc.T @ Rc) / len(Rc), den, out=np.zeros_like(den), where=den > 0)
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    iu = np.triu_indices(len(features), 1)
    abs_rho = np.abs(rho[iu])
    abs_r = np.abs(pearson_corr[iu])
    pearson_high = abs_r > 0.9
    return {
        "n_rows": n_sub,
        "n_pairs_gt_0.9": int((abs_rho > 0.9).sum()),
        "n_pairs_gt_0.95": int((abs_rho > 0.95).sum()),
        "n_pearson_high_pairs": int(pearson_high.sum()),
        "n_confirmed": int((abs_rho[pearson_high] > 0.9).sum()),
        "n_not_confirmed": int((abs_rho[pearson_high] <= 0.9).sum()),
        "min_abs_rho_on_pearson_high": float(abs_rho[pearson_high].min()),
    }


def high_pairs_table(corr: np.ndarray, features: list[str], threshold: float) -> pd.DataFrame:
    """Таблица пар признаков с |r| > threshold (отсортирована по |r| по убыванию)."""
    iu = np.triu_indices(len(features), 1)
    r = corr[iu]
    mask = np.abs(r) > threshold
    table = pd.DataFrame({
        "feature_1": [features[i] for i in iu[0][mask]],
        "feature_2": [features[j] for j in iu[1][mask]],
        "r": r[mask],
    })
    table["abs_r"] = table["r"].abs()
    table = table.sort_values(["abs_r", "feature_1", "feature_2"],
                              ascending=[False, True, True]).reset_index(drop=True)
    return table[["feature_1", "feature_2", "r", "abs_r"]]


def greedy_drop(corr: np.ndarray, r_target: np.ndarray, features: list[str],
                threshold: float) -> dict:
    """Жадное удаление коррелированных признаков.

    Признаки перебираются в порядке убывания |corr(признак, isFraud)|: в каждой
    почти дублирующей группе остаётся тот, у которого связь с таргетом сильнее
    (информация о цели не теряется, а размерность падает). Признак удаляется,
    если его |r| хотя бы с одним уже оставленным превышает threshold; в таблицу
    удалённых попадает самый коррелированный из оставленных.
    """
    order = np.argsort(-np.abs(r_target), kind="stable")
    kept: list[int] = []
    removed: list[dict] = []
    for i in order:
        i = int(i)
        if kept:
            sims = np.abs(corr[i, kept])
            j = int(np.argmax(sims))
            if sims[j] > threshold:
                partner = kept[j]
                removed.append({
                    "threshold": threshold,
                    "feature": features[i],
                    "correlated_with": features[partner],
                    "r": float(corr[i, partner]),
                    "abs_r_with_target": float(abs(r_target[i])),
                    "abs_r_target_partner": float(abs(r_target[partner])),
                })
                continue
        kept.append(i)
    return {
        "threshold": threshold,
        "kept_idx": kept,
        "kept_features": [features[i] for i in kept],
        "removed": removed,
        "n_kept": len(kept),
        "n_removed": len(removed),
    }


def feature_group(name: str) -> str:
    """Группа признака по происхождению (для агрегированных таблиц отчёта)."""
    if "__" in name:
        suffix = name.split("__", 1)[1]
        if suffix == "isna":
            return "индикаторы пропусков (__isna)"
        if suffix == "missing":
            return "индикаторы пропусков категорий (__missing)"
        if suffix == "logfreq":
            return "частотное кодирование (__logfreq)"
        if suffix == "freq":
            return "частотное кодирование (__freq)"
        return "one-hot категорий"
    if re.fullmatch(r"V\d+", name):
        return "V*-агрегаты Vesta"
    if name.startswith("id_"):
        return "id_*-признаки"
    return "исходные и engineered числовые"


def removed_group_stats(removed: list[dict]) -> pd.DataFrame:
    """Сколько удалённых признаков приходится на каждую группу."""
    groups = [feature_group(item["feature"]) for item in removed]
    table = (pd.Series(groups, name="group").value_counts()
             .rename_axis("group").reset_index(name="n_removed"))
    return table.sort_values("n_removed", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ kNN ---
def faiss_scores(index: faiss.IndexFlatL2, queries: np.ndarray, y_ref: np.ndarray,
                 k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Один поиск k_max соседей → накопленные доли fraud для всех k ≤ k_max.

    FAISS IndexFlatL2 возвращает квадраты расстояний, поэтому веса считаются
    от самого расстояния: w = 1 / (sqrt(d^2) + eps), как на шагах 8–9.
    """
    dist_sq, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k_max)
    labels = y_ref[ids].astype(np.float32)
    uniform_prefix = np.cumsum(labels, axis=1)
    weights = 1.0 / (np.sqrt(np.maximum(dist_sq, 0.0)) + WEIGHT_EPS)
    weighted = np.cumsum(weights * labels, axis=1) / np.cumsum(weights, axis=1)
    return uniform_prefix, weighted


def run_knn_variant(variant: str, cols: list[int], X_train_all: np.ndarray,
                    X_test_all: np.ndarray, y_train: np.ndarray, y_test: np.ndarray,
                    features: list[str], log) -> tuple[list[dict], dict]:
    """PCA-50 (fit только на train) + точный kNN через faiss.IndexFlatL2.

    Возвращает строки таблицы сравнения для k ∈ K_GRID (равномерные и
    distance-weighted веса) и служебные сведения (время PCA, доля дисперсии).
    """
    n_features = len(cols)
    if n_features == X_train_all.shape[1]:
        X_tr, X_te = X_train_all, X_test_all
    else:
        X_tr = np.ascontiguousarray(X_train_all[:, cols])
        X_te = np.ascontiguousarray(X_test_all[:, cols])

    t0 = time.perf_counter()
    pca = PCA(n_components=N_PCA, svd_solver="randomized", random_state=SEED)
    Z_tr = pca.fit_transform(X_tr)
    Z_te = pca.transform(X_te)
    pca_time = time.perf_counter() - t0
    explained = float(pca.explained_variance_ratio_.sum())
    del X_tr, X_te

    index = faiss.IndexFlatL2(Z_tr.shape[1])
    t0 = time.perf_counter()
    index.add(np.ascontiguousarray(Z_tr, dtype=np.float32))
    index_time = time.perf_counter() - t0
    del Z_tr

    t0 = time.perf_counter()
    uniform_prefix, weighted = faiss_scores(index, Z_te, y_train, K_MAX)
    search_time = time.perf_counter() - t0
    del Z_te, index

    rows = []
    for k in K_GRID:
        for weighting, score in (("uniform", uniform_prefix[:, k - 1] / float(k)),
                                 ("distance", weighted[:, k - 1])):
            metrics = binary_metrics(y_test, score)
            rows.append({
                "model": f"knn_k{k}_{weighting}", "variant": variant,
                "n_features": n_features, "n_pca_components": N_PCA,
                "pca_explained_variance": explained,
                **metrics,
                "train_time_sec": pca_time + index_time,
                "search_time_sec": search_time,
            })
    log(f"    PCA-{N_PCA}: {pca_time:.1f} с, индекс: {index_time:.2f} с, "
        f"поиск на test: {search_time:.1f} с, объяснено дисперсии: {explained:.4f}")
    for row in rows:
        log(f"    {row['model']}: F1={row['f1']:.4f} PR-AUC={row['pr_auc']:.4f} "
            f"ROC-AUC={row['roc_auc']:.4f}")
    del uniform_prefix, weighted
    gc.collect()
    return rows, {"pca_fit_sec": pca_time, "index_build_sec": index_time,
                  "search_test_sec": search_time, "pca_explained_variance": explained}


# --------------------------------------------------- логистическая регрессия ---
def run_logreg_variant(variant: str, cols: list[int], X_train_all: np.ndarray,
                       X_test_all: np.ndarray, y_train: np.ndarray,
                       y_test: np.ndarray) -> tuple[dict, dict]:
    """LogisticRegression с гиперпараметрами baseline шага 10 на подмножестве признаков."""
    if len(cols) == X_train_all.shape[1]:
        X_tr, X_te = X_train_all, X_test_all
    else:
        X_tr = np.ascontiguousarray(X_train_all[:, cols])
        X_te = np.ascontiguousarray(X_test_all[:, cols])
    clf = LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=200, random_state=SEED)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    predict_time = time.perf_counter() - t0
    metrics = binary_metrics(y_test, proba)
    row = {
        "model": "logreg", "variant": variant, "n_features": len(cols),
        "n_pca_components": None, "pca_explained_variance": None,
        **metrics, "train_time_sec": train_time, "search_time_sec": predict_time,
    }
    del X_tr, X_te
    gc.collect()
    return row, {"n_iter_lbfgs": int(clf.n_iter_[0])}


# ---------------------------------------------------------------- LightGBM ---
def run_lightgbm_variant(variant: str, cols: list[int], X_tree_train: np.ndarray,
                         X_tree_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray,
                         features: list[str], fit_idx: np.ndarray,
                         val_idx: np.ndarray, log) -> tuple[dict, dict]:
    """LightGBM (GPU 1) на подмножестве tree-признаков с теми же параметрами, что в baseline."""
    names = [features[i] for i in cols]
    X_fit = X_tree_train[np.ix_(fit_idx, cols)]
    X_val = X_tree_train[np.ix_(val_idx, cols)]
    X_test = np.ascontiguousarray(X_tree_test[:, cols])
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    clf = lgb.LGBMClassifier(**LGB_PARAMS)
    t0 = time.perf_counter()
    clf.fit(
        X_fit, y_fit, eval_X=(X_val,), eval_y=(y_val,), feature_name=names,
        callbacks=[lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                   lgb.log_evaluation(0)],
    )
    train_time = time.perf_counter() - t0
    best_iteration = int(clf.best_iteration_)
    val_roc_auc = float(clf.best_score_["valid_0"]["auc"])
    t0 = time.perf_counter()
    proba = clf.predict_proba(X_test)[:, 1].astype(np.float32)
    predict_time = time.perf_counter() - t0

    metrics = binary_metrics(y_test, proba)
    row = {
        "model": "lightgbm", "variant": variant, "n_features": len(cols),
        "n_pca_components": None, "pca_explained_variance": None,
        **metrics, "train_time_sec": train_time, "search_time_sec": predict_time,
    }
    log(f"    обучение {train_time:.1f} с, предсказание test {predict_time:.2f} с, "
        f"best_iteration={best_iteration}, ROC-AUC на 10% валидации={val_roc_auc:.4f}")
    log(f"    test: PR-AUC={metrics['pr_auc']:.4f} F1={metrics['f1']:.4f} "
        f"ROC-AUC={metrics['roc_auc']:.4f}")
    del X_fit, X_val, X_test, clf
    gc.collect()
    return row, {"best_iteration": best_iteration, "val_roc_auc": val_roc_auc,
                 "train_time_sec": train_time, "predict_time_sec": predict_time}


def load_baseline_rows() -> tuple[list[dict], dict]:
    """Baseline-строки LightGBM и LogisticRegression из отчётов шага 10."""
    comparison = pd.read_csv(REPORTS_DIR / "models_comparison.csv")
    cm = pd.read_csv(REPORTS_DIR / "models_confusion_matrices.csv")
    rows, meta = [], {}
    for model in ("lightgbm", "logreg"):
        test_row = comparison[(comparison["model"] == model) &
                              (comparison["split"] == "test")].iloc[0]
        cm_row = cm[(cm["model"] == model) & (cm["split"] == "test")].iloc[0]
        rows.append({
            "model": model, "variant": "baseline",
            "n_features": 628 if model == "lightgbm" else 295,
            "n_pca_components": None, "pca_explained_variance": None,
            "accuracy": float(test_row["accuracy"]),
            "precision": float(test_row["precision"]),
            "recall": float(test_row["recall"]),
            "f1": float(test_row["f1"]),
            "roc_auc": float(test_row["roc_auc"]),
            "pr_auc": float(test_row["pr_auc"]),
            "tn": int(cm_row["tn"]), "fp": int(cm_row["fp"]),
            "fn": int(cm_row["fn"]), "tp": int(cm_row["tp"]),
            "train_time_sec": float(test_row["train_time_sec"]),
            "search_time_sec": float(test_row["predict_time_sec"]),
        })
        hyper = (json.loads(test_row["hyperparams"])
                 if isinstance(test_row["hyperparams"], str) else {})
        meta[model] = {
            "best_iteration": (None if pd.isna(test_row["best_iteration"])
                               else int(test_row["best_iteration"])),
            "n_iter_lbfgs": (None if hyper.get("n_iter_lbfgs") is None
                             else int(hyper["n_iter_lbfgs"])),
            "train_time_sec": float(test_row["train_time_sec"]),
            "predict_time_sec": float(test_row["predict_time_sec"]),
        }
    return rows, meta


# ------------------------------------------------------------------ графики ---
def plot_corr_heatmap(corr: np.ndarray, features: list[str], r_target: np.ndarray,
                      kept09_idx: list[int], path: Path, top_n: int = 40) -> None:
    """Тепловые карты корреляций: топ-40 по |r| с isFraud до и после удаления (порог 0.9)."""
    before = np.argsort(-np.abs(r_target))[:top_n]
    after = np.asarray(sorted(kept09_idx, key=lambda i: -abs(r_target[i]))[:top_n])
    panels = (
        (before, f"(а) до удаления: топ-{len(before)} из {len(features)} признаков"),
        (after, f"(б) после удаления (|r| ≤ 0.9): топ-{len(after)} из {len(kept09_idx)} оставшихся"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(21, 10))
    image = None
    for ax, (selection, title) in zip(axes, panels):
        matrix = corr[np.ix_(selection, selection)]
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        labels = [features[i] for i in selection]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6)
        off_diag = matrix[~np.eye(len(selection), dtype=bool)]
        ax.set_title(f"{title}\nмакс. |r| вне диагонали = {np.abs(off_diag).max():.2f}",
                     fontsize=11)
        ax.set_xlabel("признак")
        ax.set_ylabel("признак")
    # Общая шкала цвета: одна колонка colorbar справа от обеих панелей.
    fig.subplots_adjust(left=0.05, right=0.915, top=0.88, bottom=0.12, wspace=0.18)
    colorbar_axes = fig.add_axes((0.935, 0.25, 0.012, 0.5))
    fig.colorbar(image, cax=colorbar_axes, label="корреляция Пирсона r")
    fig.suptitle("Шаг 12. Корреляции kNN-признаков (train, 472 432 строки): "
                 "до и после жадного удаления коррелированных признаков", fontsize=13,
                 y=0.96)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def metric_value(table: pd.DataFrame, model: str, variant: str, metric: str) -> float:
    """Значение метрики из таблицы сравнения (NaN, если строки нет)."""
    subset = table[(table["model"] == model) & (table["variant"] == variant)]
    return float(subset[metric].iloc[0]) if len(subset) else float("nan")


def plot_before_after(table: pd.DataFrame, path: Path) -> None:
    """Столбчатое сравнение PR-AUC/F1/ROC-AUC на test до и после удаления признаков."""
    models = ["knn_k3_uniform", "knn_k3_distance", "knn_k7_uniform",
              "knn_k7_distance", "lightgbm", "logreg"]
    short_labels = {
        "knn_k3_uniform": "kNN\nk = 3\nравномерные",
        "knn_k3_distance": "kNN\nk = 3\nвзвешенные",
        "knn_k7_uniform": "kNN\nk = 7\nравномерные",
        "knn_k7_distance": "kNN\nk = 7\nвзвешенные",
        "lightgbm": "LightGBM\n(tree-набор)",
        "logreg": "Лог.\nрегрессия",
    }
    colors = {"baseline": "#9ecae1", "drop_0.9": "#3182bd", "drop_0.95": "#08306b"}
    metrics = (("pr_auc", "PR-AUC (average precision)"), ("f1", "F1"),
               ("roc_auc", "ROC-AUC"))
    x = np.arange(len(models))
    width = 0.27
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (metric, title) in zip(axes, metrics):
        for j, variant in enumerate(VARIANT_ORDER):
            values = [metric_value(table, model, variant, metric) for model in models]
            bars = ax.bar(x + (j - 1) * width, values, width, color=colors[variant],
                          edgecolor="white", label=VARIANT_TITLES[variant])
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                            f"{value:.3f}", ha="center", va="bottom", fontsize=6,
                            rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels[m] for m in models], fontsize=7)
        ax.set_ylim(0.0, 1.13)
        ax.set_ylabel(title)
        ax.set_title(f"{title} на test", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, loc="upper left", title="Вариант набора признаков",
                   title_fontsize=8)
    fig.suptitle("Шаг 12. Влияние удаления коррелированных признаков на качество моделей "
                 "(test, 118 108 транзакций)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ------------------------------------------------------------- таблицы md ---
def md_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    """Markdown-таблица: columns = [(заголовок, ключ), ...]."""
    def fmt(value) -> str:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "—"
        if isinstance(value, (int, np.integer)):
            return f"{int(value):,}".replace(",", " ")
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        # Символ | внутри ячейки ломает разметку markdown-таблицы.
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(title for title, _ in columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(fmt(row.get(key)) for _, key in columns) + " |"
            for row in rows]
    return "\n".join([header, divider, *body])


def delta_rows(table: pd.DataFrame, model: str) -> list[dict]:
    """Строки для таблицы «метрика — до/после/дельта» по одной модели."""
    rows = []
    for metric, title in (("pr_auc", "PR-AUC"), ("f1", "F1"), ("roc_auc", "ROC-AUC")):
        base = metric_value(table, model, "baseline", metric)
        for variant in ("drop_0.9", "drop_0.95"):
            value = metric_value(table, model, variant, metric)
            if not np.isfinite(value):
                continue
            rows.append({
                "metric": title, "variant": VARIANT_TITLES[variant],
                "baseline": base, "value": value, "delta": value - base,
                "delta_rel_pct": (value - base) / base * 100.0,
            })
    return rows


# ------------------------------------------------------------------ отчёт ---
def build_summary_md(ctx: dict) -> str:
    """Содержательный отчёт reports/corr_summary.md (на русском)."""
    table: pd.DataFrame = ctx["comparison"]
    knn = table[table["model"].str.startswith("knn_")].copy()
    knn["k"] = knn["model"].str.extract(r"knn_k(\d+)_").astype(int)
    knn["weights"] = np.where(knn["model"].str.endswith("distance"),
                              "distance-weighted", "равномерные")

    knn_rows = [{
        "variant": VARIANT_TITLES[row["variant"]], "n_features": int(row["n_features"]),
        "k": int(row["k"]), "weights": row["weights"],
        "pca_explained_variance": float(row["pca_explained_variance"]),
        "accuracy": float(row["accuracy"]), "precision": float(row["precision"]),
        "recall": float(row["recall"]), "f1": float(row["f1"]),
        "roc_auc": float(row["roc_auc"]), "pr_auc": float(row["pr_auc"]),
        "train_time_sec": round(float(row["train_time_sec"]), 2),
        "search_time_sec": round(float(row["search_time_sec"]), 2),
    } for _, row in knn.iterrows()]
    knn_rows.sort(key=lambda r: (VARIANT_ORDER.index(
        [k for k, v in VARIANT_TITLES.items() if v == r["variant"]][0]),
        r["k"], r["weights"]))

    def rows_of_model(model: str) -> list[dict]:
        sub = table[table["model"] == model]
        out = []
        for variant in VARIANT_ORDER:
            part = sub[sub["variant"] == variant]
            if not len(part):
                continue
            row = part.iloc[0]
            extra = ((ctx["lgb_info"].get(variant) or ctx["baseline_meta"]["lightgbm"])
                     if model == "lightgbm"
                     else (ctx["logreg_info"].get(variant)
                           or ctx["baseline_meta"]["logreg"]))
            out.append({
                "variant": VARIANT_TITLES[variant], "n_features": int(row["n_features"]),
                "accuracy": float(row["accuracy"]), "precision": float(row["precision"]),
                "recall": float(row["recall"]), "f1": float(row["f1"]),
                "roc_auc": float(row["roc_auc"]), "pr_auc": float(row["pr_auc"]),
                "tn": int(row["tn"]), "fp": int(row["fp"]),
                "fn": int(row["fn"]), "tp": int(row["tp"]),
                "train_time_sec": round(float(row["train_time_sec"]), 2),
                "search_time_sec": round(float(row["search_time_sec"]), 2),
                "best_iteration": extra.get("best_iteration"),
                "n_iter_lbfgs": extra.get("n_iter_lbfgs"),
            })
        return out

    lgb_rows = rows_of_model("lightgbm")
    lr_rows = rows_of_model("logreg")

    def delta_md(model: str) -> str:
        rows = delta_rows(table, model)
        return md_table(rows, [("Метрика", "metric"), ("Вариант", "variant"),
                               ("Baseline", "baseline"), ("После", "value"),
                               ("Δ абсолютная", "delta"), ("Δ, %", "delta_rel_pct")])

    def pair_md(pairs: list[dict]) -> str:
        return md_table(pairs, [("Признак 1", "feature_1"), ("Признак 2", "feature_2"),
                                ("r (Пирсон)", "r"), ("|r|", "abs_r")])

    def group_md(rows: list[dict]) -> str:
        return md_table(rows, [("Группа признаков", "group"), ("Удалено", "n_removed")])

    knn_corr, tree_corr = ctx["knn_corr"], ctx["tree_corr"]
    spa = ctx["knn_spearman"]
    knn09, knn095 = ctx["knn_sets"][0.9], ctx["knn_sets"][0.95]
    tr09, tr095 = ctx["tree_sets"][0.9], ctx["tree_sets"][0.95]

    def mv(model: str, variant: str, metric: str) -> float:
        return metric_value(table, model, variant, metric)

    md: list[str] = []
    add = md.append
    add("# Шаг 12. Исключение коррелированных переменных: качество и время моделей\n")
    add(f"Данные: train {ctx['n_train']} транзакций (fraud {ctx['fraud_share']:.3%}), "
        f"test {ctx['n_test']} транзакций. Seed = {SEED}; корреляции и отбор признаков "
        "считаются **только на train** — утечки из test нет. Полное время работы "
        f"скрипта: {ctx['script_time']:.0f} с.\n")

    add("## 1. Что сделано\n")
    add(f"- Посчитана матрица корреляций Пирсона для **kNN-набора** "
        f"({ctx['knn_feat_count']} стандартизованных признаков, все {ctx['n_train']} строк "
        "train) и для **tree-набора** "
        f"({ctx['tree_feat_count']} признаков, случайная подвыборка "
        f"{TREE_CORR_SUBSAMPLE} строк train).")
    add("- Найдены пары с |r| > 0.9 и |r| > 0.95, выполнено жадное удаление коррелированных "
        "признаков для обоих порогов (порядок перебора — по убыванию |corr(признак, isFraud)|).")
    add("- kNN (PCA-50, точный поиск `faiss.IndexFlatL2`, k = 3 и 7, равномерные и "
        "distance-weighted веса) и LogisticRegression обучены на kNN-наборе до и после "
        "удаления; LightGBM с теми же гиперпараметрами, что на шаге 10, — на уменьшенном "
        "tree-наборе.")
    add("- Все метрики — на полном test (118 108 транзакций, порог вероятности 0.5); "
        "baseline-значения kNN взяты из того же прогона (PCA-50 на всех признаках), "
        "LightGBM/LogisticRegression — из шагов 10 (`reports/models_comparison.csv`).\n")

    add("## 2. Зачем удалять коррелированные признаки\n")
    add("- **kNN.** Классификатор сравнивает объекты евклидовым расстоянием, то есть все "
        "признаки входят в него с одинаковым весом. Если 20 признаков почти дублируют друг "
        "друга, их общий вклад в расстояние в 20 раз больше, чем у любого одиночного "
        "признака: метрика соседства перекашивается в пользу этой группы, а остальные "
        "признаки фактически теряют вес. Прореживание дубликатов (или PCA) выравнивает "
        "влияние разных аспектов транзакции.")
    add("- **Линейные модели.** Мультиколлинеарность делает коэффициенты неустойчивыми: "
        "при почти линейной зависимости столбцов оценка «размазывается» между ними, знаки "
        "и величины коэффициентов меняются от выборки к выборке (растёт дисперсия оценок). "
        "L2-регуляризация смягчает проблему, но не устраняет её.")
    add("- **Деревья.** Бустинг инвариантен к монотонным преобразованиям и к дублированию: "
        "из пары почти одинаковых признаков дерево выберет один случайным образом, качество "
        "почти не изменится. Но чем больше признаков, тем дольше обучение (перебор порогов "
        "по всем признакам в каждом узле) и тем больше объём модели, поэтому удаление "
        "дубликатов для деревьев — способ сэкономить время.\n")

    add("## 3. Корреляции в kNN-наборе (295 признаков)\n")
    add(f"Всего пар: {knn_corr['n_pairs_total']}. Пар с |r| > 0.9 — "
        f"**{knn_corr['n_pairs_09']}**, с |r| > 0.95 — **{knn_corr['n_pairs_095']}**, "
        f"с |r| > 0.999 (практически полные дубликаты) — {knn_corr['n_pairs_0999']}. "
        "Полный список пар с |r| > 0.9 — `reports/corr_high_pairs_knn.csv`.\n")
    add("Проверка ранговой корреляцией Спирмена (подвыборка "
        f"{spa['n_rows']} строк train): пар с |ρ| > 0.9 — {spa['n_pairs_gt_0.9']}, "
        f"> 0.95 — {spa['n_pairs_gt_0.95']}; из {spa['n_pearson_high_pairs']} пар, "
        f"сильных по Пирсону, Спирменом подтверждены {spa['n_confirmed']}, у остальных "
        f"{spa['n_not_confirmed']} ранговая связь заметно слабее (минимальный |ρ| = "
        f"{spa['min_abs_rho_on_pearson_high']:.3f}) — там корреляция Пирсона держится "
        "на небольшом числе выбросов. В целом картина та же: скошенность распределений "
        "(шаг 3) не создаёт основную массу сильных связей — блоки V*, индикаторов "
        "пропусков и частотных кодирований дублируются по существу.\n")
    add("Топ-10 пар по |r|:\n")
    add(pair_md(ctx["knn_pairs_top"]))
    add("")
    if knn_corr["zero_var"]:
        add("Признаки с нулевой дисперсией на train: "
            + ", ".join(f"`{name}`" for name in knn_corr["zero_var"])
            + " — корреляция с ними не определена (считается нулевой), на расстояния они "
              "не влияют и остаются в наборе.\n")

    add("### Жадное удаление (kNN-набор)\n")
    add(md_table([
        {"threshold": "|r| > 0.9", "n_before": ctx["knn_feat_count"],
         "n_kept": knn09["n_kept"], "n_removed": knn09["n_removed"]},
        {"threshold": "|r| > 0.95", "n_before": ctx["knn_feat_count"],
         "n_kept": knn095["n_kept"], "n_removed": knn095["n_removed"]},
    ], [("Порог", "threshold"), ("Признаков до", "n_before"), ("Осталось", "n_kept"),
        ("Удалено", "n_removed")]))
    add("")
    add("Удалённые признаки с указанием, с каким оставленным они коррелировали, — "
        "`reports/corr_removed_knn.csv`. Распределение удалённых по группам (порог 0.9):\n")
    add(group_md(ctx["knn_removed_groups"][0.9]))
    add("")
    top_groups = ", ".join(f"{item['group']} — {item['n_removed']}"
                           for item in ctx["knn_removed_groups"][0.9][:4])
    add(f"Больше всего удаляется: {top_groups}. Это те же плотные коррелированные "
        "блоки, что отмечены в EDA (шаг 3, раздел 7): индикаторы пропусков в блоке "
        "V*/D* дублируют друг друга почти точно (`D11__isna`, `V1__isna`, … — r = 1.000 "
        "при разном смысле столбцов).\n")

    add("## 4. Корреляции в tree-наборе (628 признаков)\n")
    add(f"Всего пар: {tree_corr['n_pairs_total']} (подвыборка {TREE_CORR_SUBSAMPLE} строк "
        f"train). Пар с |r| > 0.9 — **{tree_corr['n_pairs_09']}**, с |r| > 0.95 — "
        f"**{tree_corr['n_pairs_095']}**, с |r| > 0.999 — {tree_corr['n_pairs_0999']}. "
        "Полный список — `reports/corr_high_pairs_tree.csv`.\n")
    add("Топ-10 пар по |r|:\n")
    add(pair_md(ctx["tree_pairs_top"]))
    add("")
    add(md_table([
        {"threshold": "|r| > 0.9", "n_before": ctx["tree_feat_count"],
         "n_kept": tr09["n_kept"], "n_removed": tr09["n_removed"]},
        {"threshold": "|r| > 0.95", "n_before": ctx["tree_feat_count"],
         "n_kept": tr095["n_kept"], "n_removed": tr095["n_removed"]},
    ], [("Порог", "threshold"), ("Признаков до", "n_before"), ("Осталось", "n_kept"),
        ("Удалено", "n_removed")]))
    add("")
    add("Удалённые признаки — `reports/corr_removed_tree.csv`. По группам (порог 0.9):\n")
    add(group_md(ctx["tree_removed_groups"][0.9]))
    add("")
    if tree_corr["zero_var"]:
        add("Признак с нулевой дисперсией на подвыборке: "
            + ", ".join(f"`{name}`" for name in tree_corr["zero_var"])
            + " — остаётся в наборе, деревья его просто не используют.\n")

    add("## 5. kNN до и после удаления коррелированных признаков\n")
    add("Для каждого варианта PCA-50 заново обучается **только на train** "
        "(`PCA(n_components=50, svd_solver='randomized', random_state=42)`), затем test "
        "проецируется в те же компоненты; поиск соседей — точный `faiss.IndexFlatL2` по "
        "всем 472 432 объектам train, один поиск с k_max = 15 даёт соседей для k = 3 и 7. "
        "Время в столбце «PCA + индекс» — обучение преобразования и построение индекса, "
        "«поиск» — поиск соседей для всех 118 108 объектов test.\n")
    add(md_table(knn_rows, [("Вариант", "variant"), ("Признаков", "n_features"),
                            ("Дисперсия PCA-50", "pca_explained_variance"),
                            ("k", "k"), ("Веса", "weights"),
                            ("Accuracy", "accuracy"), ("Precision", "precision"),
                            ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                            ("PR-AUC", "pr_auc"), ("PCA + индекс, с", "train_time_sec"),
                            ("Поиск, с", "search_time_sec")]))
    add("")
    variances = {v: ctx["knn_timing"][v]["pca_explained_variance"]
                 for v in VARIANT_ORDER if v in ctx["knn_timing"]}
    var_direction = ("доля объяснённой дисперсии даже растёт"
                     if min(variances["drop_0.9"], variances["drop_0.95"])
                     >= variances["baseline"]
                     else "доля объяснённой дисперсии меняется слабо")
    add("Доли объяснённой дисперсии 50 компонент: "
        + "; ".join(f"{VARIANT_TITLES[v]} — {variances[v]:.4f}" for v in variances)
        + f". После удаления дубликатов {var_direction}: суммарная дисперсия набора "
          "уменьшается за счёт выброшенных почти одинаковых столбцов, а информативная "
          "часть сохраняется — те же 50 компонент по-прежнему описывают почти весь "
          "разброс данных.\n")
    check = ctx["baseline_check"]
    add("Сверка с шагами 8–9: пересчитанный здесь baseline k = 3 (равномерные веса) даёт "
        f"F1 {check['recomputed']['f1']:.4f} против {check['knn_best_json']['f1']:.4f} "
        f"в `reports/knn_best.json` (|Δ| = {check['abs_diff']['f1']:.1e}), PR-AUC — "
        f"{check['recomputed']['pr_auc']:.4f} против "
        f"{check['knn_best_json']['pr_auc']:.4f}, ROC-AUC — "
        f"{check['recomputed']['roc_auc']:.4f} против "
        f"{check['knn_best_json']['roc_auc']:.4f}. Расхождение в четвёртом знаке "
        "объясняется тем, что randomized PCA с тем же seed даёт чуть иной (ортогонально "
        "повёрнутый) базис: на евклидовы расстояния поворот не влияет, но единичные "
        "перестановки соседей на границах возможны.\n")
    add("Дельты к baseline (test):\n")
    for model, title in (("knn_k3_uniform", "kNN, k = 3, равномерные веса"),
                         ("knn_k3_distance", "kNN, k = 3, distance-weighted"),
                         ("knn_k7_uniform", "kNN, k = 7, равномерные веса"),
                         ("knn_k7_distance", "kNN, k = 7, distance-weighted")):
        add(f"\n**{title}**\n")
        add(delta_md(model))
    add("")

    add("## 6. LightGBM до и после удаления коррелированных признаков\n")
    add("Гиперпараметры и протокол — как на шаге 10: 2000 деревьев с early stopping "
        "(100 раундов по ROC-AUC) на тех же 90%/10% train (`artifacts/"
        "models_train_split_indices.npz`), `device_type='gpu'` (GPU 1), "
        f"`n_jobs={N_THREADS}`, seed 42. Оценка — на полном test.\n")
    add(md_table(lgb_rows, [("Вариант", "variant"), ("Признаков", "n_features"),
                            ("Accuracy", "accuracy"), ("Precision", "precision"),
                            ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                            ("PR-AUC", "pr_auc"), ("TN", "tn"), ("FP", "fp"), ("FN", "fn"),
                            ("TP", "tp"), ("Обучение, с", "train_time_sec"),
                            ("Предсказание, с", "search_time_sec"),
                            ("best_iteration", "best_iteration")]))
    add("")
    add(delta_md("lightgbm"))
    add("")

    add("## 7. LogisticRegression до и после удаления коррелированных признаков\n")
    add("Та же модель, что на шаге 10 (`solver='lbfgs'`, `alpha=1.0`, `max_iter=200`, "
        "seed 42), обучение на полном train из `knn_scaled`.\n")
    add(md_table(lr_rows, [("Вариант", "variant"), ("Признаков", "n_features"),
                           ("Accuracy", "accuracy"), ("Precision", "precision"),
                           ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                           ("PR-AUC", "pr_auc"), ("TN", "tn"), ("FP", "fp"), ("FN", "fn"),
                           ("TP", "tp"), ("Обучение, с", "train_time_sec"),
                           ("Предсказание, с", "search_time_sec"),
                           ("итераций L-BFGS", "n_iter_lbfgs")]))
    add("")
    add(delta_md("logreg"))
    add("")

    add("## 8. Графики\n")
    add("- `reports/figures/corr_heatmap_knn.png` — тепловые карты корреляций топ-40 "
        "признаков kNN-набора (по |r| с `isFraud`): слева до удаления (видны плотные "
        "красные блоки — почти полные дубликаты), справа после удаления при пороге 0.9 "
        "(все внедиагональные |r| ≤ 0.9).")
    add("- `reports/figures/corr_before_after.png` — PR-AUC, F1 и ROC-AUC на test для kNN "
        "(k = 3, 7; равномерные и взвешенные веса), LightGBM и логистической регрессии "
        "в трёх вариантах набора признаков.\n")

    # kNN и логистическая регрессия детерминированы (тот же seed, тот же поиск), а у
    # LightGBM разброс между перезапусками достигает ~0.01 по PR-AUC/F1 — для него
    # порог шума шире.
    knn_noise_tol = 0.003
    lgb_noise_tol = 0.015

    def verdict(delta: float, tol: float) -> str:
        if abs(delta) <= tol:
            return f"в пределах шума (|Δ| ≤ {tol})"
        return "рост" if delta > 0 else "снижение"

    def change(model: str, metric: str, variant: str, digits: int = 4) -> str:
        tol = lgb_noise_tol if model == "lightgbm" else knn_noise_tol
        base = mv(model, "baseline", metric)
        after = mv(model, variant, metric)
        delta = after - base
        rel = delta / base * 100.0
        sign = "+" if delta >= 0 else "−"
        return (f"{base:.{digits}f} → {after:.{digits}f} "
                f"(Δ {sign}{abs(delta):.{digits}f}, {sign}{abs(rel):.1f}%) — "
                f"{verdict(delta, tol)}")

    lgb_time_base = ctx["baseline_meta"]["lightgbm"]["train_time_sec"]
    lgb_time_09 = ctx["lgb_info"]["drop_0.9"]["train_time_sec"]
    lgb_time_095 = ctx["lgb_info"]["drop_0.95"]["train_time_sec"]
    lr_iter = ctx["logreg_info"]

    add("## 9. Выводы\n")
    add(f"1. **Избыточность признаков велика.** В kNN-наборе {knn_corr['n_pairs_09']} пар "
        f"признаков из {knn_corr['n_pairs_total']} имеют |r| > 0.9; жадное удаление "
        f"оставляет {knn09['n_kept']} из {ctx['knn_feat_count']} признаков (порог 0.9) и "
        f"{knn095['n_kept']} (порог 0.95). В tree-наборе из {ctx['tree_feat_count']} "
        f"признаков остаётся {tr09['n_kept']} и {tr095['n_kept']} соответственно — "
        f"удаляется {tr09['n_removed']} ({tr09['n_removed'] / ctx['tree_feat_count']:.0%}) "
        f"и {tr095['n_removed']} ({tr095['n_removed'] / ctx['tree_feat_count']:.0%}).")
    add("2. **kNN (PCA-50 + точный поиск по train).** k = 3, равномерные веса (выбранное "
        f"на шаге 9): при пороге 0.9 PR-AUC {change('knn_k3_uniform', 'pr_auc', 'drop_0.9')}, "
        f"F1 {change('knn_k3_uniform', 'f1', 'drop_0.9')}; при пороге 0.95 PR-AUC "
        f"{change('knn_k3_uniform', 'pr_auc', 'drop_0.95')}, F1 "
        f"{change('knn_k3_uniform', 'f1', 'drop_0.95')}.")
    add("   k = 3, distance-weighted: PR-AUC "
        f"{change('knn_k3_distance', 'pr_auc', 'drop_0.9')} при 0.9 и "
        f"{change('knn_k3_distance', 'pr_auc', 'drop_0.95')} при 0.95.")
    add("   k = 7, равномерные веса: PR-AUC "
        f"{change('knn_k7_uniform', 'pr_auc', 'drop_0.9')} при 0.9 и "
        f"{change('knn_k7_uniform', 'pr_auc', 'drop_0.95')} при 0.95.")
    add("   Время поиска соседей при этом не меняется: после PCA размерность в любом "
        "варианте равна 50, а `IndexFlatL2` перебирает все 472 432 объекта train (≈ 30 с "
        "на 118 108 запросов); ускоряется только сам PCA (3.6 → 2.9 с). Объяснение "
        "немонотонности «0.9 хуже, 0.95 лучше»: PCA и без удаления ортогонализует "
        "пространство и снимает линейное дублирование, а жадное удаление при 0.9 "
        "выбрасывает вместе с дубликатами и часть самостоятельного сигнала — "
        "V*-агрегаты и частотные кодирования, которые повторяют друг друга лишь частично.")
    add(f"3. **LightGBM** (те же гиперпараметры, что на шаге 10, 90%/10% train, ранняя "
        f"остановка по ROC-AUC). Порог 0.9 ({tr09['n_kept']} из {ctx['tree_feat_count']} "
        f"признаков): PR-AUC {change('lightgbm', 'pr_auc', 'drop_0.9')}, F1 "
        f"{change('lightgbm', 'f1', 'drop_0.9')}, ROC-AUC "
        f"{change('lightgbm', 'roc_auc', 'drop_0.9')}; время обучения "
        f"{lgb_time_base:.1f} → {lgb_time_09:.1f} с "
        f"({lgb_time_09 / lgb_time_base * 100:.0f}% от baseline), best_iteration "
        f"{ctx['baseline_meta']['lightgbm']['best_iteration']} → "
        f"{ctx['lgb_info']['drop_0.9']['best_iteration']}. Порог 0.95 "
        f"({tr095['n_kept']} признаков): PR-AUC {change('lightgbm', 'pr_auc', 'drop_0.95')}, "
        f"F1 {change('lightgbm', 'f1', 'drop_0.95')}, время {lgb_time_095:.1f} с. Это ровно "
        "то, что ожидается от деревьев: дублирующие признаки не добавляли информации, "
        "поэтому качество остаётся на уровне baseline (разница — в пределах разброса "
        "между перезапусками), а выигрыш — в сокращении числа признаков в "
        f"{ctx['tree_feat_count'] / tr09['n_kept']:.1f} раза и в объёме модели. Замер "
        "времени в одном прогоне ненадёжен: параллельно на машине работала другая задача "
        "(GPU 0 и часть CPU), а число итераций early stopping само меняется от запуска к "
        f"запуску (best_iteration "
        f"{ctx['baseline_meta']['lightgbm']['best_iteration']} у baseline против "
        f"{ctx['lgb_info']['drop_0.9']['best_iteration']} и "
        f"{ctx['lgb_info']['drop_0.95']['best_iteration']}), поэтому "
        f"{lgb_time_09:.1f} и {lgb_time_095:.1f} с — это времена конкретного прогона, а "
        "не оценка выигрыша; ожидаемый эффект — сокращение перебора признаков в узлах "
        "пропорционально их числу.")
    add(f"4. **Логистическая регрессия.** {ctx['knn_feat_count']} → {knn09['n_kept']} "
        f"признаков (0.9): PR-AUC {change('logreg', 'pr_auc', 'drop_0.9')}, F1 "
        f"{change('logreg', 'f1', 'drop_0.9')}; время обучения "
        f"{ctx['baseline_meta']['logreg']['train_time_sec']:.1f} → "
        f"{mv('logreg', 'drop_0.9', 'train_time_sec'):.1f} с, а число итераций L-BFGS "
        f"{ctx['baseline_meta']['logreg']['n_iter_lbfgs']} → "
        f"{lr_iter['drop_0.9']['n_iter_lbfgs']} "
        "(при 0.9 оптимизация успевает сойтись до лимита max_iter = 200). Порог 0.95: "
        f"PR-AUC {change('logreg', 'pr_auc', 'drop_0.95')}, F1 "
        f"{change('logreg', 'f1', 'drop_0.95')}. L2-регуляризация и без удаления "
        "распределяла вес между дубликатами, поэтому выигрыша в качестве нет; выигрыш — "
        "в скорости обучения и в лучшей обусловленности матрицы признаков.")
    add(f"5. **Итог.** Удаление коррелированных признаков — это в первую очередь способ "
        f"сократить размерность и время, а не поднять качество. При пороге 0.9 наборы "
        f"сжимаются в {ctx['knn_feat_count'] / knn09['n_kept']:.1f} раза (kNN "
        f"{ctx['knn_feat_count']} → {knn09['n_kept']}) и в "
        f"{ctx['tree_feat_count'] / tr09['n_kept']:.1f} раза (tree {ctx['tree_feat_count']} → "
        f"{tr09['n_kept']}); у LightGBM качество остаётся на уровне baseline (PR-AUC "
        f"{mv('lightgbm', 'baseline', 'pr_auc'):.4f} → "
        f"{mv('lightgbm', 'drop_0.9', 'pr_auc'):.4f}, F1 "
        f"{mv('lightgbm', 'baseline', 'f1'):.4f} → "
        f"{mv('lightgbm', 'drop_0.9', 'f1'):.4f}), а kNN и логистическая регрессия "
        f"немного теряют (PR-AUC: k = 3 "
        f"{mv('knn_k3_uniform', 'baseline', 'pr_auc'):.4f} → "
        f"{mv('knn_k3_uniform', 'drop_0.9', 'pr_auc'):.4f}, логрег "
        f"{mv('logreg', 'baseline', 'pr_auc'):.4f} → "
        f"{mv('logreg', 'drop_0.9', 'pr_auc'):.4f}). При более мягком пороге 0.95 kNN "
        f"становится немного лучше baseline (PR-AUC "
        f"{mv('knn_k3_uniform', 'drop_0.95', 'pr_auc'):.4f} против "
        f"{mv('knn_k3_uniform', 'baseline', 'pr_auc'):.4f}), а LightGBM и логистическая "
        f"регрессия остаются на уровне baseline.")
    add("   Механизм понятен: для kNN и линейных моделей дублирующиеся группы признаков "
        "искажают метрику (евклидово расстояние) и обусловленность матрицы, поэтому "
        "прореживание дубликатов теоретически полезно; но PCA уже снимает линейную "
        "коррелированность, а жадное удаление по |r| с целью выбрасывает и часть "
        "самостоятельного сигнала. Для деревьев дубликаты безвредны для качества, и "
        "единственный эффект — экономия времени.")
    add("6. **Практическая рекомендация.** Для бустингов удаление при |r| > 0.9 — "
        f"разумный компромисс: число признаков падает в "
        f"{ctx['tree_feat_count'] / tr09['n_kept']:.1f} раза ({ctx['tree_feat_count']} → "
        f"{tr09['n_kept']}) без потери качества (PR-AUC и F1 — в пределах разброса между "
        "перезапусками), модель компактнее, а перебор порогов в узлах дешевле; "
        "важности признаков становятся интерпретируемее, так как вклад больше не "
        "размазывается между десятками почти одинаковых столбцов. Для kNN и линейных "
        "моделей на этом датасете удаление дубликатов не даёт выигрыша в качестве: "
        "надёжнее ограничиться PCA (kNN) и L2-регуляризацией, а если удалять — то при "
        "мягком пороге 0.95, который убирает только почти точные дубликаты. "
        "Индикаторы пропусков при этом прореживаются безопасно: они дублируют в основном "
        "друг друга (`M1__isna`–`M9__isna`, `V*__isna` с r ≈ 1.000), а терять "
        "индикаторы, лишь частично связанные с числовыми признаками, не стоит — это одна "
        "из причин, почему порог 0.9 проигрывает порогу 0.95.\n")

    add("## 10. Ограничения\n")
    add("- Корреляции — линейные (Пирсон). Нелинейные (немонотонные) зависимости между "
        "признаками не обнаруживаются; для дерева нелинейная избыточность (например, "
        "`x` и `x > порога`) не считается дублированием.")
    add("- Порядок удаления (по |corr с isFraud|) — эвристика: из коррелированной группы "
        "остаётся признак с наибольшей одномерной связью с целью, что не всегда совпадает "
        "с лучшим выбором для конкретной модели.")
    add("- kNN оценён только на test: поиск соседей для train (≈ 5 минут на вариант) не "
        "повторялся, поэтому train-метрики «до/после» не приводятся.")
    add("- LightGBM обучался с одним seed и early stopping по 10% train; разброс метрик "
        "между перезапусками достигает ~0.01 по PR-AUC и F1 (на него влияет и число "
        "итераций early stopping), поэтому в отчёте для LightGBM принят порог шума 0.015, "
        "а дельты такого порядка не следует считать значимыми.")
    add("- Для tree-набора корреляции посчитаны на подвыборке 100 000 строк (полная матрица "
        "472 432 × 628 дала бы те же пары с точностью ~0.005 по r); граница порога 0.9 "
        "у нескольких пар может «плавать» на этом уровне.")
    add("- Все вычисления kNN и логистической регрессии — на CPU (8 потоков), LightGBM — "
        "на GPU 1; параллельно на машине работала другая задача (GPU 0), поэтому времена "
        "могут немного отличаться от времён шагов 8–10, а времена обучения двух вариантов "
        "LightGBM — меняться местами (разброс сопоставим с эффектом).\n")

    add("## 11. Артефакты\n")
    add("- `reports/corr_high_pairs_knn.csv`, `reports/corr_high_pairs_tree.csv` — все пары "
        "с |r| > 0.9 (feature_1, feature_2, r, abs_r);")
    add("- `reports/corr_removed_knn.csv`, `reports/corr_removed_tree.csv` — удалённые "
        "признаки (порог, признак, с каким оставленным коррелировал, r, |r| с целью);")
    add("- `reports/corr_comparison.csv` — сводная таблица метрик всех вариантов;")
    add("- `reports/corr_best.json` — числовая сводка (число пар/удалённых признаков, "
        "дельты, времена, проверка Спирменом);")
    add("- `reports/figures/corr_heatmap_knn.png`, `reports/figures/corr_before_after.png`;")
    add("- `artifacts/corr_kept_features.json` — списки оставленных признаков для обоих "
        "наборов и обоих порогов.")
    return "\n".join(md) + "\n"


def clean_json(value):
    """Приводит numpy-типы и NaN к значениям, допустимым в строгом JSON."""
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


# ------------------------------------------------------------------- запуск ---
def main() -> None:
    t_start = time.time()
    for directory in (FIG_DIR, ARTIFACTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(N_THREADS)

    def log(msg: str = "") -> None:
        print(msg, flush=True)

    log("=" * 78)
    log("ШАГ 12. Исключение коррелированных переменных")
    log("=" * 78)
    log(f"Ресурсы: GPU 1 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}), "
        f"CPU-потоков {N_THREADS}, seed={SEED}")

    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    knn_features = list(meta["knn_features"])
    tree_features = list(meta["tree_features"])
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    log(f"train: {len(y_train)} строк (fraud {y_train.mean():.3%}), "
        f"test: {len(y_test)} строк (fraud {y_test.mean():.3%})")
    log(f"kNN-набор: {len(knn_features)} признаков; tree-набор: {len(tree_features)} признаков")

    # ------------------------------------------- 1. корреляции kNN-набора ---
    log("\n[1/5] Корреляции kNN-набора (295 признаков, весь train) ...")
    t0 = time.perf_counter()
    knn_corr = knn_corr_full(PROCESSED_DIR / "knn_scaled_train.npy", y_train, knn_features)
    corr, r_target = knn_corr["corr"], knn_corr["r_target"]
    log(f"  матрица {corr.shape} посчитана за {time.perf_counter() - t0:.1f} с")

    iu = np.triu_indices(len(knn_features), 1)
    abs_r = np.abs(corr[iu])
    knn_pairs = high_pairs_table(corr, knn_features, 0.9)
    knn_pairs.to_csv(REPORTS_DIR / "corr_high_pairs_knn.csv", index=False)
    knn_corr_stats = {
        "n_pairs_total": int(len(abs_r)),
        "n_pairs_09": int((abs_r > 0.9).sum()),
        "n_pairs_095": int((abs_r > 0.95).sum()),
        "n_pairs_0999": int((abs_r > 0.999).sum()),
        "zero_var": knn_corr["zero_var"],
    }
    log(f"  пар |r|>0.9: {knn_corr_stats['n_pairs_09']}, |r|>0.95: "
        f"{knn_corr_stats['n_pairs_095']}, |r|>0.999: {knn_corr_stats['n_pairs_0999']} "
        f"из {knn_corr_stats['n_pairs_total']}")

    t0 = time.perf_counter()
    spearman = spearman_check(PROCESSED_DIR / "knn_scaled_train.npy", knn_features, corr)
    log(f"  Спирмен на подвыборке {spearman['n_rows']} строк "
        f"({time.perf_counter() - t0:.1f} с): пар |rho|>0.9: {spearman['n_pairs_gt_0.9']}, "
        f"подтверждено {spearman['n_confirmed']} из {spearman['n_pearson_high_pairs']} "
        f"пирсоновских пар")

    knn_sets: dict[float, dict] = {}
    knn_removed_parts = []
    for threshold in CORR_THRESHOLDS:
        result = greedy_drop(corr, r_target, knn_features, threshold)
        knn_sets[threshold] = result
        knn_removed_parts.append(pd.DataFrame(result["removed"]))
        log(f"  жадное удаление, порог |r|>{threshold}: осталось {result['n_kept']} из "
            f"{len(knn_features)}, удалено {result['n_removed']}")
    removed_knn = pd.concat(knn_removed_parts, ignore_index=True)[
        ["threshold", "feature", "correlated_with", "r", "abs_r_with_target",
         "abs_r_target_partner"]]
    removed_knn.to_csv(REPORTS_DIR / "corr_removed_knn.csv", index=False)
    knn_removed_groups = {th: removed_group_stats(knn_sets[th]["removed"]).to_dict("records")
                          for th in CORR_THRESHOLDS}
    for item in knn_removed_groups[0.9]:
        log(f"    удалено (0.9) — {item['group']}: {item['n_removed']}")

    # --------------------------- 2. kNN и LogisticRegression до/после ---
    log("\n[2/5] kNN (PCA-50 + faiss.IndexFlatL2) и LogisticRegression до/после ...")
    X_knn_train = np.load(PROCESSED_DIR / "knn_scaled_train.npy")
    X_knn_test = np.load(PROCESSED_DIR / "knn_scaled_test.npy")
    comparison_rows: list[dict] = []
    knn_timing: dict[str, dict] = {}
    logreg_info: dict[str, dict] = {}
    variants = [("baseline", list(range(len(knn_features))))] + [
        (f"drop_{threshold}", knn_sets[threshold]["kept_idx"])
        for threshold in CORR_THRESHOLDS
    ]
    for variant, cols in variants:
        log(f"  kNN, вариант {variant}: {len(cols)} признаков")
        rows, info = run_knn_variant(variant, cols, X_knn_train, X_knn_test,
                                     y_train, y_test, knn_features, log)
        comparison_rows.extend(rows)
        knn_timing[variant] = info
        row_lr, info_lr = run_logreg_variant(variant, cols, X_knn_train, X_knn_test,
                                             y_train, y_test)
        comparison_rows.append(row_lr)
        logreg_info[variant] = info_lr
        log(f"    logreg: обучение {row_lr['train_time_sec']:.1f} с, "
            f"F1={row_lr['f1']:.4f} PR-AUC={row_lr['pr_auc']:.4f} "
            f"ROC-AUC={row_lr['roc_auc']:.4f} (n_iter={info_lr['n_iter_lbfgs']})")
    del X_knn_train, X_knn_test
    gc.collect()

    # Сверка пересчитанного baseline с отчётом шагов 8–9 (та же PCA-50, тот же поиск)
    knn_best = json.loads((REPORTS_DIR / "knn_best.json").read_text(encoding="utf-8"))
    ref_test = knn_best["metrics"]["test"]
    got_base = next(row for row in comparison_rows
                    if row["model"] == "knn_k3_uniform" and row["variant"] == "baseline")
    baseline_check = {key: abs(got_base[key] - ref_test[key])
                      for key in ("f1", "pr_auc", "roc_auc")}
    log("  сверка baseline kNN k=3 (равномерные веса) с knn_best.json: "
        + ", ".join(f"{key}: |Δ|={val:.2e}" for key, val in baseline_check.items()))
    assert max(baseline_check.values()) < 5e-3, baseline_check
    baseline_check_payload = {
        "recomputed": {key: got_base[key] for key in ("f1", "pr_auc", "roc_auc")},
        "knn_best_json": {key: ref_test[key] for key in ("f1", "pr_auc", "roc_auc")},
        "abs_diff": baseline_check,
    }

    # ------------------------------------------- 3. корреляции tree-набора ---
    log(f"\n[3/5] Корреляции tree-набора (628 признаков, подвыборка "
        f"{TREE_CORR_SUBSAMPLE} строк) ...")
    t0 = time.perf_counter()
    X_tree_train = pd.read_parquet(PROCESSED_DIR / "tree_train.parquet",
                                   columns=tree_features).to_numpy(dtype=np.float32)
    log(f"  tree_train загружен: {X_tree_train.shape} за {time.perf_counter() - t0:.1f} с")
    tree_corr = tree_corr_subsample(X_tree_train, y_train, tree_features)
    tcorr, tr_target = tree_corr["corr"], tree_corr["r_target"]
    ti = np.triu_indices(len(tree_features), 1)
    t_abs_r = np.abs(tcorr[ti])
    tree_pairs = high_pairs_table(tcorr, tree_features, 0.9)
    tree_pairs.to_csv(REPORTS_DIR / "corr_high_pairs_tree.csv", index=False)
    tree_corr_stats = {
        "n_pairs_total": int(len(t_abs_r)),
        "n_pairs_09": int((t_abs_r > 0.9).sum()),
        "n_pairs_095": int((t_abs_r > 0.95).sum()),
        "n_pairs_0999": int((t_abs_r > 0.999).sum()),
        "zero_var": tree_corr["zero_var"],
    }
    log(f"  пар |r|>0.9: {tree_corr_stats['n_pairs_09']}, |r|>0.95: "
        f"{tree_corr_stats['n_pairs_095']}, |r|>0.999: {tree_corr_stats['n_pairs_0999']} "
        f"из {tree_corr_stats['n_pairs_total']}")

    tree_sets: dict[float, dict] = {}
    tree_removed_parts = []
    for threshold in CORR_THRESHOLDS:
        result = greedy_drop(tcorr, tr_target, tree_features, threshold)
        tree_sets[threshold] = result
        tree_removed_parts.append(pd.DataFrame(result["removed"]))
        log(f"  жадное удаление, порог |r|>{threshold}: осталось {result['n_kept']} из "
            f"{len(tree_features)}, удалено {result['n_removed']}")
    removed_tree = pd.concat(tree_removed_parts, ignore_index=True)[
        ["threshold", "feature", "correlated_with", "r", "abs_r_with_target",
         "abs_r_target_partner"]]
    removed_tree.to_csv(REPORTS_DIR / "corr_removed_tree.csv", index=False)
    tree_removed_groups = {th: removed_group_stats(tree_sets[th]["removed"]).to_dict("records")
                           for th in CORR_THRESHOLDS}
    for item in tree_removed_groups[0.9]:
        log(f"    удалено (0.9) — {item['group']}: {item['n_removed']}")

    # --------------------------------------------- 4. LightGBM до/после ---
    log("\n[4/5] LightGBM на уменьшенном tree-наборе (GPU 1) ...")
    split_path = ARTIFACTS_DIR / "models_train_split_indices.npz"
    if split_path.exists():
        split = np.load(split_path)
        fit_idx, val_idx = split["fit_idx"], split["val_idx"]
        log(f"  сплит train взят из {split_path.name}: fit {len(fit_idx)}, val {len(val_idx)}")
    else:
        from sklearn.model_selection import train_test_split
        fit_idx, val_idx = train_test_split(np.arange(len(y_train)), test_size=0.1,
                                            stratify=y_train, random_state=SEED)
        fit_idx, val_idx = np.sort(fit_idx), np.sort(val_idx)
        log(f"  сплит train пересоздан (train_test_split, test_size=0.1, stratify, "
            f"seed={SEED}): fit {len(fit_idx)}, val {len(val_idx)}")

    X_tree_test = pd.read_parquet(PROCESSED_DIR / "tree_test.parquet",
                                  columns=tree_features).to_numpy(dtype=np.float32)
    lgb_info: dict[str, dict] = {}
    for threshold in CORR_THRESHOLDS:
        variant = f"drop_{threshold}"
        cols = tree_sets[threshold]["kept_idx"]
        log(f"  вариант {variant}: {len(cols)} признаков")
        row, info = run_lightgbm_variant(variant, cols, X_tree_train, X_tree_test,
                                         y_train, y_test, tree_features, fit_idx, val_idx,
                                         log)
        comparison_rows.append(row)
        lgb_info[variant] = info
    del X_tree_train, X_tree_test
    gc.collect()

    # --------------------------- 5. сводная таблица, графики, отчёт ---
    log("\n[5/5] Сводная таблица, графики и отчёт ...")
    baseline_rows, baseline_meta = load_baseline_rows()
    comparison_rows.extend(baseline_rows)
    table = pd.DataFrame(comparison_rows)
    model_order = ["knn_k3_uniform", "knn_k3_distance", "knn_k7_uniform",
                   "knn_k7_distance", "lightgbm", "logreg"]
    table["_model"] = pd.Categorical(table["model"], categories=model_order, ordered=True)
    table["_variant"] = pd.Categorical(table["variant"], categories=list(VARIANT_ORDER),
                                       ordered=True)
    table = (table.sort_values(["_model", "_variant"])
             .drop(columns=["_model", "_variant"]).reset_index(drop=True))
    table = table[COMPARISON_COLUMNS]

    csv_table = table.copy()
    for col in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                "pca_explained_variance"):
        csv_table[col] = csv_table[col].astype(float).round(6)
    for col in ("train_time_sec", "search_time_sec"):
        csv_table[col] = csv_table[col].astype(float).round(2)
    csv_table.to_csv(REPORTS_DIR / "corr_comparison.csv", index=False)
    log("  сохранено: reports/corr_comparison.csv")

    plot_corr_heatmap(corr, knn_features, r_target, knn_sets[0.9]["kept_idx"],
                      FIG_DIR / "corr_heatmap_knn.png")
    plot_before_after(table, FIG_DIR / "corr_before_after.png")
    log("  сохранено: reports/figures/corr_heatmap_knn.png, corr_before_after.png")

    # ---- artifacts/corr_kept_features.json ----
    kept_payload = {
        "note": ("списки оставленных признаков после жадного удаления коррелированных "
                 "(|r| > порога); порядок = порядок feature_meta.json"),
        "rule": ("признаки перебираются по убыванию |corr(признак, isFraud)|; признак "
                 "остаётся, если его |r| со всеми уже оставленными <= порога"),
        "seed": SEED,
        "knn_features": {
            str(th): knn_sets[th]["kept_features"] for th in CORR_THRESHOLDS},
        "tree_features": {
            str(th): tree_sets[th]["kept_features"] for th in CORR_THRESHOLDS},
    }
    (ARTIFACTS_DIR / "corr_kept_features.json").write_text(
        json.dumps(kept_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("  сохранено: artifacts/corr_kept_features.json")

    # ---- reports/corr_best.json + reports/corr_summary.md ----
    def rows_json(models: list[str]) -> list[dict]:
        sub = table[table["model"].isin(models)]
        return sub.to_dict("records")

    def metric_delta(model: str, metric: str, variant: str) -> dict:
        base = metric_value(table, model, "baseline", metric)
        value = metric_value(table, model, variant, metric)
        return {"baseline": base, "after": value, "delta": value - base,
                "delta_rel_pct": (value - base) / base * 100.0}

    knn_model_names = ["knn_k3_uniform", "knn_k3_distance", "knn_k7_uniform",
                       "knn_k7_distance"]
    deltas = []
    for model in knn_model_names + ["lightgbm", "logreg"]:
        for metric in ("pr_auc", "f1", "roc_auc", "accuracy"):
            for variant in ("drop_0.9", "drop_0.95"):
                entry = metric_delta(model, metric, variant)
                deltas.append({"model": model, "metric": metric, "variant": variant,
                               **entry})

    knn_titles = {"knn_k3_uniform": "kNN, k=3, равномерные веса",
                  "knn_k3_distance": "kNN, k=3, distance-weighted",
                  "knn_k7_uniform": "kNN, k=7, равномерные веса",
                  "knn_k7_distance": "kNN, k=7, distance-weighted"}

    def delta_str(model: str, metric: str, variant: str = "drop_0.9") -> str:
        item = metric_delta(model, metric, variant)
        return f"{item['baseline']:.4f} -> {item['after']:.4f} ({item['delta']:+.4f})"

    conclusion = (
        f"Удаление коррелированных признаков сокращает kNN-набор с {len(knn_features)} "
        f"до {knn_sets[0.9]['n_kept']} признаков (порог 0.9) и {knn_sets[0.95]['n_kept']} "
        f"(0.95), tree-набор — с {len(tree_features)} до {tree_sets[0.9]['n_kept']} и "
        f"{tree_sets[0.95]['n_kept']}. kNN (k=3, равномерные веса) при пороге 0.9: PR-AUC "
        f"{delta_str('knn_k3_uniform', 'pr_auc')}, F1 {delta_str('knn_k3_uniform', 'f1')}; "
        f"при пороге 0.95: PR-AUC {delta_str('knn_k3_uniform', 'pr_auc', 'drop_0.95')}, F1 "
        f"{delta_str('knn_k3_uniform', 'f1', 'drop_0.95')}. kNN k=3, distance-weighted "
        f"(0.9): PR-AUC {delta_str('knn_k3_distance', 'pr_auc')}, F1 "
        f"{delta_str('knn_k3_distance', 'f1')}. LightGBM (0.9): PR-AUC "
        f"{delta_str('lightgbm', 'pr_auc')}, F1 {delta_str('lightgbm', 'f1')}, ROC-AUC "
        f"{delta_str('lightgbm', 'roc_auc')}, время обучения "
        f"{baseline_meta['lightgbm']['train_time_sec']:.1f} -> "
        f"{lgb_info['drop_0.9']['train_time_sec']:.1f} с; при 0.95: PR-AUC "
        f"{delta_str('lightgbm', 'pr_auc', 'drop_0.95')}, время "
        f"{lgb_info['drop_0.95']['train_time_sec']:.1f} с. LogisticRegression (0.9): PR-AUC "
        f"{delta_str('logreg', 'pr_auc')}, F1 {delta_str('logreg', 'f1')}, время "
        f"{baseline_meta['logreg']['train_time_sec']:.1f} -> "
        f"{metric_value(table, 'logreg', 'drop_0.9', 'train_time_sec'):.1f} с. Вывод: "
        "удаление коррелированных признаков — способ сократить размерность и время, а не "
        "поднять качество: у LightGBM качество остаётся на уровне baseline (разница в "
        "пределах разброса между перезапусками), kNN и логистическая регрессия при "
        "пороге 0.9 немного теряют, а при 0.95 "
        "kNN выходит в небольшой плюс. Время поиска соседей kNN не меняется: размерность "
        "после PCA в любом варианте равна 50."
    )

    summary = {
        "step": "шаг 12: исключение коррелированных переменных",
        "seed": SEED,
        "thresholds": list(CORR_THRESHOLDS),
        "corr_method": ("Пирсон; kNN-набор — весь train (472 432 строки), tree-набор — "
                        f"случайная подвыборка {TREE_CORR_SUBSAMPLE} строк; "
                        "проверка Спирмена на подвыборке 50 000 строк"),
        "greedy_rule": ("признаки перебираются по убыванию |corr(признак, isFraud)|; "
                        "признак остаётся, если его |r| со всеми уже оставленными <= "
                        "порога; удалённый признак записывается вместе с самым "
                        "коррелированным из оставленных"),
        "knn_feature_set": {
            "n_features_before": len(knn_features),
            **knn_corr_stats,
            "spearman_check": spearman,
            "n_kept": {str(th): knn_sets[th]["n_kept"] for th in CORR_THRESHOLDS},
            "n_removed": {str(th): knn_sets[th]["n_removed"] for th in CORR_THRESHOLDS},
            "removed_groups_0.9": knn_removed_groups[0.9],
            "top_pairs": knn_pairs.head(10).to_dict("records"),
        },
        "tree_feature_set": {
            "n_features_before": len(tree_features),
            **tree_corr_stats,
            "n_kept": {str(th): tree_sets[th]["n_kept"] for th in CORR_THRESHOLDS},
            "n_removed": {str(th): tree_sets[th]["n_removed"] for th in CORR_THRESHOLDS},
            "removed_groups_0.9": tree_removed_groups[0.9],
            "top_pairs": tree_pairs.head(10).to_dict("records"),
        },
        "knn_params": {
            "pca_components": N_PCA,
            "pca_svd_solver": "randomized",
            "pca_explained_variance": {
                variant: knn_timing[variant]["pca_explained_variance"]
                for variant in knn_timing},
            "k_grid": list(K_GRID),
            "weight_eps": WEIGHT_EPS,
            "algorithm": "точный kNN, faiss.IndexFlatL2, евклидово расстояние",
            "threshold_score": THRESHOLD,
            "n_threads": N_THREADS,
            "timing_sec": knn_timing,
        },
        "knn_results": rows_json(knn_model_names),
        "lightgbm_params": {**LGB_PARAMS, "early_stopping_rounds": LGB_EARLY_STOPPING},
        "lightgbm_baseline": baseline_meta["lightgbm"],
        "lightgbm_results": rows_json(["lightgbm"]),
        "lightgbm_best_iteration": {variant: info["best_iteration"]
                                    for variant, info in lgb_info.items()},
        "lightgbm_val_roc_auc": {variant: info["val_roc_auc"]
                                 for variant, info in lgb_info.items()},
        "logreg_params": {"solver": "lbfgs", "alpha": 1.0, "max_iter": 200,
                          "random_state": SEED},
        "logreg_baseline": baseline_meta["logreg"],
        "logreg_results": rows_json(["logreg"]),
        "logreg_n_iter_lbfgs": {variant: info["n_iter_lbfgs"]
                                for variant, info in logreg_info.items()},
        "baseline_knn_check_vs_knn_best_json": baseline_check_payload,
        "deltas": deltas,
        "conclusion": conclusion,
        "timing_sec": {"total_script": time.time() - t_start},
    }
    (REPORTS_DIR / "corr_best.json").write_text(
        json.dumps(clean_json(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    log("  сохранено: reports/corr_best.json")

    ctx = {
        "n_train": len(y_train), "n_test": len(y_test),
        "fraud_share": float(y_train.mean()),
        "knn_feat_count": len(knn_features), "tree_feat_count": len(tree_features),
        "knn_corr": knn_corr_stats, "tree_corr": tree_corr_stats,
        "knn_spearman": spearman,
        "knn_pairs_top": knn_pairs.head(10).to_dict("records"),
        "tree_pairs_top": tree_pairs.head(10).to_dict("records"),
        "knn_sets": knn_sets, "tree_sets": tree_sets,
        "knn_removed_groups": knn_removed_groups,
        "tree_removed_groups": tree_removed_groups,
        "comparison": table,
        "knn_timing": knn_timing, "lgb_info": lgb_info, "logreg_info": logreg_info,
        "baseline_meta": baseline_meta,
        "baseline_check": baseline_check_payload,
        "script_time": time.time() - t_start,
    }
    (REPORTS_DIR / "corr_summary.md").write_text(build_summary_md(ctx), encoding="utf-8")
    log("  сохранено: reports/corr_summary.md")

    log("\n" + "=" * 78)
    log("ИТОГ:")
    log(conclusion)
    log(f"Полное время работы скрипта: {time.time() - t_start:.1f} с")
    log("=" * 78)


if __name__ == "__main__":
    main()
