"""Шаги 8–9: kNN в PCA-пространстве — подбор k, метрики, матрицы рассогласования.

Запуск: .venv/bin/python scripts/04_knn.py

Поиск соседей выполняется точным `faiss.IndexFlatL2` (евклидово расстояние в
50-мерном PCA-пространстве, признаки подготовлены в шагах 4–7). Один поиск даёт
соседей сразу для всей сетки k, поэтому поиск выполняется один раз для train,
один раз для test и по одному разу на фолд кросс-валидации.

Артефакты:
- reports/knn_metrics_by_k.csv        — метрики train/test для каждого k;
- reports/knn_cv_metrics.csv          — метрики по фолдам 3-кратной CV на train;
- reports/knn_cv_summary.csv          — средние/стандартные отклонения по k;
- reports/knn_confusion_matrices.csv  — матрицы рассогласования;
- reports/knn_weighted_metrics.csv    — равномерные и distance-weighted веса;
- reports/knn_best.json               — выбранные k, метрики, время, параметры;
- reports/knn_summary.md              — содержательный отчёт на русском;
- reports/figures/knn_metrics_vs_k.png, knn_confusion_matrices.png;
- artifacts/proba_knn_train.npy, artifacts/proba_knn_test.npy.
"""

from __future__ import annotations

import os

# Лимит потоков выставляется до импорта numpy/faiss: параллельно на машине
# работают другие тяжёлые процессы (обучение бустингов).
os.environ.setdefault("OMP_NUM_THREADS", "8")

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import faiss  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
K_GRID = (1, 3, 5, 7, 11, 15, 21, 31)  # нечётные k — нет ничьих при пороге 0.5
K_MAX = max(K_GRID)
THRESHOLD = 0.5  # порог по доле мошеннических соседей
WEIGHT_EPS = 1e-6  # сглаживание знаменателя в весе 1/(d+eps)
N_THREADS = 8
N_SPLITS = 3

METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


# --------------------------------------------------------------------- метрики
def confusion_counts(y_true: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    """TN/FP/FN/TP для бинарных предсказаний."""
    true_pos = int(np.sum((pred == 1) & (y_true == 1)))
    false_pos = int(np.sum((pred == 1) & (y_true == 0)))
    false_neg = int(np.sum((pred == 0) & (y_true == 1)))
    true_neg = int(np.sum((pred == 0) & (y_true == 0)))
    return {"tn": true_neg, "fp": false_pos, "fn": false_neg, "tp": true_pos}


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Метрики бинарной классификации по score (доля мошеннических соседей)."""
    pred = (scores >= THRESHOLD).astype(np.int8)
    counts = confusion_counts(y_true, pred)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": (tp + tn) / y_true.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "n_pred_pos": int(pred.sum()),
        **counts,
    }


# ------------------------------------------------------------- поиск соседей
def search_all(index: faiss.IndexFlatL2, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Точный поиск k ближайших соседей (квадраты расстояний L2 и их индексы)."""
    distances, indices = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return distances, indices


def exclude_self(distances: np.ndarray, indices: np.ndarray, k_keep: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Убирает позицию «сам себя» из списка соседей train→train.

    При дубликатах векторов self может стоять не на 0-й позиции, поэтому ищем
    его по значению индекса, а не по номеру столбца. Стабильная сортировка по
    признаку «это self» переносит self в конец строки, после чего берутся первые
    k_keep соседей. Если self не попал в топ (слишком много полных дубликатов),
    строка остаётся как есть — все её соседи на нулевом расстоянии.
    """
    n = indices.shape[0]
    self_mask = indices == np.arange(n, dtype=indices.dtype)[:, None]
    n_rows_with_self = int(self_mask.any(axis=1).sum())
    order = np.argsort(self_mask.astype(np.uint8), axis=1, kind="stable")
    indices = np.take_along_axis(indices, order, axis=1)[:, :k_keep]
    distances = np.take_along_axis(distances, order, axis=1)[:, :k_keep]
    return distances, indices, n_rows_with_self


def fraud_count_prefix(neighbor_ids: np.ndarray, y_reference: np.ndarray) -> np.ndarray:
    """Накопленные суммы меток соседей: cum[:, k-1] = число fraud среди первых k."""
    labels = y_reference[neighbor_ids].astype(np.int32)
    return np.cumsum(labels, axis=1)


def scores_for_k(prefix: np.ndarray, k: int) -> np.ndarray:
    """Доля мошеннических соседей среди первых k (score ∈ [0, 1])."""
    return prefix[:, k - 1].astype(np.float32) / float(k)


def weighted_scores(distances_sq: np.ndarray, neighbor_ids: np.ndarray,
                    y_reference: np.ndarray) -> np.ndarray:
    """Distance-weighted score: сумма весов fraud-соседей / сумма всех весов.

    FAISS IndexFlatL2 возвращает квадрат евклидова расстояния, поэтому вес
    считается от самого расстояния: w = 1 / (sqrt(d^2) + eps).
    """
    distances = np.sqrt(np.maximum(distances_sq, 0.0))
    weights = 1.0 / (distances + WEIGHT_EPS)
    labels = y_reference[neighbor_ids].astype(np.float32)
    return (weights * labels).sum(axis=1) / weights.sum(axis=1)


# ------------------------------------------------------------------- таблицы
def md_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    """Markdown-таблица: columns = [(заголовок, ключ), ...], формат по типу значения."""
    def fmt(value) -> str:
        if isinstance(value, (int, np.integer)):
            return f"{int(value):,}".replace(",", " ")
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    header = "| " + " | ".join(title for title, _ in columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(fmt(row[key]) for _, key in columns) + " |" for row in rows]
    return "\n".join([header, divider, *body])


# ------------------------------------------------------------------ графики
def plot_metrics_vs_k(metrics_df: pd.DataFrame, chosen_k: int, path: Path) -> None:
    """Две панели: (а) F1/precision/recall vs k, (б) ROC-AUC/PR-AUC vs k."""
    positions = np.arange(len(K_GRID))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    panel_a = [("f1", "F1", "#4c72b0"), ("precision", "Precision", "#55a868"),
               ("recall", "Recall", "#c44e52")]
    panel_b = [("roc_auc", "ROC-AUC", "#8172b2"), ("pr_auc", "PR-AUC", "#ccb974")]

    for ax, panel, title in (
        (axes[0], panel_a, "(а) F1, precision и recall"),
        (axes[1], panel_b, "(б) ROC-AUC и PR-AUC"),
    ):
        for metric, label, color in panel:
            for split, style, marker, alpha, suffix in (
                ("train", "-", "o", 1.0, "train"),
                ("test", "--", "s", 0.75, "test"),
            ):
                sub = metrics_df[metrics_df["split"] == split].sort_values("k")
                ax.plot(positions, sub[metric], linestyle=style, marker=marker,
                        markersize=5, linewidth=2, color=color, alpha=alpha,
                        label=f"{label} ({suffix})")
        ax.axvline(positions[list(K_GRID).index(chosen_k)], color="gray",
                   linestyle=":", linewidth=1.5, label=f"выбранное k = {chosen_k}")
        ax.set_xticks(positions)
        ax.set_xticklabels([str(k) for k in K_GRID])
        ax.set_xlabel("Число соседей k")
        ax.set_ylabel("Значение метрики")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle("Шаги 8–9: метрики kNN (евклидово расстояние в PCA-пространстве) "
                 "в зависимости от k")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion_matrices(conf_train: dict, conf_test: dict, k: int, path: Path) -> None:
    """Две тепловые карты матриц рассогласования (train и test) для выбранного k.

    Цвет нормирован по строкам (внутри истинного класса), иначе ячейка TN
    (≈96% объектов) гасит цвет ошибок FP/FN.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, counts, split_name in ((axes[0], conf_train, "train"), (axes[1], conf_test, "test")):
        matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]], dtype=float)
        total = matrix.sum()
        share = matrix / matrix.sum(axis=1, keepdims=True)  # доля внутри истинного класса
        image = ax.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0)
        names = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                value = int(matrix[i, j])
                ax.text(j, i, f"{names[i][j]}\n{value:,}".replace(",", " ") +
                        f"\n({share[i, j]:.1%} строки)", ha="center", va="center",
                        color="white" if share[i, j] > 0.55 else "black", fontsize=12)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["предсказано 0\n(легитимная)", "предсказано 1\n(мошенничество)"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["истинно 0\n(легитимная)", "истинно 1\n(мошенничество)"])
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_title(f"{split_name}: матрица рассогласования, k = {k}\n"
                     f"всего {int(total):,} объектов".replace(",", " "))
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                     label="Доля внутри истинного класса")
    fig.suptitle("Шаги 8–9: матрицы рассогласования kNN для выбранного k")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main() -> None:
    t_start = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    faiss.omp_set_num_threads(N_THREADS)

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    x_train = np.load(PROCESSED_DIR / "knn_pca_train.npy")
    x_test = np.load(PROCESSED_DIR / "knn_pca_test.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy").astype(np.int8)
    y_test = np.load(PROCESSED_DIR / "y_test.npy").astype(np.int8)
    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    n_train, dim = x_train.shape
    n_test = x_test.shape[0]

    log("=" * 78)
    log("ШАГИ 8–9. kNN в PCA-пространстве: подбор k, метрики, матрицы рассогласования")
    log("=" * 78)
    log(f"train: {x_train.shape[1]} PCA-признаков, {n_train} объектов, fraud {y_train.mean():.3%}")
    log(f"test:  {x_test.shape[1]} PCA-признаков, {n_test} объектов, fraud {y_test.mean():.3%}")
    log(f"PCA: {meta['pca_components']} компонент из {meta['n_knn_features']} признаков kNN-набора, "
        f"объяснено {meta['pca_cumulative_variance']:.1%} дисперсии")
    log(f"FAISS IndexFlatL2 (точный поиск, евклидово расстояние), потоков: {N_THREADS}; "
        f"сетка k = {list(K_GRID)}; порог доли соседей = {THRESHOLD}")

    # --------------------------------------------------- поиск соседей (один раз)
    log("\n" + "-" * 78)
    log("Поиск ближайших соседей")
    log("-" * 78)
    t0 = time.time()
    index = faiss.IndexFlatL2(dim)
    index.add(np.ascontiguousarray(x_train, dtype=np.float32))
    index_time = time.time() - t0
    log(f"Индекс по train: {index.ntotal} векторов, размерность {index.d}, "
        f"построен за {index_time:.2f} с")

    t0 = time.time()
    d_test, i_test = search_all(index, x_test, K_MAX)
    test_search_time = time.time() - t0
    log(f"Поиск {K_MAX} соседей для test ({n_test} запросов): {test_search_time:.1f} с "
        f"({test_search_time / n_test * 1e3:.3f} мс на запрос)")

    t0 = time.time()
    d_train, i_train = search_all(index, x_train, K_MAX + 1)
    train_search_time = time.time() - t0
    log(f"Поиск {K_MAX + 1} соседей для train ({n_train} запросов): {train_search_time:.1f} с "
        f"({train_search_time / n_train * 1e3:.3f} мс на запрос)")

    d_train, i_train, n_with_self = exclude_self(d_train, i_train, K_MAX)
    assert i_train.shape == (n_train, K_MAX), i_train.shape
    assert d_train.shape == (n_train, K_MAX), d_train.shape
    assert i_test.shape == (n_test, K_MAX), i_test.shape
    self_left = int((i_train == np.arange(n_train, dtype=i_train.dtype)[:, None]).sum())
    assert self_left == 0, f"остаточных self после исключения: {self_left}"
    log(f"Исключение «сам себя» в train: self найден в топ-{K_MAX + 1} у {n_with_self} из "
        f"{n_train} строк ({n_with_self / n_train:.4%}); после исключения формы "
        f"D/I train: {d_train.shape} / {i_train.shape}, остаточных self: {self_left}")

    # Соседи любого объекта — это строки индекса, то есть объекты train, поэтому
    # метки соседей всегда берутся из y_train (для test — тоже).
    prefix_train = fraud_count_prefix(i_train, y_train)
    prefix_test = fraud_count_prefix(i_test, y_train)

    # ------------------------------------------------------- метрики по сетке k
    log("\n" + "-" * 78)
    log("Метрики train/test для каждого k (score = доля fraud-соседей, порог 0.5)")
    log("-" * 78)
    metric_rows: list[dict] = []
    for k in K_GRID:
        for split, y_ref, prefix, search_time in (
            ("train", y_train, prefix_train, train_search_time),
            ("test", y_test, prefix_test, test_search_time),
        ):
            res = evaluate(y_ref, scores_for_k(prefix, k))
            metric_rows.append({
                "split": split, "k": k, **res,
                "n_samples": int(y_ref.size), "search_time_sec": round(search_time, 2),
            })
    metrics_df = pd.DataFrame(metric_rows)[
        ["split", "k", *METRIC_COLS, "n_pred_pos", "n_samples", "search_time_sec"]
    ]
    metrics_df.to_csv(REPORTS_DIR / "knn_metrics_by_k.csv", index=False)

    show_cols = ["k", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "n_pred_pos"]
    for split in ("train", "test"):
        sub = metrics_df[metrics_df["split"] == split][show_cols]
        log(f"\n{split}:")
        log(sub.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    train_rows = metrics_df[metrics_df["split"] == "train"].set_index("k")
    test_rows = metrics_df[metrics_df["split"] == "test"].set_index("k")

    # ------------------------------------------------------------- кросс-валидация
    log("\n" + "-" * 78)
    log(f"{N_SPLITS}-кратная стратифицированная CV на train "
        f"(StratifiedKFold, shuffle=True, random_state={SEED})")
    log("-" * 78)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cv_rows: list[dict] = []
    cv_time = 0.0
    for fold, (fit_idx, val_idx) in enumerate(skf.split(x_train, y_train)):
        t0 = time.time()
        fold_index = faiss.IndexFlatL2(dim)
        fold_index.add(np.ascontiguousarray(x_train[fit_idx], dtype=np.float32))
        _, i_val = search_all(fold_index, x_train[val_idx], K_MAX)
        # Индекс фолда построен по x_train[fit_idx], поэтому i_val — позиции внутри
        # обучающей части (0..n_fit-1), а не номера строк исходного train.
        assert int(i_val.max()) < fit_idx.size and int(i_val.min()) >= 0, \
            "индекс соседа вне обучающей части фолда"
        assert np.intersect1d(fit_idx, val_idx).size == 0, "фолды пересекаются"
        y_fit = y_train[fit_idx]
        prefix_val = fraud_count_prefix(i_val, y_fit)
        fold_time = time.time() - t0
        cv_time += fold_time
        for k in K_GRID:
            res = evaluate(y_train[val_idx], scores_for_k(prefix_val, k))
            cv_rows.append({
                "fold": fold, "k": k, **res,
                "n_fit": int(fit_idx.size), "n_val": int(val_idx.size),
                "fold_time_sec": round(fold_time, 2),
            })
        log(f"  фолд {fold}: fit {fit_idx.size}, val {val_idx.size} "
            f"(fraud {y_train[val_idx].mean():.3%}), поиск+метрики {fold_time:.1f} с")
        del fold_index, i_val, prefix_val
    log(f"Итого CV: {cv_time:.1f} с")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS_DIR / "knn_cv_metrics.csv", index=False)
    cv_summary = (
        cv_df.groupby("k")
        .agg(
            f1_mean=("f1", "mean"), f1_std=("f1", "std"),
            precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
            roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
        )
        .reset_index()
    )
    cv_summary.to_csv(REPORTS_DIR / "knn_cv_summary.csv", index=False)
    log("\nCV (среднее по 3 фолдам):")
    log(cv_summary[["k", "f1_mean", "f1_std", "precision_mean", "recall_mean",
                    "roc_auc_mean", "pr_auc_mean", "accuracy_mean"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # -------------------------------------------------------------- выбор лучшего k
    best_cv_f1_k = int(cv_summary.loc[cv_summary["f1_mean"].idxmax(), "k"])
    best_cv_pr_auc_k = int(cv_summary.loc[cv_summary["pr_auc_mean"].idxmax(), "k"])
    best_test_f1_k = int(test_rows["f1"].idxmax())
    best_test_roc_auc_k = int(test_rows["roc_auc"].idxmax())
    best_test_pr_auc_k = int(test_rows["pr_auc"].idxmax())
    chosen_k = best_cv_f1_k

    log("\n" + "-" * 78)
    log("Выбор оптимального k")
    log("-" * 78)
    log(f"по CV-F1 на train:      k = {best_cv_f1_k} (CV F1 = "
        f"{cv_summary.set_index('k').loc[best_cv_f1_k, 'f1_mean']:.4f})")
    log(f"по CV-PR-AUC на train:  k = {best_cv_pr_auc_k} (CV PR-AUC = "
        f"{cv_summary.set_index('k').loc[best_cv_pr_auc_k, 'pr_auc_mean']:.4f})")
    log(f"по F1 на test:          k = {best_test_f1_k} (test F1 = {test_rows.loc[best_test_f1_k, 'f1']:.4f})")
    log(f"по ROC-AUC на test:     k = {best_test_roc_auc_k} "
        f"(test ROC-AUC = {test_rows.loc[best_test_roc_auc_k, 'roc_auc']:.4f})")
    log(f"по PR-AUC на test:      k = {best_test_pr_auc_k} "
        f"(test PR-AUC = {test_rows.loc[best_test_pr_auc_k, 'pr_auc']:.4f})")
    log(f"Выбранное k (для артефактов и матриц рассогласования): {chosen_k} — лучший CV-F1")

    # --------------------------------------------------- матрицы рассогласования
    selections = [("cv_f1", chosen_k)]
    if best_test_f1_k != chosen_k:
        selections.append(("test_f1", best_test_f1_k))
    if best_test_pr_auc_k not in {k for _, k in selections}:
        selections.append(("test_pr_auc", best_test_pr_auc_k))

    log("\n" + "-" * 78)
    log("Матрицы рассогласования")
    log("-" * 78)
    conf_rows: list[dict] = []
    conf_by_selection: dict[str, dict[str, dict]] = {}
    for selection, k in selections:
        conf_by_selection[selection] = {}
        for split, y_ref, prefix in (
            ("train", y_train, prefix_train), ("test", y_test, prefix_test),
        ):
            res = evaluate(y_ref, scores_for_k(prefix, k))
            n_fraud = res["tp"] + res["fn"]
            n_legit = res["tn"] + res["fp"]
            conf_by_selection[selection][split] = res
            conf_rows.append({
                "selection": selection, "split": split, "k": k,
                "tn": res["tn"], "fp": res["fp"], "fn": res["fn"], "tp": res["tp"],
                "n_samples": int(y_ref.size),
                "fn_share_of_fraud": res["fn"] / n_fraud if n_fraud else 0.0,
                "fp_share_of_legit": res["fp"] / n_legit if n_legit else 0.0,
                "precision": res["precision"], "recall": res["recall"],
                "accuracy": res["accuracy"], "f1": res["f1"],
            })
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(REPORTS_DIR / "knn_confusion_matrices.csv", index=False)
    for row in conf_rows:
        log(f"  [{row['selection']}, {row['split']}, k={row['k']}] "
            f"TN={row['tn']} FP={row['fp']} FN={row['fn']} TP={row['tp']} | "
            f"пропущено мошенничеств {row['fn_share_of_fraud']:.1%}, "
            f"ложных тревог среди легитимных {row['fp_share_of_legit']:.1%}, "
            f"precision={row['precision']:.4f}, recall={row['recall']:.4f}")

    # ------------------------------------------------------- distance-weighted kNN
    log("\n" + "-" * 78)
    log(f"Distance-weighted kNN: w = 1/(d + {WEIGHT_EPS}), d — евклидово расстояние")
    log("-" * 78)
    weighted_rows: list[dict] = []
    for selection, k in selections:
        for split, y_ref, prefix, i_ref, d_ref in (
            ("train", y_train, prefix_train, i_train, d_train),
            ("test", y_test, prefix_test, i_test, d_test),
        ):
            uniform_scores = scores_for_k(prefix, k)
            # Метки соседей — всегда из train (индекс построен по train).
            dist_scores = weighted_scores(d_ref[:, :k], i_ref[:, :k], y_train)
            for weighting, scores in (("uniform", uniform_scores), ("distance", dist_scores)):
                res = evaluate(y_ref, scores)
                weighted_rows.append({
                    "selection": selection, "split": split, "k": k, "weighting": weighting,
                    **{c: res[c] for c in METRIC_COLS}, "n_pred_pos": res["n_pred_pos"],
                })
    weighted_df = pd.DataFrame(weighted_rows)
    weighted_df.to_csv(REPORTS_DIR / "knn_weighted_metrics.csv", index=False)
    log(weighted_df[["selection", "split", "k", "weighting", "accuracy", "precision",
                     "recall", "f1", "roc_auc", "pr_auc", "n_pred_pos"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    del weighted_rows

    # --------------------------------------------------------- вероятности/графики
    proba_train = scores_for_k(prefix_train, chosen_k).astype(np.float32)
    proba_test = scores_for_k(prefix_test, chosen_k).astype(np.float32)
    np.save(ARTIFACTS_DIR / "proba_knn_train.npy", proba_train)
    np.save(ARTIFACTS_DIR / "proba_knn_test.npy", proba_test)
    log(f"\nСохранены вероятности (доля fraud-соседей, k={chosen_k}): "
        f"artifacts/proba_knn_train.npy {proba_train.shape}, "
        f"artifacts/proba_knn_test.npy {proba_test.shape}")

    plot_metrics_vs_k(metrics_df, chosen_k, FIG_DIR / "knn_metrics_vs_k.png")
    plot_confusion_matrices(conf_by_selection["cv_f1"]["train"],
                            conf_by_selection["cv_f1"]["test"],
                            chosen_k, FIG_DIR / "knn_confusion_matrices.png")
    log("Сохранены графики: reports/figures/knn_metrics_vs_k.png, "
        "reports/figures/knn_confusion_matrices.png")

    total_time = time.time() - t_start

    def metrics_of(split: str, k: int) -> dict:
        rows = train_rows if split == "train" else test_rows
        return {**{c: float(rows.loc[k, c]) for c in METRIC_COLS},
                "n_pred_pos": int(rows.loc[k, "n_pred_pos"])}

    best = {
        "chosen_k": chosen_k,
        "selection_rule": ("k с максимальным F1 на 3-кратной стратифицированной CV "
                           "на train; подбор по test приведён для сравнения как "
                           "оптимистичная оценка"),
        "k_by_criterion": {
            "cv_f1": best_cv_f1_k,
            "cv_pr_auc": best_cv_pr_auc_k,
            "test_f1": best_test_f1_k,
            "test_roc_auc": best_test_roc_auc_k,
            "test_pr_auc": best_test_pr_auc_k,
        },
        "metrics": {
            "train": metrics_of("train", chosen_k),
            "test": metrics_of("test", chosen_k),
            "train_best_test_k": metrics_of("train", best_test_f1_k),
            "test_best_test_k": metrics_of("test", best_test_f1_k),
        },
        "confusion_matrices": {
            selection: {
                split: {key: int(res[key]) for key in ("tn", "fp", "fn", "tp")}
                for split, res in splits.items()
            }
            for selection, splits in conf_by_selection.items()
        },
        "weighted_metrics": {
            f"{row['split']}|{row['weighting']}": {
                **{c: round(float(row[c]), 6) for c in METRIC_COLS},
                "n_pred_pos": int(row["n_pred_pos"]),
            }
            for _, row in weighted_df[weighted_df["selection"] == "cv_f1"].iterrows()
        },
        "cv_metrics": [
            {key: (int(value) if key == "k" else round(float(value), 6))
             for key, value in record.items()}
            for record in cv_summary.to_dict(orient="records")
        ],
        "params": {
            "algorithm": "kNN, точный перебор, faiss.IndexFlatL2",
            "distance": "евклидово (L2) в PCA-пространстве",
            "k_grid": list(K_GRID),
            "threshold_score": THRESHOLD,
            "weight_eps": WEIGHT_EPS,
            "seed": SEED,
            "n_threads": N_THREADS,
            "cv": {"type": "StratifiedKFold", "n_splits": N_SPLITS, "shuffle": True,
                   "random_state": SEED},
            "pca_components": int(meta["pca_components"]),
            "pca_cumulative_variance": float(meta["pca_cumulative_variance"]),
            "knn_features_before_pca": int(meta["n_knn_features"]),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "fraud_share_train": float(y_train.mean()),
            "fraud_share_test": float(y_test.mean()),
        },
        "timing_sec": {
            "index_build": round(index_time, 2),
            "search_test": round(test_search_time, 2),
            "search_train": round(train_search_time, 2),
            "cv_total": round(cv_time, 2),
            "total_script": round(total_time, 2),
        },
    }
    (REPORTS_DIR / "knn_best.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(f"Сохранено: reports/knn_best.json; полное время работы {total_time:.1f} с")

    # ------------------------------------------------------------- отчёт (md)
    cv_by_k = cv_summary.set_index("k")
    metrics_cols = [("k", "k"), ("Accuracy", "accuracy"), ("Precision", "precision"),
                    ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"),
                    ("PR-AUC", "pr_auc"), ("Предсказано fraud", "n_pred_pos")]
    cv_cols = [("k", "k"), ("F1 (среднее)", "f1_mean"), ("F1 (std)", "f1_std"),
               ("Precision", "precision_mean"), ("Recall", "recall_mean"),
               ("ROC-AUC", "roc_auc_mean"), ("PR-AUC", "pr_auc_mean"),
               ("Accuracy", "accuracy_mean")]
    weighted_cols = [("Набор", "selection"), ("Выборка", "split"), ("k", "k"),
                     ("Веса", "weighting"), ("Precision", "precision"), ("Recall", "recall"),
                     ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"),
                     ("Предсказано fraud", "n_pred_pos")]

    conf_chosen_train = conf_by_selection["cv_f1"]["train"]
    conf_chosen_test = conf_by_selection["cv_f1"]["test"]

    fraud_test = conf_chosen_test["tp"] + conf_chosen_test["fn"]
    legit_test = conf_chosen_test["tn"] + conf_chosen_test["fp"]
    fn_share_test = conf_chosen_test["fn"] / fraud_test
    fp_share_test = conf_chosen_test["fp"] / legit_test
    baseline_acc_test = 1.0 - float(y_test.mean())
    baseline_acc_train = 1.0 - float(y_train.mean())

    acc_train_k1, f1_train_k1 = float(train_rows.loc[1, "accuracy"]), float(train_rows.loc[1, "f1"])
    acc_test_k1, f1_test_k1 = float(test_rows.loc[1, "accuracy"]), float(test_rows.loc[1, "f1"])
    prec_test_k1, rec_test_k1 = float(test_rows.loc[1, "precision"]), float(test_rows.loc[1, "recall"])
    roc_test_k1, pr_test_k1 = float(test_rows.loc[1, "roc_auc"]), float(test_rows.loc[1, "pr_auc"])
    prec_chosen, rec_chosen = (float(test_rows.loc[chosen_k, "precision"]),
                              float(test_rows.loc[chosen_k, "recall"]))
    roc_chosen, pr_chosen = (float(test_rows.loc[chosen_k, "roc_auc"]),
                             float(test_rows.loc[chosen_k, "pr_auc"]))
    f1_test_kmax = float(test_rows.loc[K_MAX, "f1"])
    prec_test_kmax = float(test_rows.loc[K_MAX, "precision"])
    rec_test_kmax = float(test_rows.loc[K_MAX, "recall"])
    f1_train_kmax = float(train_rows.loc[K_MAX, "f1"])

    def trend(before: float, after: float) -> str:
        """Словесное направление изменения метрики."""
        if after > before + 1e-4:
            return "рост"
        if after < before - 1e-4:
            return "снижение"
        return "без изменений"

    f1_test_chosen = float(test_rows.loc[chosen_k, "f1"])
    pr_test_best = float(test_rows["pr_auc"].max())
    npos_k1 = int(test_rows.loc[1, "n_pred_pos"])
    npos_kmax = int(test_rows.loc[K_MAX, "n_pred_pos"])

    if f1_test_kmax < f1_test_chosen:
        smoothing_effect = (
            f"Дальше увеличение k до {K_MAX} снижает F1 на test до {f1_test_kmax:.4f} "
            f"(precision {prec_test_kmax:.4f}, recall {rec_test_kmax:.4f}): начинается "
            "недообучение — решение усредняется по слишком большой окрестности и "
            "перестаёт реагировать на локальную концентрацию мошенничеств, а редкий "
            "класс (3.5%) «тонет» в голосах легитимных соседей (recall падает)."
        )
    else:
        smoothing_effect = (
            f"При k = {K_MAX} F1 на test равен {f1_test_kmax:.4f} "
            f"(precision {prec_test_kmax:.4f}, recall {rec_test_kmax:.4f}): "
            "сглаживание голосов по большой окрестности продолжает помогать, но "
            "recall при этом снижается — редкий класс (3.5%) частично «тонет» в "
            "голосах легитимных соседей."
        )

    same_test_cv = (best_test_f1_k == chosen_k)
    selection_text = (
        f"Выбор по CV и по test {'совпал' if same_test_cv else 'не совпал'}: "
        f"лучший CV-F1 даёт k = {best_cv_f1_k}, лучший test-F1 — k = {best_test_f1_k}"
        + ("" if same_test_cv else
           f" (разница F1 на test: {float(test_rows.loc[best_test_f1_k, 'f1']):.4f} против "
           f"{float(test_rows.loc[chosen_k, 'f1']):.4f}).")
        + " Подбор k по test — оптимистичная оценка: тот же test используется и для "
          "выбора, и для оценки, поэтому основным выбран CV-F1."
        + (" Расхождение выборов показывает, что оптимум по k «плоский» — соседние "
           "значения сетки дают близкие метрики." if not same_test_cv else "")
    )

    md: list[str] = []
    md.append("# Шаги 8–9. kNN в PCA-пространстве: подбор k, метрики и матрицы рассогласования\n")
    md.append(
        f"Данные: train {n_train:,} транзакций (fraud {y_train.mean():.3%}), "
        f"test {n_test:,} транзакций (fraud {y_test.mean():.3%}).\n".replace(",", " ")
    )

    md.append("## 1. Как устроен kNN в этой задаче\n")
    md.append(
        "kNN — непараметрический классификатор: класс объекта определяется метками k "
        "ближайших соседей в пространстве признаков. Здесь score объекта — доля "
        "мошеннических соседей среди k ближайших (порог классификации 0.5; все k в "
        "сетке нечётные, поэтому ничьих не бывает).\n"
    )
    md.append(
        f"Признаки взяты из kNN-набора, подготовленного в шагах 4–7: медианная импутация "
        f"(fit на train) + индикаторы пропусков + signed log1p скошенных признаков + "
        f"RobustScaler + клиппинг в [-10, 10] (всё fit только на train), после чего PCA "
        f"сжимает {meta['n_knn_features']} признаков до {dim} главных компонент, которые "
        f"объясняют {meta['pca_cumulative_variance']:.1%} дисперсии. PCA здесь нужен "
        "дважды: (1) ускоряет поиск соседей, (2) убирает коррелированность признаков — "
        "в исходном пространстве группа дублирующих друг друга признаков неоправданно "
        "«перевешивает» остальные в евклидовом расстоянии.\n"
    )
    md.append(
        f"Расстояние — евклидово, поиск точный (`faiss.IndexFlatL2`, полный перебор, "
        f"{N_THREADS} потоков). Индекс построен по всей обучающей выборке ({n_train} "
        "объектов), подвыборка не использовалась. Один поиск с k_max = "
        f"{K_MAX} даёт соседей сразу для всей сетки k = {list(K_GRID)}; для train поиск "
        f"выполнен с k_max + 1 = {K_MAX + 1} соседом и позиция «сам себя» удалена по "
        f"значению индекса (а не по номеру столбца — на случай дубликатов векторов): self "
        f"найден у {n_with_self} из {n_train} строк ({n_with_self / n_train:.4%}), "
        "остаточных self после исключения нет.\n"
    )

    md.append("## 2. Метрики на train и test по сетке k\n")
    md.append(
        f"Полная таблица — `reports/knn_metrics_by_k.csv` (оба сплита в одном файле).\n"
    )
    md.append("**Train**\n")
    md.append(md_table(metrics_df[metrics_df["split"] == "train"].to_dict(orient="records"),
                       metrics_cols))
    md.append("\n**Test**\n")
    md.append(md_table(metrics_df[metrics_df["split"] == "test"].to_dict(orient="records"),
                       metrics_cols))
    md.append("")
    md.append(
        f"Наилучший F1 на test = {float(test_rows['f1'].max()):.4f} при k = {best_test_f1_k}; "
        f"наилучший ROC-AUC на test = {float(test_rows['roc_auc'].max()):.4f} при k = "
        f"{best_test_roc_auc_k}; наилучший PR-AUC на test = "
        f"{float(test_rows['pr_auc'].max()):.4f} при k = {best_test_pr_auc_k}. "
        "PR-AUC здесь важнее accuracy: базовый уровень PR-AUC для случайного ранжирования "
        f"равен доле положительного класса, то есть ≈ {y_test.mean():.3f}.\n"
    )

    md.append(f"## 3. Кросс-валидация на train ({N_SPLITS} фолда)\n")
    md.append(
        f"`StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})`: kNN "
        "обучается на 2/3 train (индекс FAISS по 2/3 объектов) и предсказывает оставшуюся "
        "1/3; утечки нет, так как множества запросов и индекса не пересекаются (проверено "
        "assert-ом). Метрики по фолдам — `reports/knn_cv_metrics.csv`, средние — "
        "`reports/knn_cv_summary.csv`.\n"
    )
    md.append(md_table(cv_summary.to_dict(orient="records"), cv_cols))
    md.append("")
    md.append(
        f"CV-F1 максимален при k = {best_cv_f1_k} (F1 = "
        f"{float(cv_by_k.loc[best_cv_f1_k, 'f1_mean']):.4f} ± "
        f"{float(cv_by_k.loc[best_cv_f1_k, 'f1_std']):.4f}), CV-PR-AUC — при k = "
        f"{best_cv_pr_auc_k} ({float(cv_by_k.loc[best_cv_pr_auc_k, 'pr_auc_mean']):.4f}). "
        f"Выбранное k = {chosen_k} (лучший CV-F1) используется для матриц рассогласования "
        "и для сохранённых вероятностей.\n"
    )

    md.append("## 4. Выбор k: CV против test\n")
    md.append(selection_text + "\n")

    md.append("## 5. Матрицы рассогласования\n")
    selection_notes = "; ".join(
        f"`{name}` — k = {k}" + (" (выбранное по CV-F1)" if name == "cv_f1" else
                                " (лучшее по test, для сравнения)")
        for name, k in selections
    )
    md.append(f"Порог 0.5, файл `reports/knn_confusion_matrices.csv`: {selection_notes}.\n")
    md.append(md_table(conf_df.to_dict(orient="records"),
                       [("Набор", "selection"), ("Выборка", "split"), ("k", "k"),
                        ("TN", "tn"), ("FP", "fp"), ("FN", "fn"), ("TP", "tp"),
                        ("Доля FN среди fraud", "fn_share_of_fraud"),
                        ("Доля FP среди легитимных", "fp_share_of_legit"),
                        ("Precision", "precision"), ("Recall", "recall")]))
    md.append("")
    md.append(
        f"На train (k = {chosen_k}): TN = {conf_chosen_train['tn']}, FP = "
        f"{conf_chosen_train['fp']}, FN = {conf_chosen_train['fn']}, TP = "
        f"{conf_chosen_train['tp']}. На test: TN = {conf_chosen_test['tn']}, FP = "
        f"{conf_chosen_test['fp']}, FN = {conf_chosen_test['fn']}, TP = "
        f"{conf_chosen_test['tp']}.\n"
    )
    md.append(
        f"На test модель пропускает {conf_chosen_test['fn']} из {fraud_test} мошенничеств "
        f"({conf_chosen_test['fn'] / fraud_test:.1%} — это FN) и поднимает "
        f"{conf_chosen_test['fp']} ложных тревог среди {legit_test} легитимных транзакций "
        f"({conf_chosen_test['fp'] / legit_test:.1%} — это FP). Иначе говоря, из "
        f"{conf_chosen_test['tp'] + conf_chosen_test['fp']} транзакций, помеченных моделью "
        f"как подозрительные, действительно мошенническими оказываются "
        f"{conf_chosen_test['tp']} (precision = {conf_chosen_test['precision']:.4f}), то "
        f"есть {1.0 - conf_chosen_test['precision']:.1%} помеченных объектов — ложные тревоги "
        f"(примерно каждая {1.0 / max(1.0 - conf_chosen_test['precision'], 1e-9):.1f}-я).\n"
    )
    md.append(
        "В бизнесе FN (пропущенное мошенничество) обычно дороже FP (ложной тревоги): "
        "пропуск — это прямой убыток на сумму транзакции плюс репутационные потери, "
        "тогда как ложная тревога — стоимость ручной проверки/блокировки клиента. "
        "Поэтому при выборе порога стоит смещаться в сторону более высокого recall "
        "(ниже порог по score), если стоимость проверки ниже среднего ущерба. При "
        "пороге 0.5 дисбаланс ошибок таков: доля FN среди мошенничеств "
        f"{fn_share_test:.1%} "
        + ("заметно больше " if fn_share_test > fp_share_test else "сопоставима с ") +
        f"доли FP среди легитимных транзакций ({fp_share_test:.1%})"
        + (", то есть модель систематически «недооценивает» редкий класс.\n"
           if fn_share_test > fp_share_test else ".\n")
    )

    equal_at_k1 = any(k == 1 for _, k in selections)
    md.append("## 6. Distance-weighted kNN\n")
    md.append(
        "Посчитан вариант с весами w = 1/(d + "
        f"{WEIGHT_EPS}), где d — евклидово расстояние (FAISS возвращает квадрат "
        "расстояния, поэтому берётся sqrt). score = сумма весов мошеннических соседей / "
        "сумма всех весов; файл `reports/knn_weighted_metrics.csv`. Строки `uniform` — "
        "равномерное голосование (то же, что в основной таблице), `distance` — "
        f"взвешенное; наборы k: {selection_notes}."
        + (" Для k = 1 взвешивание вырождается: решение принимает единственный сосед, "
           "поэтому строки `uniform` и `distance` при k = 1 полностью совпадают."
           if equal_at_k1 else "") + "\n"
    )
    md.append(md_table(weighted_df.to_dict(orient="records"), weighted_cols))
    md.append("")
    md.append("Влияние взвешивания на test (равномерное голосование -> distance-weighted):\n")
    for name, k in selections:
        u_row = weighted_df[(weighted_df["selection"] == name)
                            & (weighted_df["split"] == "test")
                            & (weighted_df["weighting"] == "uniform")].iloc[0]
        w_row = weighted_df[(weighted_df["selection"] == name)
                            & (weighted_df["split"] == "test")
                            & (weighted_df["weighting"] == "distance")].iloc[0]
        md.append(
            f"- k = {k} (`{name}`): F1 {u_row['f1']:.4f} -> {w_row['f1']:.4f}, precision "
            f"{u_row['precision']:.4f} -> {w_row['precision']:.4f}, recall "
            f"{u_row['recall']:.4f} -> {w_row['recall']:.4f}, ROC-AUC "
            f"{u_row['roc_auc']:.4f} -> {w_row['roc_auc']:.4f}, PR-AUC "
            f"{u_row['pr_auc']:.4f} -> {w_row['pr_auc']:.4f}."
        )
    md.append("")
    # Для содержательного сравнения берём набор с наибольшим k из рассмотренных:
    # при k = 1 веса вырождаются (один сосед) и совпадают с равномерными.
    ref_name, ref_k = max(selections, key=lambda item: item[1])
    u_row = weighted_df[(weighted_df["selection"] == ref_name)
                        & (weighted_df["split"] == "test")
                        & (weighted_df["weighting"] == "uniform")].iloc[0]
    w_row = weighted_df[(weighted_df["selection"] == ref_name)
                        & (weighted_df["split"] == "test")
                        & (weighted_df["weighting"] == "distance")].iloc[0]
    delta_pr = float(w_row["pr_auc"]) - float(u_row["pr_auc"])
    delta_roc = float(w_row["roc_auc"]) - float(u_row["roc_auc"])
    if delta_pr > 0.005 or delta_roc > 0.005:
        weight_effect = (
            f"Взвешивание полезно: PR-AUC {delta_pr:+.4f}, ROC-AUC {delta_roc:+.4f} — "
            "ближние соседи действительно информативнее дальних, и равномерное "
            "голосование эту информацию теряет. Дополнительный плюс — более плавный "
            "score, по которому можно подбирать порог."
        )
    elif delta_pr >= -0.005:
        weight_effect = (
            f"Эффект в пределах шума (PR-AUC {delta_pr:+.4f}, ROC-AUC {delta_roc:+.4f}): "
            "в 50-мерном пространстве расстояния до k соседей различаются слабо "
            "(концентрация расстояний — проявление проклятия размерности), поэтому "
            "веса 1/(d+eps) близки к равномерным."
        )
    else:
        weight_effect = (
            f"Взвешивание немного ухудшает ранжирование (PR-AUC {delta_pr:+.4f}, "
            f"ROC-AUC {delta_roc:+.4f}): шум в расстояниях начинает перевешивать пользу "
            "от голосования."
        )
    md.append(
        f"Наиболее показательный случай — k = {ref_k} (`{ref_name}`): " + weight_effect + "\n"
    )

    position_note = (
        "лежит в середине сетки" if 1 < chosen_k < K_MAX else
        "находится на краю сетки, то есть сетку k стоит расширить"
    )

    if best_test_f1_k == chosen_k:
        f1_balance_text = (
            f"Наилучший баланс precision/recall на test — при том же k = {chosen_k} "
            f"(F1 = {f1_test_chosen:.4f})."
        )
    else:
        f1_best = float(test_rows.loc[best_test_f1_k, "f1"])
        f1_balance_text = (
            f"Баланс precision/recall при пороге 0.5 на test лучше всего при k = "
            f"{best_test_f1_k} (F1 = {f1_best:.4f}), а при выбранном кросс-валидацией "
            f"k = {chosen_k} F1 = {f1_test_chosen:.4f} — разница всего "
            f"{abs(f1_best - f1_test_chosen):.4f}, то есть оптимум по F1 «плоский»."
        )

    md.append("## 7. Переобучение при k = 1 и сглаживание при больших k\n")
    md.append(
        "**Особенность измерения train-метрик.** В индексе лежат все "
        f"{n_train} строк train, но из списка соседей каждого объекта удалена позиция "
        "«сам себя», поэтому метрики train — это честная leave-one-out оценка «на "
        "невиданных данных», а не запоминание обучающей выборки. Классическая картина "
        "«ошибка на train ≈ 0, на test выше» в таком протоколе не возникает: при k = 1 "
        f"accuracy на train {acc_train_k1:.2%} против {acc_test_k1:.2%} на test, F1 "
        f"{f1_train_k1:.4f} против {f1_test_k1:.4f}; train и test близки при любом k. "
        "Если бы self не исключался, k = 1 давал бы accuracy 100% на train, и это была "
        "бы бессмысленная оценка (объект был бы своим же ближайшим соседом).\n"
    )
    md.append(
        "**Почему k = 1 всё равно переобучается.** Решение принимает единственный сосед: "
        "достаточно одного шумного объекта или дубликата с противоположной меткой, чтобы "
        "ответ изменился. Проявляется это не разрывом train/test, а слабым качеством "
        "ранжирования: score при k = 1 принимает всего два значения (0 и 1), поэтому "
        f"ROC-AUC = {roc_test_k1:.4f}, PR-AUC = {pr_test_k1:.4f} — худшие значения по "
        f"сетке (для сравнения, лучший PR-AUC = {pr_test_best:.4f} при k = "
        f"{best_test_pr_auc_k}). Recall при k = 1 высокий ({rec_test_k1:.4f}), но "
        f"precision всего {prec_test_k1:.4f}: k = 1 находит много мошенничеств, но "
        "значительная часть тревог ложная.\n"
    )
    md.append(
        f"**Рост k — сглаживание.** Голосование по k соседям усредняет шум: score "
        f"становится плавным (при k = 1 всего два значения, при k = {chosen_k} — уже "
        f"{chosen_k + 1}), а вместе с ним улучшается ранжирование: ROC-AUC на test "
        f"{roc_test_k1:.4f} -> {roc_chosen:.4f}, PR-AUC {pr_test_k1:.4f} -> "
        f"{pr_chosen:.4f}. Precision на test: {prec_test_k1:.4f} -> {prec_chosen:.4f} "
        f"({trend(prec_test_k1, prec_chosen)}), recall: {rec_test_k1:.4f} -> "
        f"{rec_chosen:.4f} ({trend(rec_test_k1, rec_chosen)}). " + f1_balance_text + " "
        + smoothing_effect + "\n"
    )
    md.append(
        "**F1 при пороге 0.5 — не единственный критерий.** Максимум F1 на test достигается "
        f"при k = {best_test_f1_k} ({float(test_rows['f1'].max()):.4f}), максимум PR-AUC — при "
        f"k = {best_test_pr_auc_k} ({pr_test_best:.4f}), максимум ROC-AUC — при k = "
        f"{best_test_roc_auc_k} ({float(test_rows['roc_auc'].max()):.4f}). Причина расхождения "
        "в пороге 0.5: доля fraud-соседей — консервативная оценка вероятности, и с ростом "
        "k она сжимается к доле класса (3.5%), поэтому при пороге 0.5 модель с большим k "
        f"помечает всё меньше объектов: {npos_k1} транзакций при k = 1 против {npos_kmax} "
        f"при k = {K_MAX}. Если нужен ранжированный score для последующего выбора порога "
        f"(ROC/PR-анализ), лучше k ≈ {best_test_pr_auc_k} или взвешивание по расстоянию "
        "(раздел 6); если решение принимается сразу по порогу 0.5 — k из начала сетки.\n"
    )
    md.append(
        f"**Граница недообучения.** При k = {K_MAX} precision максимален "
        f"({prec_test_kmax:.4f}), но recall падает до {rec_test_kmax:.4f}, а F1 — до "
        f"{f1_test_kmax:.4f}: окрестность становится слишком широкой и перестаёт "
        "реагировать на локальную концентрацию мошенничеств. Величина разрыва train/test "
        f"везде мала (при k = {K_MAX}: F1 {f1_train_kmax:.4f} на train против "
        f"{f1_test_kmax:.4f} на test), то есть выбор k здесь — это выбор между смещением "
        "и разбросом (и между recall и precision), а не борьба с классическим "
        f"переобучением. Оптимум k = {chosen_k} по кросс-валидации {position_note}.\n"
    )

    acc_chosen = float(test_rows.loc[chosen_k, "accuracy"])
    md.append("## 8. Почему accuracy ≈ 96% обманчива\n")
    md.append(
        f"Доля мошенничества в test — {y_test.mean():.3%}, то есть доля легитимных "
        f"транзакций {baseline_acc_test:.2%} (в train — {baseline_acc_train:.2%}). "
        "Тривиальный классификатор «всегда 0» получает accuracy = "
        f"{baseline_acc_test:.2%} на test при precision = 0, recall = 0, F1 = 0 и "
        "PR-AUC на уровне доли положительного класса. Поэтому accuracy у kNN "
        f"({float(test_rows.loc[chosen_k, 'accuracy']):.2%} при k = {chosen_k}) сама по "
        "себе почти ничего не говорит: она выше базовой всего на "
        f"{(float(test_rows.loc[chosen_k, 'accuracy']) - baseline_acc_test) * 100:.2f} "
        "процентного пункта. Содержательные метрики здесь — recall (какую долю "
        "мошенничеств ловим), precision (какова доля правильных тревог), F1 (их "
        "баланс), ROC-AUC и PR-AUC (качество ранжирования по score, не зависящее от "
        "выбора порога). Показательно: при k = 1 accuracy на test = "
        f"{acc_test_k1:.2%}, recall = {rec_test_k1:.4f}, F1 = {f1_test_k1:.4f}; при "
        f"выбранном k = {chosen_k} accuracy = {acc_chosen:.2%}, recall = {rec_chosen:.4f}, "
        f"F1 = {f1_test_chosen:.4f}. Разница по accuracy — "
        f"{abs(acc_chosen - acc_test_k1) * 100:.2f} п.п., а по recall — "
        f"{abs(rec_chosen - rec_test_k1) * 100:.1f} п.п.: accuracy почти не различает "
        "варианты, которые ведут себя на редком классе по-разному, — именно поэтому "
        "accuracy нельзя использовать как критерий выбора k.\n"
    )

    md.append("## 9. Почему kNN уступает бустингам на этом датасете\n")
    md.append(
        "- **Проклятие размерности.** Даже после PCA остаётся 50 измерений; в "
        "многомерном пространстве расстояния концентрируются (ближайший и самый "
        "дальний сосед отличаются по расстоянию в разы меньше, чем в малой "
        "размерности), поэтому «ближайший» сосед перестаёт быть действительно "
        "похожим объектом.\n"
        "- **Разнородные и категориальные признаки.** Исходный набор — смесь сумм, "
        "счётчиков, временных меток, строковых категорий (`ProductCD`, `card*`, "
        "`P_emaildomain`, `DeviceInfo`, `id_*`) и агрегатов `C/D/M/V`. Евклидово "
        "расстояние для них условно: one-hot и frequency-кодирование лишь "
        "приблизительно передают сходство, а взаимодействия вида «карта + "
        "устройство + почтовый домен» kNN сам не конструирует.\n"
        "- **Масштаб и коррелированность.** kNN чувствителен к масштабу (поэтому "
        "нужны RobustScaler и клиппинг) и к коррелированным группам признаков "
        "(евклидово расстояние переоценивает их вклад — отсюда и PCA).\n"
        "- **Дисбаланс классов.** При 3.5% мошенничеств окрестность почти всегда "
        "содержит легитимных соседей; чтобы предсказать fraud, нужна локальная "
        "концентрация fraud-меток, а она редка. Бустинги работают с "
        "чувствительностью к классу через функцию потерь и веса объектов, а не "
        "через подсчёт голосов.\n"
        "- **Нет отбора признаков и нелинейных взаимодействий.** Деревья строят "
        "разбиения по отдельным признакам и автоматически находят пороги и "
        "взаимодействия, устойчивы к масштабу и монотонным преобразованиям, "
        "работают с пропусками и категориями нативно.\n"
        "Итог: kNN в PCA-пространстве — корректный и интерпретируемый базовый "
        f"метод (ROC-AUC ≈ {float(test_rows.loc[chosen_k, 'roc_auc']):.3f}, PR-AUC ≈ "
        f"{float(test_rows.loc[chosen_k, 'pr_auc']):.3f}), но на табличных данных с "
        "высокой кардинальностью и дисбалансом он, как правило, заметно уступает "
        "градиентному бустингу (LightGBM/XGBoost/CatBoost), который и задаёт "
        "практический бейзлайн (сравнение — в шаге 10).\n"
    )

    md.append("## 10. Время работы и воспроизводимость\n")
    md.append(
        f"- Построение индекса FAISS по train: {index_time:.2f} с;\n"
        f"- поиск {K_MAX} соседей для test ({n_test} запросов): {test_search_time:.1f} с "
        f"({test_search_time / n_test * 1e3:.3f} мс/запрос);\n"
        f"- поиск {K_MAX + 1} соседей для train ({n_train} запросов): "
        f"{train_search_time:.1f} с ({train_search_time / n_train * 1e3:.3f} мс/запрос);\n"
        f"- {N_SPLITS}-кратная CV (поиск + метрики по всем k): {cv_time:.1f} с;\n"
        f"- всего скрипт работал {total_time:.1f} с (CPU, {N_THREADS} потоков; GPU не "
        "использовался — для точного kNN выигрыш даёт FAISS-GPU, но на 50 признаках "
        "CPU-вариант достаточно быстр).\n"
    )
    md.append(
        "Параметры запуска: `.venv/bin/python scripts/04_knn.py` из корня репозитория "
        f"(seed = {SEED}, `OMP_NUM_THREADS={N_THREADS}` и "
        f"`faiss.omp_set_num_threads({N_THREADS})`). Точность поиска обеспечена "
        "`IndexFlatL2` (полный перебор без приближений), поэтому результаты полностью "
        "воспроизводимы.\n"
    )

    (REPORTS_DIR / "knn_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nСохранено: {REPORTS_DIR / 'knn_summary.md'}")


if __name__ == "__main__":
    main()
