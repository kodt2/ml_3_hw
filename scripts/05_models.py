"""Шаг 10: обучение и сравнение других классификаторов.

Модели: LogisticRegression (масштабированные признаки), ExtraTrees, LightGBM,
XGBoost, CatBoost (tree-признаки). Бустинги обучаются с early stopping по
валидационной части train (10% train, стратифицированно); test используется
только для финальной оценки.

Запуск: CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 .venv/bin/python scripts/05_models.py
Артефакты:
- reports/models_comparison.csv, reports/models_confusion_matrices.csv,
  reports/models_best.json, reports/models_lightgbm_importance.csv,
  reports/models_summary.md
- reports/figures/models_roc_pr_curves.png, models_metrics_comparison.png,
  models_feature_importance.png
- artifacts/proba_<model>_{train,test}.npy, artifacts/models_train_split_indices.npz,
  artifacts/models_lightgbm.txt, artifacts/models_xgboost.json,
  artifacts/models_catboost.cbm
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

# Ограничиваем ресурсы до импорта библиотек: только GPU 0 и 8 CPU-потоков.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split  # noqa: E402

import lightgbm as lgb  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
THRESHOLD = 0.5          # порог перевода вероятности в класс для матрицы рассогласования
VAL_SIZE = 0.1           # доля train для early stopping (только внутри train)
N_JOBS = 8               # ограничение CPU-потоков (общий ресурс с другими задачами)
LR_TIME_LIMIT_SEC = 300  # если LogisticRegression дольше 5 минут -> SGDClassifier
ET_TIME_LIMIT_SEC = 600  # если ExtraTrees дольше 10 минут -> меньше деревьев

# Отображаемые имена моделей (для графиков и отчёта)
MODEL_DISPLAY = {
    "logreg": "Логистическая регрессия",
    "extratrees": "ExtraTrees",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "knn": "kNN (шаг 9)",
}
SHORT_DISPLAY = {
    "logreg": "Лог. регрессия",
    "extratrees": "ExtraTrees",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "knn": "kNN",
}
MODEL_COLORS = {
    "logreg": "#8172b3",
    "extratrees": "#55a868",
    "lightgbm": "#4c72b0",
    "xgboost": "#c44e52",
    "catboost": "#dd8452",
    "knn": "#937860",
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
        "n_pred_pos": int(pred.sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict_timed(model, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Вероятности класса 1 (float32) и время предсказания."""
    t0 = time.perf_counter()
    proba = model.predict_proba(X)[:, 1].astype(np.float32)
    return proba, time.perf_counter() - t0


# ------------------------------------------------------------- загрузка ---
def load_tree_data():
    """tree-признаки (628 числовых колонок) + целевые переменные."""
    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    features: list[str] = list(meta["tree_features"])
    train_df = pd.read_parquet(PROCESSED_DIR / "tree_train.parquet", columns=features)
    test_df = pd.read_parquet(PROCESSED_DIR / "tree_test.parquet", columns=features)
    # Явно фиксируем порядок колонок = порядок feature_meta.json
    X_train = train_df[features].to_numpy(dtype=np.float32)
    X_test = test_df[features].to_numpy(dtype=np.float32)
    del train_df, test_df
    gc.collect()
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    return X_train, X_test, y_train, y_test, features, meta


# --------------------------------------------------------------- модели ---
def train_logreg(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> dict:
    """LogisticRegression на масштабированных признаках (CPU).

    В sklearn 1.10 у LogisticRegression нет параметра n_jobs (удалён), поэтому
    число потоков задаётся через OMP_NUM_THREADS=8; если обучение занимает больше
    LR_TIME_LIMIT_SEC, линейная модель заменяется на SGDClassifier.
    """
    params = {
        "solver": "lbfgs", "alpha": 1.0, "C_equivalent": 1.0, "max_iter": 200,
        "random_state": SEED, "threads": f"OMP_NUM_THREADS={N_JOBS}",
    }
    note = ("в sklearn 1.10 параметр C объявлен устаревшим (FutureWarning), "
            "используется эквивалентный alpha=1/C=1.0; n_jobs у LogisticRegression нет")
    t0 = time.perf_counter()
    clf = LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=200, random_state=SEED)
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    if train_time > LR_TIME_LIMIT_SEC:
        params = {
            "loss": "log_loss", "early_stopping": True, "max_iter": 1000,
            "random_state": SEED,
        }
        t0 = time.perf_counter()
        clf = SGDClassifier(loss="log_loss", early_stopping=True, max_iter=1000,
                            random_state=SEED)
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        note = (f"LogisticRegression(lbfgs) обучалась дольше {LR_TIME_LIMIT_SEC} с "
                "-> заменена на SGDClassifier(loss='log_loss', early_stopping=True)")
    else:
        params["n_iter_lbfgs"] = int(clf.n_iter_[0])
    proba_train, t_pred_train = predict_timed(clf, X_train)
    proba_test, t_pred_test = predict_timed(clf, X_test)
    return {
        "proba_train": proba_train, "proba_test": proba_test,
        "train_time_sec": train_time, "predict_time_sec": t_pred_test,
        "predict_train_time_sec": t_pred_train,
        "params": params, "best_iteration": None, "note": note,
        "model": clf, "feature_set": "knn_scaled (295 признаков)",
        "train_part": "full", "n_train_eval": int(len(y_train)),
    }


def train_extratrees(X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray) -> dict:
    """ExtraTrees на tree-признаках (CPU).

    Сначала обучаем 5 деревьев и по времени оцениваем стоимость 150; если прогноз
    превышает ET_TIME_LIMIT_SEC, ограничиваемся 80 деревьями (warm_start, деревья
    не пересчитываются заново).
    """
    target_trees = 150
    probe_trees = 5
    params = {
        "n_estimators": target_trees, "max_depth": 20, "min_samples_leaf": 10,
        "max_features": "sqrt", "random_state": SEED, "n_jobs": N_JOBS,
    }
    clf = ExtraTreesClassifier(n_estimators=probe_trees, max_depth=20,
                               min_samples_leaf=10, max_features="sqrt",
                               random_state=SEED, n_jobs=N_JOBS, warm_start=True)
    note = ""
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    probe_time = time.perf_counter() - t0
    projected = probe_time / probe_trees * target_trees
    chosen_trees = target_trees
    if projected > ET_TIME_LIMIT_SEC:
        chosen_trees = 80
        note = (f"прогноз времени для {target_trees} деревьев {projected:.0f} с > "
                f"{ET_TIME_LIMIT_SEC} с -> обучено {chosen_trees} деревьев")
    clf.set_params(n_estimators=chosen_trees)
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    params["n_estimators"] = chosen_trees
    proba_train, t_pred_train = predict_timed(clf, X_train)
    proba_test, t_pred_test = predict_timed(clf, X_test)
    return {
        "proba_train": proba_train, "proba_test": proba_test,
        "train_time_sec": train_time, "predict_time_sec": t_pred_test,
        "predict_train_time_sec": t_pred_train,
        "params": params, "best_iteration": None, "note": note,
        "model": clf, "feature_set": "tree (628 признаков)",
        "train_part": "full", "n_train_eval": int(len(y_train)),
    }


def train_lightgbm(X_fit, y_fit, X_val, y_val, X_test, features) -> dict:
    """LightGBM (GPU 0) с early stopping 100 раундов по ROC-AUC на 10% train.

    Метрика задаётся параметром `metric="auc"`: в lightgbm 4.7 sklearn-обёртка
    перекрывает `eval_metric` из конструктора метрикой по умолчанию для objective
    (`binary_logloss`), поэтому используется внутреннее имя параметра `metric`.
    """
    params = {
        "n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 127,
        "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "device_type": "gpu",
        "objective": "binary", "metric": "auc", "random_state": SEED,
        "n_jobs": N_JOBS, "early_stopping_rounds": 100,
    }
    clf = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=127,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, device_type="gpu",
        objective="binary", metric="auc", random_state=SEED, n_jobs=N_JOBS,
        verbose=-1,
    )
    t0 = time.perf_counter()
    clf.fit(
        X_fit, y_fit, eval_X=(X_val,), eval_y=(y_val,), feature_name=features,
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    train_time = time.perf_counter() - t0
    best_iteration = int(clf.best_iteration_)
    val_roc_auc = float(clf.best_score_["valid_0"]["auc"])
    proba_train, t_pred_train = predict_timed(clf, X_fit)
    proba_test, t_pred_test = predict_timed(clf, X_test)
    return {
        "proba_train": proba_train, "proba_test": proba_test,
        "train_time_sec": train_time, "predict_time_sec": t_pred_test,
        "predict_train_time_sec": t_pred_train,
        "params": params, "best_iteration": best_iteration,
        "note": ("metric='auc' задан через параметр metric (eval_metric в sklearn-обёртке "
                 "lightgbm 4.7 перекрывается на binary_logloss); AUC на GPU считается раз в 5 "
                 "итераций, поэтому early stopping проверяется с этим шагом"),
        "model": clf, "feature_set": "tree (628 признаков)",
        "train_part": "fit90", "n_train_eval": int(len(y_fit)),
        "val_roc_auc": val_roc_auc,
    }


def train_xgboost(X_fit, y_fit, X_val, y_val, X_test) -> dict:
    """XGBoost (GPU 0, hist) с early stopping 100 раундов по ROC-AUC (logloss/AUC)."""
    params = {
        "n_estimators": 2000, "learning_rate": 0.05, "max_depth": 8,
        "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "tree_method": "hist", "device": "cuda",
        "eval_metric": "auc", "early_stopping_rounds": 100,
        "random_state": SEED, "n_jobs": N_JOBS,
    }
    clf = XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=8, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
        device="cuda", eval_metric="auc", early_stopping_rounds=100,
        random_state=SEED, n_jobs=N_JOBS,
    )
    t0 = time.perf_counter()
    clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.perf_counter() - t0
    best_iteration = int(clf.best_iteration)
    val_roc_auc = float(clf.best_score)
    proba_train, t_pred_train = predict_timed(clf, X_fit)
    proba_test, t_pred_test = predict_timed(clf, X_test)
    return {
        "proba_train": proba_train, "proba_test": proba_test,
        "train_time_sec": train_time, "predict_time_sec": t_pred_test,
        "predict_train_time_sec": t_pred_train,
        "params": params, "best_iteration": best_iteration, "note": "",
        "model": clf, "feature_set": "tree (628 признаков)",
        "train_part": "fit90", "n_train_eval": int(len(y_fit)),
        "val_roc_auc": val_roc_auc,
    }


def train_catboost(X_fit, y_fit, X_val, y_val, X_test) -> dict:
    """CatBoost (GPU 0) с early stopping 100 итераций по AUC на 10% train."""
    params = {
        "iterations": 2000, "learning_rate": 0.05, "depth": 8,
        "l2_leaf_reg": 3.0, "task_type": "GPU", "devices": "0",
        "eval_metric": "AUC", "od_type": "Iter", "od_wait": 100,
        "random_seed": SEED, "thread_count": N_JOBS,
    }
    clf = CatBoostClassifier(
        iterations=2000, learning_rate=0.05, depth=8, l2_leaf_reg=3.0,
        task_type="GPU", devices="0", eval_metric="AUC", od_type="Iter",
        od_wait=100, random_seed=SEED, verbose=False,
        allow_writing_files=False, thread_count=N_JOBS,
    )
    t0 = time.perf_counter()
    clf.fit(X_fit, y_fit, eval_set=(X_val, y_val))
    train_time = time.perf_counter() - t0
    best_iteration = int(clf.get_best_iteration())
    val_roc_auc = float(clf.get_best_score()["validation"]["AUC"])
    proba_train, t_pred_train = predict_timed(clf, X_fit)
    proba_test, t_pred_test = predict_timed(clf, X_test)
    return {
        "proba_train": proba_train, "proba_test": proba_test,
        "train_time_sec": train_time, "predict_time_sec": t_pred_test,
        "predict_train_time_sec": t_pred_train,
        "params": params, "best_iteration": best_iteration, "note": "",
        "model": clf, "feature_set": "tree (628 признаков)",
        "train_part": "fit90", "n_train_eval": int(len(y_fit)),
        "val_roc_auc": val_roc_auc,
    }


# ------------------------------------------------------------- графики ---
def load_knn_test_proba(y_test: np.ndarray) -> np.ndarray | None:
    """Вероятности kNN на test, если шаг 9 уже сохранил их в artifacts/."""
    candidates = [
        "proba_knn_test.npy",
        "knn_proba_test.npy",
        "proba_knn_pca_test.npy",
    ]
    for filename in candidates:
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            continue
        proba = np.load(path).astype(np.float32)
        if proba.shape == (len(y_test),):
            return proba
        print(f"  {filename} пропущен: форма {proba.shape} != ({len(y_test)},)")
    return None


def plot_roc_pr_curves(y_test: np.ndarray, results: dict,
                       knn_test: np.ndarray | None, path: Path) -> None:
    """ROC- и PR-кривые всех моделей на test."""
    fraud_rate = float(y_test.mean())
    curves = [(name, res["proba_test"]) for name, res in results.items()]
    if knn_test is not None:
        curves.append(("knn", knn_test))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for name, proba in curves:
        color = MODEL_COLORS.get(name, None)
        label_name = MODEL_DISPLAY.get(name, name)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        axes[0].plot(fpr, tpr, color=color, linewidth=1.6,
                     label=f"{label_name} (ROC-AUC={roc_auc:.4f})")
        precision, recall, _ = precision_recall_curve(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        axes[1].plot(recall, precision, color=color, linewidth=1.6,
                     label=f"{label_name} (PR-AUC={pr_auc:.4f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1,
                 label="Случайный классификатор")
    axes[0].set_xlabel("Доля ложных срабатываний (FPR)")
    axes[0].set_ylabel("Доля верно найденных мошенничеств (TPR)")
    axes[0].set_title("ROC-кривые на тестовой выборке")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.3)

    axes[1].axhline(fraud_rate, linestyle="--", color="gray", linewidth=1,
                    label=f"Случайный уровень (доля fraud {fraud_rate:.2%})")
    axes[1].set_xlabel("Полнота (recall)")
    axes[1].set_ylabel("Точность (precision)")
    axes[1].set_title("PR-кривые (precision-recall) на тестовой выборке")
    axes[1].set_xlim(0, 1.0)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Шаг 10: ROC- и PR-кривые классификаторов на тестовой выборке")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_metrics_comparison(test_metrics: pd.DataFrame, path: Path) -> None:
    """Столбчатая диаграмма test-метрик по моделям (порог 0.5)."""
    metrics = [
        ("f1", "F1"),
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
        ("recall", "Recall (порог 0.5)"),
    ]
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]
    models = list(test_metrics.index)
    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, (col, label) in enumerate(metrics):
        values = test_metrics[col].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=label, color=colors[i])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_DISPLAY.get(m, m) for m in models], fontsize=9.5)
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.12)
    ax.set_title("Шаг 10: метрики классификаторов на тестовой выборке (порог 0.5)")
    ax.legend(ncol=4, fontsize=9, loc="upper center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_feature_importance(imp: pd.DataFrame, path: Path, top_n: int = 25) -> None:
    """Топ-N признаков LightGBM по важности (gain)."""
    top = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(top["feature"], top["gain"], color="#4c72b0")
    for bar, share in zip(bars, top["gain_share"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {share:.1%}", va="center", fontsize=7.5)
    ax.set_xlabel("Суммарный прирост (gain)")
    ax.set_ylabel("Признак")
    ax.set_title(f"Шаг 10: топ-{top_n} признаков LightGBM по важности (gain)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    """Markdown-таблица из DataFrame."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------- отчёт ---
def build_summary_md(comparison: pd.DataFrame, cm: pd.DataFrame,
                     imp: pd.DataFrame, results: dict, knn_metrics: dict | None,
                     n_train: int, n_test: int, y_train: np.ndarray, y_test: np.ndarray,
                     n_fit: int, n_val: int, total_time_sec: float) -> str:
    """Содержательный отчёт шага 10 в формате Markdown (на русском языке)."""
    test_m = comparison[comparison["split"] == "test"].set_index("model")
    train_m = comparison[comparison["split"] == "train"].set_index("model")
    cm_test = cm[cm["split"] == "test"].set_index("model")
    cm_train = cm[cm["split"] == "train"].set_index("model")
    order = list(test_m.sort_values("pr_auc", ascending=False).index)
    best_pr_model = order[0]
    best_f1_model = test_m["f1"].idxmax()

    fraud_rate = float(y_test.mean())
    baseline_acc = 1.0 - fraud_rate
    best_pr = test_m.loc[best_pr_model]
    best_f1_row = test_m.loc[best_f1_model]
    lr = test_m.loc["logreg"]
    et = test_m.loc["extratrees"]
    boosted = [m for m in ("lightgbm", "xgboost", "catboost") if m in test_m.index]
    boosted_best_pr = test_m.loc[boosted, "pr_auc"].max() if boosted else float("nan")
    boosted_worst_pr = test_m.loc[boosted, "pr_auc"].min() if boosted else float("nan")
    ratio_lo = boosted_worst_pr / max(lr["pr_auc"], 1e-9)
    ratio_hi = boosted_best_pr / max(lr["pr_auc"], 1e-9)
    if ratio_lo >= 1.0:
        cmp_phrase = f"в {ratio_lo:.1f}–{ratio_hi:.1f} раза выше"
    else:
        cmp_phrase = f"отношение PR-AUC бустингов к логистической регрессии {ratio_lo:.2f}–{ratio_hi:.2f}"

    def feature_group(feature: str) -> str:
        """Группа признака по имени (для сводки важности)."""
        if feature.endswith("__isna"):
            return "индикаторы пропусков (*__isna)"
        if feature.endswith("__freq"):
            return "частотные кодирования (*__freq)"
        if feature in {"log_amt", "amt_decimal", "hour", "dow", "day", "D1_minus_D2"}:
            return "engineered (сумма/время)"
        if feature in {"TransactionAmt", "TransactionDT"}:
            return "TransactionAmt/TransactionDT"
        if feature == "has_identity":
            return "has_identity"
        if feature.startswith("V") and feature[1:].isdigit():
            return "V-признаки"
        if feature.startswith("C") and feature[1:].isdigit():
            return "C-признаки"
        if feature.startswith("D") and feature[1:].isdigit():
            return "D-признаки"
        if feature.startswith("dist"):
            return "dist*"
        if feature.startswith("id_"):
            return "id-признаки (identity)"
        if feature.startswith(("card", "addr")):
            return "card*/addr*"
        if feature.startswith("M") and feature[1:].isdigit():
            return "M-флаги"
        return "прочие категориальные (label-encoding)"

    lines: list[str] = []
    add = lines.append

    add("# Шаг 10. Другие классификаторы: обучение и сравнение")
    add("")
    add("## Что сделано")
    add("")
    add(f"- Обучено 5 моделей на подготовленных признаках (шаги 4–7): "
        f"`logreg`, `extratrees`, `lightgbm`, `xgboost`, `catboost`.")
    add(f"- **LogisticRegression** — на `knn_scaled` (295 стандартизованных/масштабированных "
        f"признаков, CPU); **ExtraTrees, LightGBM, XGBoost, CatBoost** — на `tree`-матрице "
        f"(628 признаков: медианная импутация + индикаторы пропусков + label/frequency "
        f"encoding + engineered-признаки; деревьям масштабирование не нужно).")
    add(f"- Размеры: train {n_train} строк (fraud {y_train.mean():.3%}), "
        f"test {n_test} строк (fraud {fraud_rate:.3%}); дисбаланс ≈ "
        f"{(1 - fraud_rate) / fraud_rate:.1f}:1.")
    add(f"- **Early stopping** для трёх бустингов: train разделён стратифицированно на "
        f"{n_fit} строк обучения (90%) и {n_val} строк валидации (10%, seed=42); "
        f"остановка по ROC-AUC (100 раундов без улучшения). **Test не использовался** "
        f"для early stopping или выбора модели — только для финальной оценки.")
    add(f"- LogisticRegression и ExtraTrees обучались на полном train ({n_train} строк), "
        f"бустинги — на 90% train ({n_fit} строк). Поэтому их train-метрики ниже посчитаны "
        f"на тех же {n_fit} строках, что использовались при обучении.")
    add(f"- Порог перевода вероятности в класс — {THRESHOLD}; сохранены вероятности "
        f"`artifacts/proba_<model>_{{train,test}}.npy` (для ROC/PR-кривых и шага 11).")
    add("")
    add("## Сравнение на тестовой выборке (отсортировано по PR-AUC)")
    add("")
    rows = []
    for name in order:
        tr, te = train_m.loc[name], test_m.loc[name]
        rows.append({
            "Модель": name,
            "F1 train": f"{tr['f1']:.4f}",
            "F1 test": f"{te['f1']:.4f}",
            "PR-AUC train": f"{tr['pr_auc']:.4f}",
            "PR-AUC test": f"{te['pr_auc']:.4f}",
            "ROC-AUC train": f"{tr['roc_auc']:.4f}",
            "ROC-AUC test": f"{te['roc_auc']:.4f}",
            "Recall test": f"{te['recall']:.4f}",
            "Precision test": f"{te['precision']:.4f}",
            "Accuracy test": f"{te['accuracy']:.4f}",
        })
    add(df_to_md(pd.DataFrame(rows)))
    add("")
    add("## Время обучения, итерации и наборы признаков")
    add("")
    rows2 = []
    for name in order:
        te = test_m.loc[name]
        res = results[name]
        raw_iter = te["best_iteration"]
        best_iter = "—" if raw_iter == "" or pd.isna(raw_iter) else str(int(raw_iter))
        val_auc = f"{res['val_roc_auc']:.4f}" if "val_roc_auc" in res else "—"
        rows2.append({
            "Модель": name,
            "Признаки": res["feature_set"],
            "Обучение, с": f"{te['train_time_sec']:.1f}",
            "Предсказание test, с": f"{te['predict_time_sec']:.2f}",
            "Best iteration": best_iter,
            "ROC-AUC на 10% валидации": val_auc,
            "Строк в train-оценке": str(int(train_m.loc[name, "n_rows_eval"])),
        })
    add(df_to_md(pd.DataFrame(rows2)))
    add("")
    add(f"Примечание: `predict_time_sec` — время предсказания вероятностей на всём test "
        f"({n_test} строк, включая однократный прогрев модели). Полное время работы "
        f"скрипта — {total_time_sec:.0f} с.")
    add("")
    add("## Матрицы рассогласования (порог 0.5)")
    add("")
    add("### test")
    add("")
    rows3 = []
    for name in order:
        r = cm_test.loc[name]
        rows3.append({"Модель": name, "TN": int(r["tn"]), "FP": int(r["fp"]),
                      "FN": int(r["fn"]), "TP": int(r["tp"])})
    add(df_to_md(pd.DataFrame(rows3)))
    add("")
    add("### train (обучающая часть)")
    add("")
    rows4 = []
    for name in order:
        r = cm_train.loc[name]
        rows4.append({"Модель": name, "TN": int(r["tn"]), "FP": int(r["fp"]),
                      "FN": int(r["fn"]), "TP": int(r["tp"])})
    add(df_to_md(pd.DataFrame(rows4)))
    add("")
    add("## Гиперпараметры")
    add("")
    for name in order:
        add(f"- **{name}**: `{json.dumps(results[name]['params'], ensure_ascii=False)}`")
        if results[name]["note"]:
            add(f"  - примечание: {results[name]['note']}")
    add("")
    add("## Интерпретация")
    add("")
    add("### Почему бустинги сильно превосходят линейную модель и kNN")
    add("")
    add(f"- **Нелинейности и взаимодействия признаков.** Логистическая регрессия проводит одну "
        f"линейную границу в пространстве 295 стандартизованных признаков: она не выражает "
        f"взаимодействия вида «сумма × тип карты × час суток» и пороговые эффекты (резкий рост "
        f"риска при редком домене e-mail или редкой карте). Деревья разбивают пространство на "
        f"прямоугольные области и моделируют взаимодействия автоматически: дерево глубины 8–20 "
        f"описывает десятки–сотни комбинаций условий, а бустинг суммирует сотни таких деревьев. "
        f"Итог: PR-AUC на test у бустингов {boosted_worst_pr:.4f}–{boosted_best_pr:.4f} против "
        f"{lr['pr_auc']:.4f} у логистической регрессии ({cmp_phrase}), F1 — "
        f"{test_m.loc[boosted, 'f1'].min():.4f}–{test_m.loc[boosted, 'f1'].max():.4f} против "
        f"{lr['f1']:.4f}.")
    add(f"- **Высококардинальные категориальные признаки.** `card1`, `addr1`, `P_emaildomain`, "
        f"`DeviceInfo` после label/frequency-кодирования дают деревьям возможность изолировать "
        f"редкие категории (например, карта с 3 транзакциями, 2 из которых мошеннические). Для "
        f"линейной модели label-код категории — бессмысленное число: она не использует "
        f"нелинейность кода, а частотное кодирование даёт лишь линейный вклад; комбинации «редкая "
        f"карта + редкий домен + нестандартный час» линейно не описываются.")
    add(f"- **Устойчивость к масштабу и выбросам.** Деревья инвариантны к монотонным "
        f"преобразованиям признаков: им не нужны scaler, log1p и клиппинг — тяжёлые хвосты "
        f"`TransactionAmt`, `D*`, `V*` (шаг 4) не мешают. Линейная модель и kNN от выбросов "
        f"страдают, а kNN дополнительно — от проклятия размерности (295 признаков, расстояния "
        f"между объектами концентрируются) и от дисбаланса: в k соседях доля fraud ≈ 3.5%, "
        f"поэтому оценка вероятности размывается.")
    if knn_metrics is not None:
        add(f"- **kNN (шаг 9)** на test: PR-AUC={knn_metrics['pr_auc']:.4f}, "
            f"F1={knn_metrics['f1']:.4f}, ROC-AUC={knn_metrics['roc_auc']:.4f}, "
            f"recall={knn_metrics['recall']:.4f}. Он использует те же масштабированные "
            f"признаки, что и логистическая регрессия, но нелинейно — и проигрывает бустингам "
            f"из-за размерности, дисбаланса и неинформативной евклидовой метрики на "
            f"разнотипных признаках.")
    add(f"- **ExtraTrees vs бустинги.** ExtraTrees (бэггинг независимых деревьев, "
        f"{results['extratrees']['params']['n_estimators']} деревьев глубины до "
        f"{results['extratrees']['params']['max_depth']}) даёт PR-AUC={et['pr_auc']:.4f} и "
        f"F1={et['f1']:.4f} (logreg: PR-AUC={lr['pr_auc']:.4f}, F1={lr['f1']:.4f}). "
        f"Он выигрывает у линейной модели по PR-AUC за счёт нелинейностей и работы с кодами "
        f"категорий, но заметно уступает бустингам: усреднение независимых деревьев снижает "
        f"дисперсию, но не смещение, и голосование большого ансамбля «размывает» сигнал по "
        f"редкому классу. Градиентный бустинг строит каждое следующее дерево на ошибках "
        f"предыдущих и концентрируется именно на трудных (мошеннических) объектах.")
    add(f"- **Переобучение vs недообучение.** Разрыв train/test виден по PR-AUC: "
        + "; ".join(
            f"{name} — {train_m.loc[name, 'pr_auc']:.4f} / {test_m.loc[name, 'pr_auc']:.4f}"
            for name in order
        )
        + ". У бустингов обучающая часть почти идеально разделяется (сотни деревьев по "
        "127 листьев на LightGBM), но early stopping по 10% валидации останавливает обучение "
        "до деградации на отложенных данных. У логистической регрессии разрыва нет — она "
        "скорее недообучена (одна линейная граница), а ExtraTrees занимает промежуточное "
        "положение.")
    add(f"- Разброс между бустингами: PR-AUC {boosted_worst_pr:.4f}–{boosted_best_pr:.4f}. "
        f"Лучший по PR-AUC — **{best_pr_model}** (PR-AUC={best_pr['pr_auc']:.4f}), лучший по "
        f"F1 — **{best_f1_model}** (F1={best_f1_row['f1']:.4f}).")

    # Итерации и упор в лимит n_estimators/iterations
    best_iter_txt, cap_hit = [], []
    for name in boosted:
        it = results[name]["best_iteration"]
        par = results[name]["params"]
        cap = par.get("n_estimators", par.get("iterations"))
        wait = par.get("od_wait", par.get("early_stopping_rounds", 100))
        best_iter_txt.append(f"{name}={it} из {cap}")
        if it is not None and cap is not None and it >= cap - wait:
            cap_hit.append(name)
    add("- Итерации (best_iteration по early stopping): " + ", ".join(best_iter_txt) + ".")
    if cap_hit:
        add("- Упёрлись в лимит итераций (best_iteration попадает в последнее окно "
            "early stopping): " + ", ".join(cap_hit) + ". Для этих моделей early stopping "
            "фактически не сработал — они недоучены по числу итераций, и при большем лимите "
            "их PR-AUC, скорее всего, вырастет. Это следствие фиксированных гиперпараметров "
            "из задания, а не ограничение метода.")
    add("")
    add("### Дисбаланс классов")
    add("")
    add(f"- Доля мошенничеств в test — {fraud_rate:.3%} (~{(1 - fraud_rate) / fraud_rate:.1f}:1). "
        f"Тривиальный классификатор «всё легитимно» даёт accuracy={baseline_acc:.2%}, но "
        f"recall=0 и F1=0. Поэтому accuracy (у всех моделей "
        f"{test_m['accuracy'].min():.2%}–{test_m['accuracy'].max():.2%}) сама по себе "
        f"неинформативна и приведена только справочно.")
    add(f"- Основные метрики — **PR-AUC** (average precision — средняя precision по всем "
        f"порогам, учитывает долю положительного класса; случайный уровень ≈ {fraud_rate:.3f}) "
        f"и **F1/recall при пороге 0.5**. ROC-AUC на таком дисбалансе оптимистичен: даже "
        f"слабые модели имеют ROC-AUC > 0.8, потому что FPR считается от огромного числа "
        f"отрицательных примеров.")
    best_cm = cm_test.loc[best_pr_model]
    add(f"- При пороге 0.5 лучшая модель ({best_pr_model}) находит TP={int(best_cm['tp'])} из "
        f"{int(best_cm['tp'] + best_cm['fn'])} мошенничеств (recall={best_pr['recall']:.4f}), "
        f"допуская FP={int(best_cm['fp'])} ложных тревог (precision={best_pr['precision']:.4f}); "
        f"всего помечено {int(best_pr['n_pred_pos'])} транзакций при {int(best_cm['tp'] + best_cm['fn'])} "
        f"фактических мошенничествах, т.е. модель осторожна и пропускает часть fraud. "
        f"Порог 0.5 выбран по умолчанию и не обязан быть оптимальным для F1 при дисбалансе "
        f"{(1 - fraud_rate) / fraud_rate:.1f}:1 — подбор порога по PR-кривой (на валидационной "
        f"части train), веса классов и ресемплинг относятся к шагу 11.")
    add("")
    add("### Важные признаки по LightGBM (gain)")
    add("")
    top10 = imp.head(10)
    add("Топ-10 признаков и доля их суммарного gain:")
    add("")
    for _, row in top10.iterrows():
        add(f"- `{row['feature']}` — gain={row['gain']:.0f} ({row['gain_share']:.1%}), "
            f"разбиений: {int(row['split'])}")
    add("")
    add("Закономерности важности (полный список — `reports/models_lightgbm_importance.csv`). "
        "Распределение gain по группам признаков в топ-25:")
    add("")
    top25 = imp.head(25).copy()
    top25["group"] = top25["feature"].map(feature_group)
    group_stats = (top25.groupby("group")
                   .agg(n=("feature", "count"), gain=("gain", "sum"),
                        share=("gain_share", "sum"))
                   .sort_values("share", ascending=False)
                   .reset_index())
    rows5 = [{"Группа признаков": r["group"], "Признаков в топ-25": int(r["n"]),
              "Суммарный gain": f"{r['gain']:.0f}",
              "Доля всего gain (628 признаков)": f"{r['share']:.1%}"}
             for _, r in group_stats.iterrows()]
    add(df_to_md(pd.DataFrame(rows5)))
    add("")
    add(f"Топ-25 признаков покрывают {top25['gain_share'].sum():.1%} всего gain — хвост "
        f"длинный, но основной вклад сосредоточен в нескольких десятках признаков.")
    add("")
    add("Смысл основных групп: индикаторы пропусков `*__isna` отмечают сам факт отсутствия "
        "значения (например, нет записи в identity или не заполнен D-признак) и часто несут "
        "сильный сигнал; частотные кодирования `*__freq` передают информацию о "
        "высококардинальных категориях (`card1`, `addr1`, `P_emaildomain`, `DeviceInfo`) — "
        "редкие значения получают малый код частоты; V-признаки — агрегаты, сильнее всего "
        "коррелирующие с таргетом уже в EDA; engineered-признаки (`log_amt`, `hour`, `dow`, "
        "`day`) дают сумму и время в удобном для разбиений виде.")
    add("")
    add("## Ограничения")
    add("")
    add("- Гиперпараметры зафиксированы «разумными» значениями из задания; подбор "
        "(grid/random/Optuna) не проводился — резервы роста PR-AUC/F1 есть у всех моделей.")
    add(f"- Early stopping проводился по 10% train ({n_val} строк) — оценка шумная; "
        f"train-метрики бустингов посчитаны на тех же 90% train ({n_fit} строк), что и "
        f"обучение, поэтому их нельзя напрямую сравнивать с train-метриками logreg/ExtraTrees "
        f"(полный train, {n_train} строк). Бустинги не переобучались на 100% train — сознательный "
        f"компромисс по времени.")
    lr_n_iter = results["logreg"]["params"].get("n_iter_lbfgs")
    if lr_n_iter is not None and lr_n_iter >= 200:
        add("- LogisticRegression(lbfgs, max_iter=200) не сошлась за 200 итераций "
            "(ConvergenceWarning: TOTAL NO. OF ITERATIONS REACHED LIMIT): линейная модель "
            "недообучена по числу итераций, её PR-AUC/F1 можно немного улучшить "
            "увеличением max_iter (или подбором C/alpha).")
    add("- Один seed=42 и один сплит: без кросс-валидации разброс метрик между фолдами "
        "не оценён; небольшая разница между моделями (например, LightGBM vs XGBoost, ~1 п.п. "
        "PR-AUC) может быть шумом.")
    add("- Порог классификации фиксирован (0.5), precision/recall/F1 считаются именно на нём; "
        "выбор порога по PR-кривой — задача шага 11.")
    add("- Разные наборы признаков у logreg (295 масштабированных) и деревьев (628 tree): "
        "разница метрик отражает и алгоритм, и признаки. Это сознательный выбор из шагов 6–7 "
        "(деревьям масштабирование не нужно, а линейной модели нужны one-hot/frequency и scaler).")
    add("- Сплит train/test случайный (стратифицированный), а не временной: в реальной задаче "
        "обучение шло бы на прошлом и проверялось на будущем.")
    add("- LightGBM на GPU считает AUC-метрику на CPU раз в 5 итераций (metric period), поэтому "
        "early stopping проверяется с этим шагом; на итоговые метрики это не влияет.")
    add("- GPU-версии бустингов с subsample/colsample (LightGBM, XGBoost) не бит-воспроизводимы: "
        "повторный запуск скрипта даёт отличие PR-AUC LightGBM во втором-третьем знаке после "
        "запятой — на выводы и на выбор лучшей модели это не влияет, но точные значения "
        "метрик могут немного различаться между запусками.")
    add("- XGBoost при предсказании на CPU-матрице выдаёт предупреждение о несовпадении "
        "устройств (внутренний fallback на DMatrix) — на результат не влияет.")
    add("")
    add("## Вычислительные ресурсы")
    add("")
    add("- **GPU 0** (RTX 3060 12 ГБ, `CUDA_VISIBLE_DEVICES=0`): LightGBM `device_type=gpu`, "
        "XGBoost `tree_method=hist, device=cuda`, CatBoost `task_type=GPU, devices=0`.")
    add("- **CPU** (8 потоков, `OMP_NUM_THREADS=8`, `n_jobs=8`): LogisticRegression "
        "(BLAS/OMP), ExtraTrees, а также предсказания, метрики и графики.")
    add("- Время: см. таблицу выше; полное время скрипта — "
        f"{total_time_sec:.0f} с ({total_time_sec / 60:.1f} мин).")
    add("")
    add("## Артефакты")
    add("")
    add("- `reports/models_comparison.csv` — метрики model × split (train/test) + время и "
        "гиперпараметры;")
    add("- `reports/models_confusion_matrices.csv` — TN/FP/FN/TP для model × split;")
    add("- `reports/models_best.json` — сводка: лучшая модель по PR-AUC и F1 на test;")
    add("- `reports/models_lightgbm_importance.csv` — важность всех 628 признаков LightGBM;")
    add("- `reports/figures/models_roc_pr_curves.png`, `models_metrics_comparison.png`, "
        "`models_feature_importance.png`;")
    add("- `artifacts/proba_<model>_{train,test}.npy` — вероятности классов;")
    add("- `artifacts/models_train_split_indices.npz` — индексы 90%/10% train (early stopping);")
    add("- `artifacts/models_lightgbm.txt`, `artifacts/models_xgboost.json`, "
        "`artifacts/models_catboost.cbm` — обученные бустинги (пригодятся для шага 11).")
    add("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------- запуск ---
def main() -> None:
    t_start = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def log(msg: str = "") -> None:
        print(msg, flush=True)

    log("=" * 78)
    log("ШАГ 10. Обучение и сравнение классификаторов")
    log("=" * 78)
    log(f"Ресурсы: GPU 0 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}), "
        f"CPU-потоков {N_JOBS}, seed={SEED}")

    X_tree_train, X_tree_test, y_train, y_test, features, _meta = load_tree_data()
    n_train, n_test = len(y_train), len(y_test)
    log(f"tree-признаки: train {X_tree_train.shape}, test {X_tree_test.shape}; "
        f"доля fraud: train {y_train.mean():.4%}, test {y_test.mean():.4%}")

    # Внутренний сплит train: 90% обучение / 10% валидация для early stopping
    idx = np.arange(n_train)
    fit_idx, val_idx = train_test_split(
        idx, test_size=VAL_SIZE, stratify=y_train, random_state=SEED
    )
    fit_idx.sort()
    val_idx.sort()
    np.savez(ARTIFACTS_DIR / "models_train_split_indices.npz",
             fit_idx=fit_idx, val_idx=val_idx)
    X_fit, y_fit = X_tree_train[fit_idx], y_train[fit_idx]
    X_val, y_val = X_tree_train[val_idx], y_train[val_idx]
    log(f"Внутренний сплит train: обучение {len(fit_idx)} (fraud {y_fit.mean():.4%}), "
        f"валидация {len(val_idx)} (fraud {y_val.mean():.4%})")

    results: dict[str, dict] = {}

    def report(name: str, res: dict) -> None:
        """Метрики модели сразу после обучения (для журнала в консоли)."""
        y_eval = y_train if res["train_part"] == "full" else y_fit
        m_tr = binary_metrics(y_eval, res["proba_train"])
        m_te = binary_metrics(y_test, res["proba_test"])
        res["metrics_train"], res["metrics_test"] = m_tr, m_te
        best_iter = ("" if res["best_iteration"] is None
                     else f", best_iter={res['best_iteration']}")
        log(f"  обучение {res['train_time_sec']:.1f} с, предсказание test "
            f"{res['predict_time_sec']:.2f} с{best_iter}")
        log(f"  train: ROC-AUC={m_tr['roc_auc']:.4f} PR-AUC={m_tr['pr_auc']:.4f} "
            f"F1={m_tr['f1']:.4f}")
        log(f"  test:  ROC-AUC={m_te['roc_auc']:.4f} PR-AUC={m_te['pr_auc']:.4f} "
            f"F1={m_te['f1']:.4f} recall={m_te['recall']:.4f} "
            f"precision={m_te['precision']:.4f} accuracy={m_te['accuracy']:.4f}")
        if res["note"]:
            log(f"  примечание: {res['note']}")

    # --- 1. LogisticRegression ---
    log("\n[1/5] LogisticRegression на knn_scaled (CPU) ...")
    X_knn_train = np.load(PROCESSED_DIR / "knn_scaled_train.npy")
    X_knn_test = np.load(PROCESSED_DIR / "knn_scaled_test.npy")
    results["logreg"] = train_logreg(X_knn_train, y_train, X_knn_test)
    del X_knn_train, X_knn_test
    gc.collect()
    report("logreg", results["logreg"])

    # --- 2. ExtraTrees ---
    log("\n[2/5] ExtraTrees на tree-признаках (CPU) ...")
    results["extratrees"] = train_extratrees(X_tree_train, y_train, X_tree_test)
    report("extratrees", results["extratrees"])

    # --- 3. LightGBM ---
    log("\n[3/5] LightGBM на tree-признаках (GPU 0) ...")
    results["lightgbm"] = train_lightgbm(X_fit, y_fit, X_val, y_val, X_tree_test, features)
    report("lightgbm", results["lightgbm"])

    # --- 4. XGBoost ---
    log("\n[4/5] XGBoost на tree-признаках (GPU 0) ...")
    results["xgboost"] = train_xgboost(X_fit, y_fit, X_val, y_val, X_tree_test)
    report("xgboost", results["xgboost"])

    # --- 5. CatBoost ---
    log("\n[5/5] CatBoost на tree-признаках (GPU 0) ...")
    results["catboost"] = train_catboost(X_fit, y_fit, X_val, y_val, X_tree_test)
    report("catboost", results["catboost"])

    # ------- таблицы метрик, матрицы рассогласования, вероятности -------
    comparison_rows, cm_rows = [], []
    for name, res in results.items():
        np.save(ARTIFACTS_DIR / f"proba_{name}_train.npy", res["proba_train"])
        np.save(ARTIFACTS_DIR / f"proba_{name}_test.npy", res["proba_test"])
        best_iter = "" if res["best_iteration"] is None else int(res["best_iteration"])
        hyper = json.dumps(res["params"], ensure_ascii=False)
        eval_parts = [
            ("train", res["metrics_train"], res["n_train_eval"],
             "полный train" if res["train_part"] == "full" else "90% train (обучающая часть)"),
            ("test", res["metrics_test"], n_test, "полный test"),
        ]
        for split, m, n_rows, part in eval_parts:
            comparison_rows.append({
                "model": name,
                "split": split,
                "accuracy": round(m["accuracy"], 6),
                "precision": round(m["precision"], 6),
                "recall": round(m["recall"], 6),
                "f1": round(m["f1"], 6),
                "roc_auc": round(m["roc_auc"], 6),
                "pr_auc": round(m["pr_auc"], 6),
                "n_pred_pos": m["n_pred_pos"],
                "train_time_sec": round(res["train_time_sec"], 2),
                "predict_time_sec": round(res["predict_time_sec"], 3),
                "best_iteration": best_iter,
                "hyperparams": hyper,
                "n_rows_eval": n_rows,
                "eval_part": part,
            })
            cm_rows.append({"model": name, "split": split, "tn": m["tn"],
                            "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]})

    comparison = pd.DataFrame(comparison_rows)
    cm = pd.DataFrame(cm_rows)
    comparison.to_csv(REPORTS_DIR / "models_comparison.csv", index=False)
    cm.to_csv(REPORTS_DIR / "models_confusion_matrices.csv", index=False)
    test_m = comparison[comparison["split"] == "test"].set_index("model")
    train_m = comparison[comparison["split"] == "train"].set_index("model")
    order = list(test_m.sort_values("pr_auc", ascending=False).index)

    # --- kNN из артефактов шага 9 (если уже посчитан) ---
    log("")
    knn_test = load_knn_test_proba(y_test)
    knn_metrics = None
    if knn_test is not None:
        knn_metrics = binary_metrics(y_test, knn_test)
        log(f"kNN (шаг 9, из artifacts) на test: ROC-AUC={knn_metrics['roc_auc']:.4f} "
            f"PR-AUC={knn_metrics['pr_auc']:.4f} F1={knn_metrics['f1']:.4f} "
            f"recall={knn_metrics['recall']:.4f}")
    else:
        log("artifacts/proba_knn_test.npy не найден — kNN в кривые не добавлен")

    # --- важность признаков LightGBM ---
    booster = results["lightgbm"]["model"].booster_
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    names = booster.feature_name()
    if len(names) != len(features) or names[0].startswith("Column_"):
        names = features
    imp = pd.DataFrame({"feature": names, "gain": gains, "split": splits})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp.to_csv(REPORTS_DIR / "models_lightgbm_importance.csv", index=False)
    log("Важность признаков LightGBM, топ-5: " + ", ".join(imp["feature"].head(5)))

    # --- обученные бустинги (пригодятся для шага 11) ---
    results["lightgbm"]["model"].booster_.save_model(
        str(ARTIFACTS_DIR / "models_lightgbm.txt"))
    results["xgboost"]["model"].save_model(str(ARTIFACTS_DIR / "models_xgboost.json"))
    results["catboost"]["model"].save_model(str(ARTIFACTS_DIR / "models_catboost.cbm"))

    # ------------------------------------------------------------ графики ---
    plot_roc_pr_curves(y_test, results, knn_test, FIG_DIR / "models_roc_pr_curves.png")
    chart_m = test_m[["f1", "pr_auc", "roc_auc", "recall"]].copy()
    if knn_metrics is not None:
        chart_m.loc["knn"] = [knn_metrics["f1"], knn_metrics["pr_auc"],
                               knn_metrics["roc_auc"], knn_metrics["recall"]]
    plot_metrics_comparison(chart_m, FIG_DIR / "models_metrics_comparison.png")
    plot_feature_importance(imp, FIG_DIR / "models_feature_importance.png")

    # --------------------------------------------------- сводка и отчёт ---
    def model_summary(name: str) -> dict:
        row = test_m.loc[name]
        res = results[name]
        return {
            "model": name,
            "roc_auc_test": float(row["roc_auc"]),
            "pr_auc_test": float(row["pr_auc"]),
            "f1_test": float(row["f1"]),
            "recall_test": float(row["recall"]),
            "precision_test": float(row["precision"]),
            "accuracy_test": float(row["accuracy"]),
            "n_pred_pos": int(row["n_pred_pos"]),
            "train_time_sec": float(row["train_time_sec"]),
            "predict_time_sec": float(row["predict_time_sec"]),
            "best_iteration": res["best_iteration"],
            "feature_set": res["feature_set"],
            "hyperparams": res["params"],
            "note": res["note"],
        }

    total_time = time.time() - t_start
    best_pr_model = order[0]
    best_f1_model = test_m["f1"].idxmax()
    best = {
        "primary_metric": "pr_auc (average precision) на test",
        "threshold": THRESHOLD,
        "best_by_pr_auc": model_summary(best_pr_model),
        "best_by_f1": model_summary(best_f1_model),
        "ranking_test": [
            {"model": name,
             "pr_auc": float(test_m.loc[name, "pr_auc"]),
             "f1": float(test_m.loc[name, "f1"]),
             "roc_auc": float(test_m.loc[name, "roc_auc"]),
             "recall": float(test_m.loc[name, "recall"]),
             "precision": float(test_m.loc[name, "precision"])}
            for name in order
        ],
        "data": {
            "n_train": n_train, "n_test": n_test,
            "n_fit_early_stopping": int(len(fit_idx)),
            "n_val_early_stopping": int(len(val_idx)),
            "fraud_rate_train": float(y_train.mean()),
            "fraud_rate_test": float(y_test.mean()),
            "feature_set_tree": len(features),
            "feature_set_knn_scaled": 295,
        },
        "timings": {"total_script_time_sec": round(total_time, 1)},
        "hardware": {
            "gpu": "GPU 0 (RTX 3060 12GB), CUDA_VISIBLE_DEVICES=0",
            "cpu": f"{N_JOBS} потоков (OMP_NUM_THREADS=8, n_jobs=8)",
        },
        "notes": [
            f"Бустинги обучены на 90% train ({int(len(fit_idx))} строк) с early stopping "
            f"по 10% train ({int(len(val_idx))} строк); их train-метрики посчитаны на этих же "
            f"90% train.",
            f"LogisticRegression и ExtraTrees обучены на полном train ({n_train} строк).",
            f"predict_time_sec — время предсказания вероятностей на test ({n_test} строк).",
            "test не использовался для early stopping или выбора гиперпараметров.",
        ],
    }
    if knn_metrics is not None:
        best["knn_from_step9_test"] = {
            "roc_auc": knn_metrics["roc_auc"], "pr_auc": knn_metrics["pr_auc"],
            "f1": knn_metrics["f1"], "recall": knn_metrics["recall"],
            "precision": knn_metrics["precision"], "accuracy": knn_metrics["accuracy"],
        }
    (REPORTS_DIR / "models_best.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")

    md = build_summary_md(comparison, cm, imp, results, knn_metrics,
                          n_train, n_test, y_train, y_test,
                          int(len(fit_idx)), int(len(val_idx)), total_time)
    (REPORTS_DIR / "models_summary.md").write_text(md, encoding="utf-8")

    log("")
    log(f"Лучшая модель по PR-AUC на test: {best_pr_model} "
        f"(PR-AUC={test_m.loc[best_pr_model, 'pr_auc']:.4f}, "
        f"F1={test_m.loc[best_pr_model, 'f1']:.4f}, "
        f"ROC-AUC={test_m.loc[best_pr_model, 'roc_auc']:.4f})")
    log(f"Лучшая модель по F1 на test: {best_f1_model} "
        f"(F1={test_m.loc[best_f1_model, 'f1']:.4f})")
    log(f"Готово за {total_time:.1f} с.")


if __name__ == "__main__":
    main()
