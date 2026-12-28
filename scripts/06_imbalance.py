"""Шаг 11: борьба с дисбалансом классов — порог, веса классов, undersampling, SMOTE.

Дисбаланс в задаче: fraud ≈ 3.5% (соотношение 27.6:1). Все настройки (пороги,
веса классов, ресемплинг) выполняются ТОЛЬКО на train: 90% train — обучение,
10% train (`val_idx` из `artifacts/models_train_split_indices.npz`) — early stopping
и подбор порога; test (118108 строк) используется исключительно для финальной
оценки.

Подходы:
1. Подбор порога классификации по 10% валидации (правила «max F1» и «recall ≥ 0.80»)
   для уже обученных на шаге 10 бустингов и kNN из шага 9.
2. Веса классов: LightGBM(`scale_pos_weight` = neg/pos), LogisticRegression
   (`class_weight='balanced'`). Для kNN веса классов не применимы (см. отчёт).
3. Undersampling: `RandomUnderSampler` (0.2 и 1.0) + LightGBM; kNN на сбалансированной
   подвыборке 1:1.
4. SMOTE (`imblearn`): подвыборка 90% train (все fraud + 60000 легитимных),
   `sampling_strategy=0.5`, `k_neighbors=5`, в пространстве `knn_scaled` (295
   признаков); LightGBM и kNN на синтетическом наборе + контрольный вариант
   «та же подвыборка без SMOTE».

Запуск: CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 .venv/bin/python scripts/06_imbalance.py

Артефакты:
- reports/imbalance_threshold_metrics.csv — метрики test при разных правилах выбора порога;
- reports/imbalance_comparison.csv      — сводное сравнение всех подходов;
- reports/imbalance_best.json           — рекомендации и ключевые числа;
- reports/imbalance_summary.md          — содержательный отчёт на русском;
- reports/figures/imbalance_pr_curves.png, imbalance_threshold_curve.png,
  imbalance_metrics_bar.png;
- artifacts/imbalance_proba_*.npy, artifacts/imbalance_valproba_*.npy,
  artifacts/imbalance_threshold_curve.csv — вероятности новых моделей и кривая порога.
"""

from __future__ import annotations

import os

# Ресурсы: только GPU 0 и 8 CPU-потоков — второй GPU и остальные ядра заняты
# параллельной задачей.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import faiss  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier  # noqa: E402

import lightgbm as lgb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
N_JOBS = 8                # CPU-потоки (общий ресурс с параллельной задачей)
FAISS_THREADS = 8
BASE_THRESHOLD = 0.5      # порог по умолчанию (шаги 9–10)
RECALL_TARGET = 0.80      # целевой recall для «компромисса в пользу полноты»
KNN_K_BASE = 3            # k, выбранный на шаге 9 по CV-F1
KNN_K_VARIANTS = (3, 7, 15)  # k для kNN на ресемплированных подвыборках
PCA_COMPONENTS = 50       # размерность PCA-пространства kNN (шаг 7)
SMOTE_STRATEGY = 0.5      # доля синтетического minority относительно majority
SMOTE_K_NEIGHBORS = 5
SMOTE_LEGIT_ROWS = 60000  # легитимных транзакций в подвыборке для SMOTE
UNDER_STRATEGIES = (0.2, 1.0)  # sampling_strategy для RandomUnderSampler + LightGBM
EARLY_STOPPING_ROUNDS = 100

RULE_FIXED = "fixed_0.5"
RULE_F1 = "max_f1_val"
RULE_RECALL = "recall80_val"
APPROACH_SUFFIX = {RULE_FIXED: "", RULE_F1: "_threshold_f1", RULE_RECALL: "_threshold_recall80"}
# Для базовых моделей (подход «baseline») строки с подобранным порогом называются
# просто threshold_f1 / threshold_recall80.
BASELINE_RULE_NAME = {RULE_FIXED: "baseline", RULE_F1: "threshold_f1",
                      RULE_RECALL: "threshold_recall80"}

# Параметры LightGBM из шага 10 (без изменений, меняется только способ работы
# с дисбалансом — веса классов или обучающая подвыборка).
LGB_BASE_PARAMS = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "device_type": "gpu",
    "objective": "binary",
    "metric": "auc",  # на GPU AUC считается раз в 5 итераций (см. шаг 10)
    "random_state": SEED,
    "n_jobs": N_JOBS,
    "verbose": -1,
}

FEATURE_SET_TREE = "tree (628 признаков)"
FEATURE_SET_KNN_PCA = "knn_pca (50 компонент)"


# ------------------------------------------------------------------ метрики ---
def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Метрики бинарной классификации при фиксированном пороге."""
    pred = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_pred_pos": int(pred.sum()),
    }


def threshold_max_f1(y_true: np.ndarray, score: np.ndarray) -> float:
    """Порог, максимизирующий F1 на валидации (по всем наблюдаемым score)."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    # Последняя точка PR-кривой (recall = 0) порога не имеет.
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best])


def threshold_for_recall(y_true: np.ndarray, score: np.ndarray,
                         target: float = RECALL_TARGET) -> float:
    """Наибольший порог, при котором recall на валидации не ниже target.

    Берём минимальный префикс объектов с наибольшим score, дающий нужное число
    истинно положительных; порог — score последнего объекта в этом префиксе
    (максимизируем precision при заданном recall).
    """
    order = np.argsort(-score, kind="stable")
    ys = y_true[order].astype(np.int64)
    ss = score[order]
    total_pos = int(ys.sum())
    need = int(np.ceil(target * total_pos))
    tp_cum = np.cumsum(ys)
    idx = int(np.searchsorted(tp_cum, need, side="left"))
    idx = min(idx, len(ss) - 1)
    return float(ss[idx])


def prf_on_grid(y_true: np.ndarray, score: np.ndarray,
                thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision/recall/F1 для сетки порогов (через накопленные суммы по score)."""
    order = np.argsort(-score, kind="stable")
    ys = y_true[order].astype(np.int64)
    ss = score[order]
    total_pos = int(ys.sum())
    tp_cum = np.cumsum(ys)
    # Число объектов со score >= t.
    n_pred = np.searchsorted(-ss, -thresholds, side="right")
    tp = np.where(n_pred > 0, tp_cum[np.clip(n_pred - 1, 0, len(ss) - 1)], 0)
    precision = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), 0.0)
    recall = tp / total_pos
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)
    return precision, recall, f1


# -------------------------------------------------------------- kNN (FAISS) ---
def knn_scores(index_vectors: np.ndarray, index_labels: np.ndarray,
               queries: np.ndarray, ks: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Доли мошеннических соседей для каждого k (точный поиск L2 через FAISS).

    Запросы не входят в индекс (валидация — из fit-части, test — отдельная
    выборка), поэтому исключать «сам себя» не нужно.
    """
    k_max = max(ks)
    index = faiss.IndexFlatL2(index_vectors.shape[1])
    index.add(np.ascontiguousarray(index_vectors, dtype=np.float32))
    _, neighbor_ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k_max)
    prefix = np.cumsum(index_labels[neighbor_ids].astype(np.int32), axis=1)
    return {k: (prefix[:, k - 1].astype(np.float32) / float(k)) for k in ks}


# ------------------------------------------------------------ LightGBM ---
def fit_lightgbm(X_fit: np.ndarray, y_fit: np.ndarray, X_val: np.ndarray,
                 y_val: np.ndarray, X_test: np.ndarray, **overrides) -> dict:
    """LightGBM на GPU 0 с early stopping по ROC-AUC на исходной 10% валидации."""
    params = {**LGB_BASE_PARAMS, **overrides}
    model = lgb.LGBMClassifier(**params)
    t0 = time.perf_counter()
    model.fit(
        X_fit, y_fit, eval_X=(X_val,), eval_y=(y_val,),
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                   lgb.log_evaluation(0)],
    )
    train_time = time.perf_counter() - t0
    proba_val = model.predict_proba(X_val)[:, 1].astype(np.float32)
    proba_test = model.predict_proba(X_test)[:, 1].astype(np.float32)
    return {
        "proba_val": proba_val,
        "proba_test": proba_test,
        "train_time_sec": train_time,
        "best_iteration": int(model.best_iteration_),
        "val_roc_auc": float(model.best_score_["valid_0"]["auc"]),
        "model": model,
    }


# ------------------------------------------------------------------ данные ---
def load_data() -> dict:
    """Загружает подготовленные матрицы (шаги 4–7), таргеты и индексы сплита."""
    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    tree_features = list(meta["tree_features"])
    knn_features = list(meta["knn_features"])

    train_df = pd.read_parquet(PROCESSED_DIR / "tree_train.parquet", columns=tree_features)
    test_df = pd.read_parquet(PROCESSED_DIR / "tree_test.parquet", columns=tree_features)
    X_tree_train = train_df[tree_features].to_numpy(dtype=np.float32)
    X_tree_test = test_df[tree_features].to_numpy(dtype=np.float32)
    del train_df, test_df
    gc.collect()

    y_train = np.load(PROCESSED_DIR / "y_train.npy").astype(np.int8)
    y_test = np.load(PROCESSED_DIR / "y_test.npy").astype(np.int8)
    split = np.load(ARTIFACTS_DIR / "models_train_split_indices.npz")
    fit_idx = split["fit_idx"].astype(np.int64)
    val_idx = split["val_idx"].astype(np.int64)

    X_scaled_train = np.load(PROCESSED_DIR / "knn_scaled_train.npy")
    X_scaled_test = np.load(PROCESSED_DIR / "knn_scaled_test.npy")
    X_pca_train = np.load(PROCESSED_DIR / "knn_pca_train.npy")
    X_pca_test = np.load(PROCESSED_DIR / "knn_pca_test.npy")

    # Проверки корректности входных данных.
    assert X_tree_train.shape == (len(y_train), len(tree_features))
    assert X_tree_test.shape == (len(y_test), len(tree_features))
    assert X_scaled_train.shape == (len(y_train), len(knn_features))
    assert X_pca_train.shape == (len(y_train), PCA_COMPONENTS)
    assert np.intersect1d(fit_idx, val_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([fit_idx, val_idx])), np.arange(len(y_train)))

    return {
        "tree_features": tree_features,
        "knn_features": knn_features,
        "X_tree_train": X_tree_train,
        "X_tree_test": X_tree_test,
        "X_scaled_train": X_scaled_train,
        "X_scaled_test": X_scaled_test,
        "X_pca_train": X_pca_train,
        "X_pca_test": X_pca_test,
        "y_train": y_train,
        "y_test": y_test,
        "fit_idx": fit_idx,
        "val_idx": val_idx,
    }


# ----------------------------------------------------- строки результатов ---
def build_rows(y_true: np.ndarray, score: np.ndarray, threshold: float,
               y_val: np.ndarray | None = None, val_score: np.ndarray | None = None) -> dict:
    """Метрики test (и валидации, если она есть) для одной строки таблицы."""
    m = binary_metrics(y_true, score, threshold)
    row = {
        "threshold": round(float(threshold), 8),
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "roc_auc": m["roc_auc"],
        "pr_auc": m["pr_auc"],
        "tn": m["tn"],
        "fp": m["fp"],
        "fn": m["fn"],
        "tp": m["tp"],
        # Стоимость ошибок: сколько «единиц FP» стоит решение (FN дороже FP).
        "cost_fn10_fp1": m["fn"] * 10 + m["fp"],
        "cost_fn50_fp1": m["fn"] * 50 + m["fp"],
    }
    if y_val is not None and val_score is not None:
        v = binary_metrics(y_val, val_score, threshold)
        row["val_precision"] = v["precision"]
        row["val_recall"] = v["recall"]
        row["val_f1"] = v["f1"]
    else:
        row["val_precision"] = np.nan
        row["val_recall"] = np.nan
        row["val_f1"] = np.nan
    return row


def add_threshold_approach(comp_rows: list[dict], threshold_rows: list[dict] | None,
                           approach: str, model: str, feature_set: str, train_rows: int,
                           y_val: np.ndarray, val_score: np.ndarray, y_test: np.ndarray,
                           test_score: np.ndarray, train_time_sec: float | None,
                           note: str = "") -> dict:
    """Добавляет три строки: порог 0.5, порог max F1 на валидации, порог recall ≥ 0.80.

    Возвращает словарь выбранных порогов по правилам.
    """
    rules = [
        (RULE_FIXED, BASE_THRESHOLD),
        (RULE_F1, threshold_max_f1(y_val, val_score)),
        (RULE_RECALL, threshold_for_recall(y_val, val_score, RECALL_TARGET)),
    ]
    chosen: dict[str, float] = {}
    for rule, thr in rules:
        chosen[rule] = thr
        metrics = build_rows(y_test, test_score, thr, y_val=y_val, val_score=val_score)
        comp_rows.append({
            "approach": (BASELINE_RULE_NAME[rule] if approach == "baseline"
                         else f"{approach}{APPROACH_SUFFIX[rule]}"),
            "model": model,
            "feature_set": feature_set,
            "train_rows": int(train_rows),
            "threshold_rule": rule,
            **metrics,
            "train_time_sec": None if train_time_sec is None else round(train_time_sec, 2),
            "note": note,
        })
        if threshold_rows is not None:
            threshold_rows.append({
                "model": model,
                "threshold_rule": rule,
                "threshold": metrics["threshold"],
                **{k: metrics[k] for k in ("accuracy", "precision", "recall", "f1",
                                           "roc_auc", "pr_auc", "tn", "fp", "fn", "tp")},
                "val_precision": metrics["val_precision"],
                "val_recall": metrics["val_recall"],
                "val_f1": metrics["val_f1"],
            })
    return chosen


def add_fixed_approach(comp_rows: list[dict], approach: str, model: str, feature_set: str,
                       train_rows: int, y_test: np.ndarray, test_score: np.ndarray,
                       threshold: float, train_time_sec: float | None,
                       note: str = "") -> None:
    """Строка для модели без валидационной части (kNN на ресемплированных подвыборках)."""
    metrics = build_rows(y_test, test_score, threshold)
    comp_rows.append({
        "approach": approach,
        "model": model,
        "feature_set": feature_set,
        "train_rows": int(train_rows),
        "threshold_rule": RULE_FIXED,
        **metrics,
        "train_time_sec": None if train_time_sec is None else round(train_time_sec, 2),
        "note": note,
    })
# ------------------------------------------------- раздел 1: выбор порога ---
def val_proba_saved_models(X_val: np.ndarray) -> dict:
    """Вероятности на 10% валидации от бустингов, обученных на шаге 10.

    Модели загружаются из artifacts/, поэтому обучение не повторяется. Проверка
    на обучающей части показала, что LightGBM воспроизводит сохранённые
    вероятности точно, XGBoost/CatBoost — с точностью float32.
    """
    out: dict[str, dict] = {}
    booster = lgb.Booster(model_file=str(ARTIFACTS_DIR / "models_lightgbm.txt"))
    out["lightgbm"] = {
        "proba": booster.predict(X_val).astype(np.float32),
        "n_trees": int(booster.num_trees()),
    }
    del booster

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(ARTIFACTS_DIR / "models_xgboost.json"))
    out["xgboost"] = {
        "proba": xgb_model.predict_proba(X_val)[:, 1].astype(np.float32),
        "n_trees": int(xgb_model.best_iteration),
    }
    del xgb_model

    cb_model = CatBoostClassifier()
    cb_model.load_model(str(ARTIFACTS_DIR / "models_catboost.cbm"))
    out["catboost"] = {
        "proba": cb_model.predict_proba(X_val)[:, 1].astype(np.float32),
        "n_trees": int(cb_model.get_best_iteration()),
    }
    del cb_model
    return out


def section_threshold(data: dict, comp_rows: list[dict],
                      threshold_rows: list[dict]) -> dict:
    """Подбор порога для lightgbm/xgboost/catboost (модели шага 10) и kNN (шаг 9)."""
    y_train, y_test = data["y_train"], data["y_test"]
    fit_idx, val_idx = data["fit_idx"], data["val_idx"]
    y_val = y_train[val_idx]

    print("[1/5] Подбор порога классификации на 10% валидации train ...")
    t0 = time.perf_counter()
    val_preds = val_proba_saved_models(data["X_tree_train"][val_idx])
    print(f"  загрузка бустингов и предсказание на валидации: {time.perf_counter() - t0:.1f} с")

    # kNN (k=3): индекс по 90% fit-части в PCA-пространстве, запросы — валидация.
    t0 = time.perf_counter()
    knn_val_scores = knn_scores(
        data["X_pca_train"][fit_idx], y_train[fit_idx],
        data["X_pca_train"][val_idx], (KNN_K_BASE,),
    )
    val_preds["knn"] = {"proba": knn_val_scores[KNN_K_BASE], "n_trees": None}
    print(f"  kNN: поиск соседей для валидации (FAISS, k={KNN_K_BASE}): "
          f"{time.perf_counter() - t0:.1f} с; "
          f"доля val-объектов с score > 0: {np.mean(val_preds['knn']['proba'] > 0):.3%}")

    base_meta = {
        "lightgbm": {"feature_set": FEATURE_SET_TREE, "train_rows": len(fit_idx),
                      "train_time_sec": None,
                      "note": "модель шага 10 (976 деревьев), обучена на 90% train"},
        "xgboost": {"feature_set": FEATURE_SET_TREE, "train_rows": len(fit_idx),
                    "train_time_sec": None,
                    "note": "модель шага 10 (1984 дерева), обучена на 90% train"},
        "catboost": {"feature_set": FEATURE_SET_TREE, "train_rows": len(fit_idx),
                     "train_time_sec": None,
                     "note": "модель шага 10 (2000 итераций), обучена на 90% train"},
        "knn": {"feature_set": FEATURE_SET_KNN_PCA, "train_rows": len(y_train),
                "train_time_sec": None,
                "note": "kNN (k=3, равномерное голосование) шага 9, индекс по всему train; "
                        "score — доля fraud-соседей"},
    }

    base: dict[str, dict] = {}
    for model in ("lightgbm", "xgboost", "catboost", "knn"):
        test_score = np.load(ARTIFACTS_DIR / f"proba_{model}_test.npy").astype(np.float32)
        assert test_score.shape == (len(y_test),)
        thresholds = add_threshold_approach(
            comp_rows, threshold_rows, approach="baseline", model=model,
            feature_set=base_meta[model]["feature_set"],
            train_rows=base_meta[model]["train_rows"],
            y_val=y_val, val_score=val_preds[model]["proba"],
            y_test=y_test, test_score=test_score,
            train_time_sec=None, note=base_meta[model]["note"],
        )
        base[model] = {
            "val_proba": val_preds[model]["proba"],
            "test_proba": test_score,
            "thresholds": thresholds,
        }
        print(f"  {model}: порог max F1 = {thresholds[RULE_F1]:.4f}, "
              f"порог recall≥{RECALL_TARGET:.2f} = {thresholds[RULE_RECALL]:.4f}")

    # Контроль: метрики при 0.5 должны совпасть с шагом 10 (lightgbm F1 = 0.7761).
    lgb_base = binary_metrics(y_test, base["lightgbm"]["test_proba"], BASE_THRESHOLD)
    print(f"  контроль: lightgbm@0.5 F1={lgb_base['f1']:.4f}, "
          f"PR-AUC={lgb_base['pr_auc']:.4f}, recall={lgb_base['recall']:.4f}")
    return base


# ------------------------------------------------ раздел 2: веса классов ---
def section_class_weights(data: dict, comp_rows: list[dict],
                          threshold_rows: list[dict]) -> dict:
    """LightGBM(scale_pos_weight) и LogisticRegression(class_weight='balanced')."""
    print("[2/5] Веса классов ...")
    y_train, y_test = data["y_train"], data["y_test"]
    fit_idx, val_idx = data["fit_idx"], data["val_idx"]
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]
    out: dict[str, dict] = {}

    # --- LightGBM: scale_pos_weight = neg/pos (на 90% fit-части train) ---
    n_pos = int(y_fit.sum())
    n_neg = int(len(y_fit) - n_pos)
    scale_pos_weight = n_neg / n_pos
    X_fit = data["X_tree_train"][fit_idx]
    X_val = data["X_tree_train"][val_idx]
    res = fit_lightgbm(X_fit, y_fit, X_val, y_val, data["X_tree_test"],
                       scale_pos_weight=scale_pos_weight)
    del X_fit, X_val
    gc.collect()
    print(f"  LightGBM(scale_pos_weight={scale_pos_weight:.2f}): "
          f"{res['train_time_sec']:.1f} с, best_iter={res['best_iteration']}, "
          f"val ROC-AUC={res['val_roc_auc']:.4f}")
    thresholds = add_threshold_approach(
        comp_rows, threshold_rows=None, approach="class_weight", model="lightgbm",
        feature_set=FEATURE_SET_TREE, train_rows=len(fit_idx),
        y_val=y_val, val_score=res["proba_val"],
        y_test=y_test, test_score=res["proba_test"],
        train_time_sec=res["train_time_sec"],
        note=f"scale_pos_weight=neg/pos={scale_pos_weight:.2f}, early stopping на 10% train",
    )
    np.save(ARTIFACTS_DIR / "imbalance_proba_lightgbm_class_weight_test.npy", res["proba_test"])
    np.save(ARTIFACTS_DIR / "imbalance_valproba_lightgbm_class_weight.npy", res["proba_val"])
    out["lightgbm_class_weight"] = {
        "val_proba": res["proba_val"], "test_proba": res["proba_test"],
        "thresholds": thresholds, "train_time_sec": res["train_time_sec"],
        "best_iteration": res["best_iteration"], "scale_pos_weight": float(scale_pos_weight),
        "val_roc_auc": res["val_roc_auc"],
    }
    del res["model"]
    gc.collect()

    # --- LogisticRegression(class_weight='balanced') на knn_scaled (CPU) ---
    X_lr_fit = data["X_scaled_train"][fit_idx]
    X_lr_val = data["X_scaled_train"][val_idx]
    t0 = time.perf_counter()
    clf = LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=300,
                             class_weight="balanced", random_state=SEED)
    clf.fit(X_lr_fit, y_fit)
    lr_time = time.perf_counter() - t0
    lr_val = clf.predict_proba(X_lr_val)[:, 1].astype(np.float32)
    lr_test = clf.predict_proba(data["X_scaled_test"])[:, 1].astype(np.float32)
    del X_lr_fit, X_lr_val
    gc.collect()
    print(f"  LogisticRegression(class_weight='balanced'): {lr_time:.1f} с, "
          f"n_iter={int(clf.n_iter_[0])}")
    thresholds_lr = add_threshold_approach(
        comp_rows, threshold_rows=None, approach="class_weight_logreg", model="logreg",
        feature_set="knn_scaled (295 признаков)", train_rows=len(fit_idx),
        y_val=y_val, val_score=lr_val, y_test=y_test, test_score=lr_test,
        train_time_sec=lr_time,
        note="class_weight='balanced', solver=lbfgs, alpha=1.0, max_iter=300, обучение на 90% train",
    )
    np.save(ARTIFACTS_DIR / "imbalance_proba_logreg_balanced_test.npy", lr_test)
    np.save(ARTIFACTS_DIR / "imbalance_valproba_logreg_balanced.npy", lr_val)
    out["logreg_balanced"] = {
        "val_proba": lr_val, "test_proba": lr_test, "thresholds": thresholds_lr,
        "train_time_sec": lr_time, "n_iter": int(clf.n_iter_[0]),
    }
    return out


# ------------------------------------------------ раздел 3: undersampling ---
def undersample_keep_indices(y: np.ndarray, strategy: float) -> np.ndarray:
    """Индексы строк, остающихся после RandomUnderSampler.

    Ресемплируются только целочисленные индексы (n×1), а не матрица 425188×628 —
    так RandomUnderSampler(random_state=42) применяется без копирования данных.
    """
    idx = np.arange(len(y), dtype=np.int32).reshape(-1, 1)
    sampler = RandomUnderSampler(sampling_strategy=strategy, random_state=SEED)
    kept, _ = sampler.fit_resample(idx, y)
    return kept.ravel()


def section_undersampling(data: dict, comp_rows: list[dict]) -> dict:
    """LightGBM на undersampled train (0.2 и 1.0) и kNN на сбалансированной 1:1 подвыборке."""
    print("[3/5] Undersampling ...")
    y_train, y_test = data["y_train"], data["y_test"]
    fit_idx, val_idx = data["fit_idx"], data["val_idx"]
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]
    out: dict[str, dict] = {}

    X_fit = data["X_tree_train"][fit_idx]
    X_val = data["X_tree_train"][val_idx]
    for strategy in UNDER_STRATEGIES:
        kept = undersample_keep_indices(y_fit, strategy)
        X_sub, y_sub = X_fit[kept], y_fit[kept]
        name = f"undersampling_{strategy:.1f}"
        res = fit_lightgbm(X_sub, y_sub, X_val, y_val, data["X_tree_test"])
        n_pos, n_neg = int(y_sub.sum()), int(len(y_sub) - y_sub.sum())
        print(f"  LightGBM + {name}: {len(y_sub)} строк (fraud {n_pos}, legit {n_neg}, "
              f"доля fraud {y_sub.mean():.1%}), {res['train_time_sec']:.1f} с, "
              f"best_iter={res['best_iteration']}, val ROC-AUC={res['val_roc_auc']:.4f}")
        thresholds = add_threshold_approach(
            comp_rows, threshold_rows=None, approach=name, model="lightgbm",
            feature_set=FEATURE_SET_TREE, train_rows=len(y_sub),
            y_val=y_val, val_score=res["proba_val"],
            y_test=y_test, test_score=res["proba_test"],
            train_time_sec=res["train_time_sec"],
            note=(f"RandomUnderSampler(sampling_strategy={strategy}, random_state=42) на 90% "
                  f"train: {n_pos} fraud + {n_neg} legit (доля fraud {y_sub.mean():.1%}); "
                  f"валидация для early stopping — исходная 10% train"),
        )
        np.save(ARTIFACTS_DIR / f"imbalance_proba_lightgbm_{name}_test.npy", res["proba_test"])
        np.save(ARTIFACTS_DIR / f"imbalance_valproba_lightgbm_{name}.npy", res["proba_val"])
        out[name] = {
            "val_proba": res["proba_val"], "test_proba": res["proba_test"],
            "thresholds": thresholds, "train_time_sec": res["train_time_sec"],
            "best_iteration": res["best_iteration"], "n_rows": len(y_sub),
            "n_fraud": n_pos, "n_legit": n_neg, "val_roc_auc": res["val_roc_auc"],
        }
        del res["model"], X_sub, y_sub
        gc.collect()
        del kept
    del X_fit, X_val
    gc.collect()

    # --- kNN на сбалансированной подвыборке 1:1 (весь train) ---
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y_train == 1)
    neg = np.flatnonzero(y_train == 0)
    neg_sample = rng.choice(neg, size=len(pos), replace=False)
    sel = np.sort(np.concatenate([pos, neg_sample]))
    y_sub = y_train[sel]
    assert int(y_sub.sum()) == len(pos) and y_sub.mean() == 0.5
    search_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = knn_scores(data["X_pca_train"][sel], y_sub, data["X_pca_test"], KNN_K_VARIANTS)
    knn_time = time.perf_counter() - t0
    print(f"  kNN + undersampling 1:1: индекс {len(sel)} объектов "
          f"(fraud {int(y_sub.sum())}, legit {len(sel) - int(y_sub.sum())}), "
          f"поиск по test {knn_time:.1f} с")
    for k in KNN_K_VARIANTS:
        add_fixed_approach(
            comp_rows, approach=f"undersampling_1.0_knn_k{k}", model="knn",
            feature_set=FEATURE_SET_KNN_PCA, train_rows=len(sel),
            y_test=y_test, test_score=scores[k], threshold=BASE_THRESHOLD,
            train_time_sec=knn_time + search_time,
            note=(f"kNN (k={k}, равномерное голосование) на сбалансированной подвыборке "
                  f"train 1:1: {int(y_sub.sum())} fraud + {len(sel) - int(y_sub.sum())} "
                  f"случайных legit (seed 42); порог 0.5 — естественная граница для "
                  f"сбалансированного индекса"),
        )
    out["knn_undersampling"] = {
        "scores": scores, "n_rows": len(sel), "n_fraud": int(y_sub.sum()),
        "train_time_sec": knn_time + search_time,
    }
    return out
# ------------------------------------------------------ раздел 4: SMOTE ---
def section_smote(data: dict, comp_rows: list[dict]) -> dict:
    """SMOTE на подвыборке 90% train в пространстве knn_scaled (295 признаков).

    Подвыборка берётся только из fit-части (90% train), чтобы 10% валидации
    осталась «чистой» для early stopping и подбора порога: синтетические объекты
    строятся интерполяцией между fraud-объектами fit-части и не содержат
    информации из валидации.
    """
    print("[4/5] SMOTE ...")
    y_train, y_test = data["y_train"], data["y_test"]
    fit_idx, val_idx = data["fit_idx"], data["val_idx"]
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]
    out: dict[str, dict] = {}

    # --- подвыборка: все fraud из fit-части + 60000 случайных legit ---
    rng = np.random.default_rng(SEED)
    fit_pos = fit_idx[y_fit == 1]
    fit_neg = fit_idx[y_fit == 0]
    neg_sample = rng.choice(fit_neg, size=SMOTE_LEGIT_ROWS, replace=False)
    sel = np.sort(np.concatenate([fit_pos, neg_sample]))
    X_sub = data["X_scaled_train"][sel]
    y_sub = y_train[sel]
    print(f"  подвыборка: {len(sel)} строк (fraud {int(y_sub.sum())} = {y_sub.mean():.2%})")

    # --- SMOTE ---
    t0 = time.perf_counter()
    smote = SMOTE(sampling_strategy=SMOTE_STRATEGY, k_neighbors=SMOTE_K_NEIGHBORS,
                  random_state=SEED)
    X_smote, y_smote = smote.fit_resample(X_sub, y_sub)
    smote_time = time.perf_counter() - t0
    X_smote = np.ascontiguousarray(X_smote, dtype=np.float32)
    y_smote = y_smote.astype(np.int8)
    n_synthetic = int(y_smote.sum()) - int(y_sub.sum())
    print(f"  SMOTE(sampling_strategy={SMOTE_STRATEGY}, k={SMOTE_K_NEIGHBORS}): "
          f"{len(y_sub)} -> {len(y_smote)} строк, синтетических fraud {n_synthetic} "
          f"({smote_time:.1f} с); доля fraud {y_smote.mean():.2%}")

    # --- LightGBM на SMOTE-наборе и на той же подвыборке без SMOTE ---
    X_val_scaled = data["X_scaled_train"][val_idx]
    variants = {
        "smote_0.5": (X_smote, y_smote),
        "subsample_baseline": (X_sub, y_sub),
    }
    for name, (X_tr, y_tr) in variants.items():
        res = fit_lightgbm(X_tr, y_tr, X_val_scaled, y_val, data["X_scaled_test"])
        print(f"  LightGBM + {name} (knn_scaled, 295 признаков): {len(y_tr)} строк, "
              f"{res['train_time_sec']:.1f} с, best_iter={res['best_iteration']}, "
              f"val ROC-AUC={res['val_roc_auc']:.4f}")
        thresholds = add_threshold_approach(
            comp_rows, threshold_rows=None, approach=name, model="lightgbm",
            feature_set="knn_scaled (295 признаков)", train_rows=len(y_tr),
            y_val=y_val, val_score=res["proba_val"],
            y_test=y_test, test_score=res["proba_test"],
            train_time_sec=res["train_time_sec"],
            note=(f"knn_scaled (295 признаков), {len(y_tr)} строк: все fraud fit-части "
                  f"({int(y_fit.sum())}) + {SMOTE_LEGIT_ROWS} случайных legit"
                  + (f" + {n_synthetic} синтетических fraud (SMOTE, "
                     f"sampling_strategy={SMOTE_STRATEGY}, k={SMOTE_K_NEIGHBORS}, seed 42)"
                     if name != "subsample_baseline" else " (без SMOTE — контроль)")),
        )
        np.save(ARTIFACTS_DIR / f"imbalance_proba_lightgbm_{name}_test.npy", res["proba_test"])
        np.save(ARTIFACTS_DIR / f"imbalance_valproba_lightgbm_{name}.npy", res["proba_val"])
        out[name] = {
            "val_proba": res["proba_val"], "test_proba": res["proba_test"],
            "thresholds": thresholds, "train_time_sec": res["train_time_sec"],
            "best_iteration": res["best_iteration"], "val_roc_auc": res["val_roc_auc"],
            "n_rows": len(y_tr), "n_fraud": int(y_tr.sum()),
        }
        del res["model"]
        gc.collect()

    # --- kNN в PCA-пространстве на тех же наборах ---
    # PCA пересчитывается на knn_scaled_train (шаг 7: randomized SVD, seed 42,
    # 50 компонент) — он нужен, чтобы спроецировать синтетические объекты,
    # которых на шаге 7 не было. Оба набора (индекс и запросы test) проецируются
    # одним и тем же объектом PCA, поэтому расхождение знаков не влияет на L2.
    t0 = time.perf_counter()
    pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=SEED)
    pca.fit(data["X_scaled_train"])
    pca_time = time.perf_counter() - t0
    queries = pca.transform(data["X_scaled_test"]).astype(np.float32)
    # Сверка с PCA шага 7 (допустимо отличие только в пределах численной точности).
    corr_ref = float(np.corrcoef(queries[:5000, 0], data["X_pca_test"][:5000, 0])[0, 1])
    maxdiff_ref = float(np.abs(queries[:5000] - data["X_pca_test"][:5000]).max())
    print(f"  PCA (50 компонент) пересчитан за {pca_time:.1f} с; сверка с шагом 7: "
          f"corr(PC1)={corr_ref:.6f}, maxdiff={maxdiff_ref:.4f}")

    knn_variants = {
        "smote_0.5": (X_smote, y_smote),
        "subsample_baseline": (X_sub, y_sub),
    }
    for name, (X_tr, y_tr) in knn_variants.items():
        t0 = time.perf_counter()
        index_pca = pca.transform(X_tr).astype(np.float32)
        scores = knn_scores(index_pca, y_tr, queries, KNN_K_VARIANTS)
        knn_time = time.perf_counter() - t0
        print(f"  kNN + {name}: индекс {len(y_tr)} объектов, поиск по test {knn_time:.1f} с")
        for k in KNN_K_VARIANTS:
            add_fixed_approach(
                comp_rows, approach=f"{name}_knn_k{k}", model="knn",
                feature_set=FEATURE_SET_KNN_PCA, train_rows=len(y_tr),
                y_test=y_test, test_score=scores[k], threshold=BASE_THRESHOLD,
                train_time_sec=knn_time + (smote_time if name == "smote_0.5" else 0.0),
                note=(f"kNN (k={k}, равномерное голосование) на "
                      + ("SMOTE-наборе" if name == "smote_0.5" else "той же подвыборке без SMOTE (контроль)")
                      + f": {len(y_tr)} строк, fraud {int(y_tr.sum())} ({y_tr.mean():.1%})"),
            )
        out[f"knn_{name}"] = {"scores": scores, "n_rows": len(y_tr),
                              "train_time_sec": knn_time}
        del index_pca
        gc.collect()

    out["meta"] = {
        "n_subsample_rows": int(len(y_sub)),
        "n_subsample_fraud": int(y_sub.sum()),
        "n_legit_rows": int(SMOTE_LEGIT_ROWS),
        "n_smote_rows": int(len(y_smote)),
        "n_smote_fraud": int(y_smote.sum()),
        "n_synthetic_fraud": n_synthetic,
        "smote_time_sec": smote_time,
        "pca_time_sec": pca_time,
        "pca_corr_with_step7": corr_ref,
        "pca_maxdiff_with_step7": maxdiff_ref,
        "pca_cumulative_variance": float(np.cumsum(pca.explained_variance_ratio_)[-1]),
    }
    del X_smote, y_smote, X_sub, y_sub, X_val_scaled
    gc.collect()
    return out
# ------------------------------------------------------------- графики ---
def plot_threshold_curve(y_val: np.ndarray, val_proba: np.ndarray,
                         thresholds: dict, path: Path) -> None:
    """Precision/Recall/F1 в зависимости от порога (10% валидация, LightGBM)."""
    # Слева (малые пороги) кривые меняются быстрее — сетка там плотнее.
    grid = np.unique(np.concatenate([np.linspace(0.0, 0.2, 401), np.linspace(0.2, 1.0, 321)]))
    precision, recall, f1 = prf_on_grid(y_val, val_proba, grid)

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.plot(grid, precision, color="#4c72b0", lw=1.8, label="Precision (точность тревог)")
    ax.plot(grid, recall, color="#c44e52", lw=1.8, label="Recall (полнота по fraud)")
    ax.plot(grid, f1, color="#55a868", lw=2.4, label="F1-мера")
    marks = [
        (BASE_THRESHOLD, "#7f7f7f", "--", f"порог по умолчанию {BASE_THRESHOLD:.2f}"),
        (thresholds[RULE_F1], "#2e7d32", "--",
         f"порог max F1 = {thresholds[RULE_F1]:.3f}"),
        (thresholds[RULE_RECALL], "#8c564b", ":",
         f"порог recall ≥ {RECALL_TARGET:.2f} = {thresholds[RULE_RECALL]:.3f}"),
    ]
    for value, color, style, label in marks:
        ax.axvline(value, color=color, ls=style, lw=1.6, label=label)
    ax.set_xlabel("Порог классификации по вероятности модели")
    ax.set_ylabel("Значение метрики")
    ax.set_title("LightGBM: Precision / Recall / F1 в зависимости от порога\n"
                 f"10% валидационная часть train ({len(y_val)} строк, доля fraud "
                 f"{y_val.mean():.2%})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pr_curves(y_test: np.ndarray, curves: list[dict], path: Path) -> None:
    """PR-кривые на test для основных подходов с отмеченными рабочими точками."""
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    for c in curves:
        precision, recall, _ = precision_recall_curve(y_test, c["score"])
        m = binary_metrics(y_test, c["score"], c["threshold"])
        ax.plot(recall, precision, color=c["color"], ls=c.get("ls", "-"),
                lw=c.get("lw", 1.6), alpha=c.get("alpha", 0.95),
                label=f"{c['label']} (порог {c['threshold']:.3f}, F1={m['f1']:.3f}, "
                      f"PR-AUC={m['pr_auc']:.3f})")
        ax.scatter([m["recall"]], [m["precision"]], s=55, color=c["color"],
                   edgecolor="white", linewidth=1.0, zorder=6, marker=c.get("marker", "o"))
    ax.axhline(float(y_test.mean()), color="#7f7f7f", ls=":", lw=1.2,
               label=f"случайный уровень = доля fraud ({y_test.mean():.2%})")
    ax.set_xlabel("Recall (полнота по мошенническим транзакциям)")
    ax.set_ylabel("Precision (доля верных среди тревог)")
    ax.set_title("PR-кривые на test: влияние способа борьбы с дисбалансом\n"
                 "(точки — рабочие пороги, подобранные на 10% валидации train)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_metrics_bar(comp: pd.DataFrame, entries: list[tuple[str, str, str]],
                     path: Path) -> None:
    """Групповая столбчатая диаграмма: F1 / recall / precision / PR-AUC по подходам.

    `entries` — список (approach, model, подпись): одна и та же approach может
    встречаться у разных моделей (например, baseline для LightGBM и kNN).
    """
    metrics = [("f1", "F1-мера", "#4c72b0"), ("recall", "Recall", "#c44e52"),
               ("precision", "Precision", "#55a868"), ("pr_auc", "PR-AUC", "#8172b3")]
    index = comp.set_index(["approach", "model"])
    labels = [label for _, _, label in entries]
    y_pos = np.arange(len(labels))
    height = 0.2

    fig, ax = plt.subplots(figsize=(10.0, 9.0))
    for i, (metric, metric_label, color) in enumerate(metrics):
        values = [float(index.loc[(approach, model), metric]) for approach, model, _ in entries]
        offset = (i - (len(metrics) - 1) / 2) * height
        bars = ax.barh(y_pos + offset, values, height=height, color=color, label=metric_label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + 0.008, bar.get_y() + bar.get_height() / 2,
                    f"{value:.3f}", va="center", fontsize=7.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Значение метрики на test")
    ax.set_xlim(0.0, 1.12)
    ax.set_title("Сравнение подходов к дисбалансу классов на test\n"
                 "(F1, recall, precision — при указанном в подписи пороге; PR-AUC от порога не зависит)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
# ------------------------------------------------------------- отчёт ---
def md_table(header: list[str], rows: list[list[str]]) -> str:
    """Markdown-таблица из заголовка и строк."""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def summary_of(row: pd.Series) -> dict:
    """Компактная сводка строки comparison для JSON (числа округлены)."""
    keys = ["approach", "model", "feature_set", "train_rows", "threshold_rule", "threshold",
            "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
            "tn", "fp", "fn", "tp", "val_precision", "val_recall", "val_f1",
            "cost_fn10_fp1", "cost_fn50_fp1", "train_time_sec"]
    out: dict = {}
    for key in keys:
        value = row.get(key)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            out[key] = None
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        elif isinstance(value, (np.floating, float)):
            out[key] = round(float(value), 6)
        else:
            out[key] = value
    return out


def choose_recommendation(comp: pd.DataFrame) -> dict:
    """Рекомендация: выбор подхода по F1 на валидации (test — только оценка)."""
    tuned = comp[(comp["threshold_rule"] != RULE_FIXED) & comp["val_f1"].notna()]
    best_val = tuned.sort_values("val_f1", ascending=False).iloc[0]
    recall_rows = tuned[tuned["threshold_rule"] == RULE_RECALL]
    best_recall = recall_rows.sort_values("val_f1", ascending=False).iloc[0]
    best_test_f1 = comp.sort_values("f1", ascending=False).iloc[0]
    best_pr_auc = comp.sort_values("pr_auc", ascending=False).iloc[0]
    return {
        "recommended": summary_of(best_val),
        "recommended_recall_0.80": summary_of(best_recall),
        "reference_test_f1_best": summary_of(best_test_f1),
        "reference_test_pr_auc_best": summary_of(best_pr_auc),
    }


def build_summary_md(comp: pd.DataFrame, thr: pd.DataFrame, info: dict,
                     cw: dict, under: dict, smote: dict, timings: dict,
                     best: dict) -> str:
    """Содержательный отчёт шага 11 на русском языке."""
    index = comp.set_index(["approach", "model"])

    def R(approach: str, model: str = "lightgbm") -> pd.Series:
        return index.loc[(approach, model)]

    def f3(value: float) -> str:
        return f"{value:.3f}"

    def f4(value: float) -> str:
        return f"{value:.4f}"

    lgb0 = R("baseline")
    lgb_f1 = R("threshold_f1")
    lgb_rec = R("threshold_recall80")
    scale_pos_weight = cw["lightgbm_class_weight"]["scale_pos_weight"]
    smote_meta = smote["meta"]

    md: list[str] = []
    add = md.append

    add("# Шаг 11. Дисбаланс классов: порог классификации, веса классов, "
        "undersampling, SMOTE")
    add("")
    add(f"Данные: train {info['n_train']} строк (fraud {info['n_fraud_train']} = "
        f"{info['fraud_rate_train']:.3%}), test {info['n_test']} строк (fraud "
        f"{info['n_fraud_test']} = {info['fraud_rate_test']:.3%}); дисбаланс "
        f"{info['imbalance_ratio']:.1f}:1. Модели и признаки — из шагов 4–10.")
    add("")
    add("## Коротко")
    add("")
    add(f"- **Порог классификации — «бесплатный» рычаг**: он не меняет модель и качество "
        f"ранжирования (ROC-AUC и PR-AUC при любом пороге одни и те же), а лишь "
        f"перераспределяет ошибки между FP и FN. Для LightGBM порог max F1 на валидации "
        f"{lgb_f1['threshold']:.3f} вместо 0.5 поднимает recall на test с "
        f"{lgb0['recall']:.3f} до {lgb_f1['recall']:.3f} при падении precision с "
        f"{lgb0['precision']:.3f} до {lgb_f1['precision']:.3f}; F1 меняется с "
        f"{lgb0['f1']:.4f} до {lgb_f1['f1']:.4f}.")
    add(f"- **Веса классов и ресемплинг меняют саму модель** (её потери и, как следствие, "
        f"PR-AUC/ROC-AUC). LightGBM с scale_pos_weight={scale_pos_weight:.2f} при пороге 0.5 "
        f"даёт recall {R('class_weight')['recall']:.3f} / precision "
        f"{R('class_weight')['precision']:.3f} / F1 {R('class_weight')['f1']:.4f} "
        f"против {lgb0['recall']:.3f} / {lgb0['precision']:.3f} / {lgb0['f1']:.4f} у baseline.")
    add(f"- **Цена высокого recall — рост ложных тревог (FP)**: у LightGBM с порогом "
        f"recall ≥ {RECALL_TARGET:.2f} FP = {int(lgb_rec['fp'])} против {int(lgb0['fp'])} при "
        f"пороге 0.5, а пропущенных мошенничеств FN = {int(lgb_rec['fn'])} против "
        f"{int(lgb0['fn'])}.")
    add(f"- **Рекомендация** (выбор по F1 на 10% валидации train, не по test): "
        f"{best['recommended']['approach']} ({best['recommended']['model']}), порог "
        f"{best['recommended']['threshold']:.4f}; на test F1 "
        f"{best['recommended']['f1']:.4f}, recall {best['recommended']['recall']:.3f}, "
        f"precision {best['recommended']['precision']:.3f}, PR-AUC "
        f"{best['recommended']['pr_auc']:.4f}. Если цена пропуска (FN) существенно выше цены "
        f"ложной тревоги (FP) — вариант {best['recommended_recall_0.80']['approach']} "
        f"(порог {best['recommended_recall_0.80']['threshold']:.4f}, recall "
        f"{best['recommended_recall_0.80']['recall']:.3f}, precision "
        f"{best['recommended_recall_0.80']['precision']:.3f}, F1 "
        f"{best['recommended_recall_0.80']['f1']:.4f}).")
    add("")

    # ------------------------------------------------------------ протокол ---
    add("## 1. Протокол: где настраивались пороги и веса (без утечки test)")
    add("")
    add(f"- Train разделён стратифицированно на 90% обучения ({info['n_fit']} строк, "
        f"fraud {info['n_fraud_fit']}) и 10% валидации ({info['n_val']} строк, "
        f"fraud {info['n_fraud_val']}) — те же индексы `fit_idx`/`val_idx` из "
        f"`artifacts/models_train_split_indices.npz`, что и на шаге 10 (проверено: "
        f"пересечение пусто, объединение = весь train).")
    add("- **Пороги** подбираются только по 10% валидации train и затем применяются к "
        "сохранённым вероятностям test. **Веса классов и ресемплинг** применяются только к "
        "90% fit-части; валидация для early stopping и подбора порога остаётся исходной "
        "(несбалансированной). **Test** (118108 строк) используется только для финальной "
        "оценки — ни один параметр по нему не выбирался.")
    add("- Для бустингов шага 10 обучение не повторялось: модели загружены из `artifacts/` "
        "(`models_lightgbm.txt`, `models_xgboost.json`, `models_catboost.cbm`) и предсказали "
        "вероятности на 10% валидации (сверено с сохранёнными `proba_*_train.npy`: "
        "LightGBM — точное совпадение, XGBoost/CatBoost — в пределах точности float32).")
    add("- Для kNN (шаг 9) индекс `faiss.IndexFlatL2` построен по 90% fit-части в "
        "PCA-пространстве (50 компонент), запросы — 10% валидации; score — доля "
        "мошеннических соседей среди k = 3.")
    add("- Правила выбора порога: `fixed_0.5` (порог по умолчанию), `max_f1_val` (порог, "
        "максимизирующий F1 на валидации), `recall80_val` (наибольший порог, при котором "
        "recall на валидации ≥ 0.80, т.е. максимум precision при заданной полноте).")
    add("")

    # -------------------------------------------------------------- порог ---
    add("## 2. Подбор порога классификации")
    add("")
    add("Метрики test при трёх правилах выбора порога (полностью — "
        "`reports/imbalance_threshold_metrics.csv`):")
    add("")
    rows = []
    for _, row in thr.iterrows():
        rows.append([
            row["model"], row["threshold_rule"], f"{row['threshold']:.4f}",
            f3(row["val_recall"]), f4(row["val_f1"]),
            f3(row["precision"]), f3(row["recall"]), f4(row["f1"]),
            f4(row["pr_auc"]), f4(row["roc_auc"]),
            int(row["tn"]), int(row["fp"]), int(row["fn"]), int(row["tp"]),
        ])
    add(md_table(["Модель", "Правило", "Порог", "Val recall", "Val F1", "Test precision",
                  "Test recall", "Test F1", "PR-AUC", "ROC-AUC", "TN", "FP", "FN", "TP"], rows))
    add("")
    for model, display in (("lightgbm", "LightGBM"), ("xgboost", "XGBoost"),
                           ("catboost", "CatBoost"), ("knn", "kNN (k=3)")):
        b, tf, tr = R("baseline", model), R("threshold_f1", model), R("threshold_recall80", model)
        add(f"- **{display}.** Порог max F1 = {tf['threshold']:.4f}: recall "
            f"{b['recall']:.3f} → {tf['recall']:.3f}, precision {b['precision']:.3f} → "
            f"{tf['precision']:.3f}, F1 {b['f1']:.4f} → {tf['f1']:.4f} (FP {int(b['fp'])} → "
            f"{int(tf['fp'])}, FN {int(b['fn'])} → {int(tf['fn'])}). Порог recall ≥ "
            f"{RECALL_TARGET:.2f} = {tr['threshold']:.4f}: recall {tr['recall']:.3f}, "
            f"precision {tr['precision']:.3f}, F1 {tr['f1']:.4f} (FP {int(tr['fp'])}, "
            f"FN {int(tr['fn'])}). ROC-AUC/PR-AUC у всех трёх строк одинаковы "
            f"({b['roc_auc']:.4f} / {b['pr_auc']:.4f}) — порог на ранжирование не влияет.")
    add("")
    add("Интерпретация:")
    add("")
    add(f"- **Порог 0.5 не оптимален при дисбалансе 27.6:1.** Модель обучена на данных, где "
        f"fraud — 3.5%, поэтому её вероятности откалиброваны под эту долю: чтобы получить "
        f"F1-оптимум, порог нужно сдвинуть (у LightGBM — до {lgb_f1['threshold']:.3f}). "
        f"Сдвиг порога вниз — это обмен: каждое дополнительное пойманное мошенничество "
        f"({int(lgb0['fn']) - int(lgb_f1['fn'])} дополнительных TP) стоит "
        f"{int(lgb_f1['fp']) - int(lgb0['fp'])} дополнительных ложных тревог.")
    add("- **ROC-AUC и PR-AUC не зависят от порога** — это метрики качества ранжирования "
        "(насколько мошеннические транзакции получают более высокий score). Порог выбирает "
        "лишь точку на кривой, поэтому «улучшение» за счёт порога — не улучшение модели, а "
        "выбор компромисса precision/recall под стоимость ошибок.")
    add("- **Порог recall ≥ 0.80** даёт заметно более высокий recall при умеренном падении "
        "precision: у LightGBM помечается "
        f"{int(lgb_rec['tp']) + int(lgb_rec['fp'])} транзакций из {info['n_test']} "
        f"({(int(lgb_rec['tp']) + int(lgb_rec['fp'])) / info['n_test']:.2%} всех транзакций) "
        f"против {int(lgb0['tp']) + int(lgb0['fp'])} при пороге 0.5 "
        f"({(int(lgb0['tp']) + int(lgb0['fp'])) / info['n_test']:.2%}).")
    knn_rec = R("threshold_recall80", "knn")
    if knn_rec["threshold"] <= 0.0:
        add(f"- **Особенность kNN: score дискретен** — доля fraud-соседей при k = 3 принимает "
            f"всего 4 значения (0, 1/3, 2/3, 1). Поэтому правило recall ≥ {RECALL_TARGET:.2f} "
            f"вырождается: единственный способ достичь полноты — порог 0 (помечать всё "
            f"мошенничеством), precision падает до {knn_rec['precision']:.3f}, F1 = "
            f"{knn_rec['f1']:.4f}. Это не ошибка расчёта, а следствие грубости score: плавной "
            f"вероятностной шкалы у kNN нет, поэтому порог по нему почти не настраивается "
            f"(более плавный score даёт distance-взвешивание из шага 9).")
    add("")

    # -------------------------------------------------------- веса классов ---
    add("## 3. Веса классов")
    add("")
    add(f"**LightGBM + `scale_pos_weight` = neg/pos = {scale_pos_weight:.2f}** (на 90% "
        f"fit-части train: {info['n_fit'] - info['n_fraud_fit']} легитимных против "
        f"{info['n_fraud_fit']} мошеннических). Вес ошибки на мошеннической транзакции "
        f"умножается на {scale_pos_weight:.1f}: модель сильнее штрафуется за пропуск fraud и "
        f"охотнее поднимает recall. Параметры бустинга, сплит и early stopping — как на шаге 10.")
    add("")
    lr_iter = cw["logreg_balanced"]["n_iter"]
    lr_note = (f"остановилась на лимите итераций ({lr_iter} из 300, ConvergenceWarning — "
               f"не сошлась, как и в шаге 10 при max_iter=200)"
               if lr_iter >= 300 else f"сошлась за {lr_iter} итераций")
    add(f"**LogisticRegression(`class_weight='balanced'`)** на `knn_scaled` (295 признаков, "
        f"CPU, lbfgs, alpha=1.0, max_iter=300, обучение на 90% train; {lr_note}). "
        f"Базовый вариант шага 10 (полный train, без весов, порог 0.5): precision 0.8390, "
        f"recall 0.2674, F1 0.4055, PR-AUC 0.4721.")
    add("")
    rows = []
    for approach, label in (
        ("class_weight", "LightGBM + веса (порог 0.5)"),
        ("class_weight_threshold_f1", "LightGBM + веса (порог max F1)"),
        ("class_weight_threshold_recall80", "LightGBM + веса (порог recall ≥ 0.80)"),
        ("class_weight_logreg", "LogReg balanced (порог 0.5)"),
        ("class_weight_logreg_threshold_f1", "LogReg balanced (порог max F1)"),
        ("class_weight_logreg_threshold_recall80", "LogReg balanced (порог recall ≥ 0.80)"),
    ):
        model = "logreg" if "logreg" in approach else "lightgbm"
        row = R(approach, model)
        rows.append([label, f"{row['threshold']:.4f}", f3(row["precision"]), f3(row["recall"]),
                     f4(row["f1"]), f4(row["pr_auc"]), f4(row["roc_auc"]), int(row["fp"]),
                     int(row["fn"]), int(row["tp"]),
                     f"{row['train_time_sec']:.1f}" if pd.notna(row["train_time_sec"]) else "—"])
    add(md_table(["Подход", "Порог", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC",
                  "FP", "FN", "TP", "Обучение, с"], rows))
    add("")
    add("Интерпретация:")
    add("")
    cw0 = R("class_weight")
    add(f"- Веса классов **меняют саму модель**: у LightGBM при том же пороге 0.5 recall "
        f"вырос с {lgb0['recall']:.3f} до {cw0['recall']:.3f}, precision упал с "
        f"{lgb0['precision']:.3f} до {cw0['precision']:.3f}, F1 — с {lgb0['f1']:.4f} до "
        f"{cw0['f1']:.4f}, PR-AUC {lgb0['pr_auc']:.4f} → {cw0['pr_auc']:.4f}. В отличие от "
        f"сдвига порога здесь меняется и ранжирование: веса перераспределяют внимание "
        f"бустинга на трудные (мошеннические) объекты.")
    cw_rec = R("class_weight_threshold_recall80")
    add(f"- Веса + подобранный порог сильнее всего смещают рабочую точку: "
        f"`class_weight_threshold_recall80` даёт recall "
        f"{cw_rec['recall']:.3f} при precision {cw_rec['precision']:.3f} (F1 "
        f"{cw_rec['f1']:.4f}).")
    add(f"- **LogisticRegression с весами** поднимает recall с 0.2674 (шаг 10) до "
        f"{R('class_weight_logreg', 'logreg')['recall']:.3f} при пороге 0.5 и F1 {R('class_weight_logreg', 'logreg')['f1']:.4f}; "
        f"PR-AUC при этом меняется с 0.4721 до {R('class_weight_logreg', 'logreg')['pr_auc']:.4f}. "
        f"Линейная модель по-прежнему сильно уступает бустингам — веса классов не заменяют "
        f"нелинейность, они лишь сдвигают рабочую точку и слегка меняют границу.")
    add("- **Для kNN веса классов не применимы напрямую:** kNN не оптимизирует функцию потерь "
        "и не имеет `class_weight` — его score это доля fraud-соседей в окрестности. "
        "«Взвесить» редкий класс можно только через изменение голосования (distance-weighted "
        "kNN, шаг 9), увеличение k или ресемплинг обучающего индекса (разделы 4–5).")
    add("")
    # ------------------------------------------------------- undersampling ---
    add("## 4. Undersampling (прореживание большинства легитимного класса)")
    add("")
    add("`imblearn.RandomUnderSampler(random_state=42)` применялся только к 90% fit-части "
        "train; валидация для early stopping и подбора порога — исходная 10% (несбалансированная), "
        "оценка — на полном test.")
    add("")
    add(f"- `sampling_strategy=0.2`: все {under['undersampling_0.2']['n_fraud']} fraud + "
        f"{under['undersampling_0.2']['n_legit']} легитимных "
        f"({under['undersampling_0.2']['n_rows']} строк, доля fraud "
        f"{under['undersampling_0.2']['n_fraud'] / under['undersampling_0.2']['n_rows']:.1%}).")
    add(f"- `sampling_strategy=1.0`: {under['undersampling_1.0']['n_fraud']} fraud + "
        f"{under['undersampling_1.0']['n_legit']} легитимных "
        f"({under['undersampling_1.0']['n_rows']} строк, доля fraud 50%).")
    add(f"- kNN: все {under['knn_undersampling']['n_fraud']} fraud train + "
        f"{under['knn_undersampling']['n_rows'] - under['knn_undersampling']['n_fraud']} "
        f"случайных легитимных (1:1, seed 42), индекс FAISS в PCA-пространстве, "
        f"k = 3, 7, 15.")
    add("")
    rows = []
    for approach, label in (
        ("undersampling_0.2", "LightGBM, undersampling 0.2 (порог 0.5)"),
        ("undersampling_0.2_threshold_f1", "LightGBM, undersampling 0.2 (порог max F1)"),
        ("undersampling_0.2_threshold_recall80", "LightGBM, undersampling 0.2 (порог recall ≥ 0.80)"),
        ("undersampling_1.0", "LightGBM, undersampling 1.0 (порог 0.5)"),
        ("undersampling_1.0_threshold_f1", "LightGBM, undersampling 1.0 (порог max F1)"),
        ("undersampling_1.0_threshold_recall80", "LightGBM, undersampling 1.0 (порог recall ≥ 0.80)"),
        ("undersampling_1.0_knn_k3", "kNN (k=3), undersampling 1:1 (порог 0.5)"),
        ("undersampling_1.0_knn_k7", "kNN (k=7), undersampling 1:1 (порог 0.5)"),
        ("undersampling_1.0_knn_k15", "kNN (k=15), undersampling 1:1 (порог 0.5)"),
    ):
        model = "knn" if "knn" in approach else "lightgbm"
        row = R(approach, model)
        rows.append([label, int(row["train_rows"]), f"{row['threshold']:.4f}",
                     f3(row["precision"]), f3(row["recall"]), f4(row["f1"]),
                     f4(row["pr_auc"]), f4(row["roc_auc"]), int(row["fp"]), int(row["fn"]),
                     f"{row['train_time_sec']:.1f}" if pd.notna(row["train_time_sec"]) else "—"])
    add(md_table(["Подход", "Строк train", "Порог", "Precision", "Recall", "F1", "PR-AUC",
                  "ROC-AUC", "FP", "FN", "Время, с"], rows))
    add("")
    u02, u10 = R("undersampling_0.2"), R("undersampling_1.0")
    knn_base = R("baseline", "knn")
    knn_u3 = R("undersampling_1.0_knn_k3", "knn")
    add("Интерпретация:")
    add("")
    add(f"- **Undersampling меняет prior обучающей выборки**, поэтому вероятности модели "
        f"перестают быть откалиброванными под долю fraud 3.5% на test: при пороге 0.5 "
        f"LightGBM с undersampling 0.2 даёт recall {u02['recall']:.3f} при precision "
        f"{u02['precision']:.3f} (F1 {u02['f1']:.4f}), с undersampling 1.0 — recall "
        f"{u10['recall']:.3f} при precision {u10['precision']:.3f} (F1 {u10['f1']:.4f}); "
        f"PR-AUC {u02['pr_auc']:.4f} и {u10['pr_auc']:.4f} против {lgb0['pr_auc']:.4f} у "
        f"baseline. Ранжирование ухудшается: выбросив ~80–93% легитимных транзакций, модель "
        f"видит меньше разнообразия «нормального» поведения и чаще ошибается на границе.")
    add(f"- **Выигрыш — во времени обучения** (и в доле fraud в обучающей выборке): "
        f"{under['undersampling_0.2']['n_rows']} и {under['undersampling_1.0']['n_rows']} строк "
        f"против {info['n_fit']} у baseline; обучение — "
        f"{under['undersampling_0.2']['train_time_sec']:.1f} с и "
        f"{under['undersampling_1.0']['train_time_sec']:.1f} с против ~85 с (шаг 10).")
    add(f"- **kNN: ресемплинг индекса меняет рабочую точку, а не качество ранжирования.** "
        f"При сбалансированном индексе 1:1 доля fraud-соседей перестаёт «тонуть» в 96.5% "
        f"легитимных: при пороге 0.5 recall растёт с {knn_base['recall']:.3f} (полный train) "
        f"до {knn_u3['recall']:.3f}, но precision падает с {knn_base['precision']:.3f} до "
        f"{knn_u3['precision']:.3f}, F1 — с {knn_base['f1']:.4f} до {knn_u3['f1']:.4f}, "
        f"PR-AUC — с {knn_base['pr_auc']:.4f} до {knn_u3['pr_auc']:.4f} (базовый уровень PR-AUC "
        f"смещается вместе с долей fraud в индексе), ROC-AUC — с {knn_base['roc_auc']:.4f} до "
        f"{knn_u3['roc_auc']:.4f}. Это не улучшение качества, а сдвиг априорной вероятности "
        f"класса в решающем правиле: kNN получает высокий recall без перенастройки порога, "
        f"но ценой десятков тысяч ложных тревог; по F1/PR-AUC он проигрывает baseline kNN.")
    add("")

    # --------------------------------------------------------------- SMOTE ---
    add("## 5. SMOTE (синтетический oversampling)")
    add("")
    add(f"Из-за стоимости и риска SMOTE применялся к подвыборке 90% fit-части train: все "
        f"{smote_meta['n_subsample_fraud']} мошеннических + {smote_meta['n_legit_rows']} "
        f"случайных легитимных транзакций ({smote_meta['n_subsample_rows']} строк) в "
        f"пространстве `knn_scaled` (295 масштабированных признаков). "
        f"`SMOTE(sampling_strategy={SMOTE_STRATEGY}, k_neighbors={SMOTE_K_NEIGHBORS}, "
        f"random_state=42)` добавил {smote_meta['n_synthetic_fraud']} синтетических "
        f"мошеннических транзакций: итог {smote_meta['n_smote_rows']} строк, доля fraud "
        f"{smote_meta['n_smote_fraud'] / smote_meta['n_smote_rows']:.1%} "
        f"({smote_meta['smote_time_sec']:.1f} с). Для выделения эффекта SMOTE обучены "
        f"контрольные модели на той же подвыборке **без** SMOTE (`subsample_baseline`).")
    add("")
    add("Синтетические объекты спроецированы в PCA-пространство пересчитанным PCA "
        f"(50 компонент, seed 42; сверка с PCA шага 7: corr(PC1) = "
        f"{smote_meta['pca_corr_with_step7']:.6f}, maxdiff = "
        f"{smote_meta['pca_maxdiff_with_step7']:.4f}) — синтетических строк в PCA шага 7 не "
        f"было, а интерполяция линейна, поэтому проекция синтетических точек корректна.")
    add("")
    rows = []
    for approach, label in (
        ("smote_0.5", "LightGBM, SMOTE 0.5 (порог 0.5)"),
        ("smote_0.5_threshold_f1", "LightGBM, SMOTE 0.5 (порог max F1)"),
        ("smote_0.5_threshold_recall80", "LightGBM, SMOTE 0.5 (порог recall ≥ 0.80)"),
        ("subsample_baseline", "LightGBM, та же подвыборка без SMOTE (порог 0.5)"),
        ("subsample_baseline_threshold_f1", "LightGBM, та же подвыборка без SMOTE (порог max F1)"),
        ("subsample_baseline_threshold_recall80", "LightGBM, без SMOTE (порог recall ≥ 0.80)"),
        ("smote_0.5_knn_k3", "kNN (k=3), SMOTE-набор"),
        ("smote_0.5_knn_k7", "kNN (k=7), SMOTE-набор"),
        ("smote_0.5_knn_k15", "kNN (k=15), SMOTE-набор"),
        ("subsample_baseline_knn_k3", "kNN (k=3), подвыборка без SMOTE"),
        ("subsample_baseline_knn_k7", "kNN (k=7), подвыборка без SMOTE"),
        ("subsample_baseline_knn_k15", "kNN (k=15), подвыборка без SMOTE"),
    ):
        model = "knn" if "knn" in approach else "lightgbm"
        row = R(approach, model)
        rows.append([label, int(row["train_rows"]), f"{row['threshold']:.4f}",
                     f3(row["precision"]), f3(row["recall"]), f4(row["f1"]),
                     f4(row["pr_auc"]), f4(row["roc_auc"]), int(row["fp"]), int(row["fn"])])
    add(md_table(["Подход", "Строк train", "Порог", "Precision", "Recall", "F1", "PR-AUC",
                  "ROC-AUC", "FP", "FN"], rows))
    add("")
    sm, sb = R("smote_0.5", "lightgbm"), R("subsample_baseline", "lightgbm")
    sm_k3, sb_k3 = R("smote_0.5_knn_k3", "knn"), R("subsample_baseline_knn_k3", "knn")
    add("Интерпретация:")
    add("")
    add(f"- **LightGBM: SMOTE vs та же подвыборка без SMOTE.** При пороге 0.5 SMOTE даёт "
        f"recall {sm['recall']:.3f} против {sb['recall']:.3f}, precision {sm['precision']:.3f} "
        f"против {sb['precision']:.3f}, F1 {sm['f1']:.4f} против {sb['f1']:.4f}, PR-AUC "
        f"{sm['pr_auc']:.4f} против {sb['pr_auc']:.4f}. Синтетические fraud-точки лежат между "
        f"реальными мошенничествами и повышают их плотность в окрестности границы — для "
        f"деревьев это эквивалент мягкого расширения класса.")
    add(f"- **kNN: SMOTE действует так же — как перевзвешивание prior, а не улучшение.** "
        f"(k=3): recall {sb_k3['recall']:.3f} → {sm_k3['recall']:.3f}, но precision "
        f"{sb_k3['precision']:.3f} → {sm_k3['precision']:.3f}, F1 {sb_k3['f1']:.4f} → "
        f"{sm_k3['f1']:.4f}, PR-AUC {sb_k3['pr_auc']:.4f} → {sm_k3['pr_auc']:.4f}, ROC-AUC "
        f"{sb_k3['roc_auc']:.4f} → {sm_k3['roc_auc']:.4f}: ранжирование не улучшилось, "
        f"изменилась только рабочая точка.")
    add(f"- **Но с полным train-бейзлайном SMOTE-модели сравнивать нельзя напрямую**: "
        f"обучающая выборка здесь в {info['n_fit'] / smote_meta['n_smote_rows']:.1f} раза "
        f"меньше (90k против {info['n_fit']} строк), а LightGBM использует 295 признаков "
        f"`knn_scaled` вместо 628 `tree`-признаков (нет label-кодированных категорий и "
        f"индикаторов пропусков для «умеренных» пропусков). Поэтому корректное сравнение — "
        f"только внутри пары «SMOTE / без SMOTE», а не с baseline из раздела 2.")
    add("")
    add("**Ограничения SMOTE в этой задаче (обязательно учитывать):**")
    add("")
    add("- **Интерполяция бинарных и целочисленных признаков.** В `knn_scaled` есть 115 "
        "бинарных индикаторов пропусков (`*__isna`), one-hot колонки и частотные кодирования. "
        "SMOTE усредняет двух соседей с коэффициентом λ ∈ (0, 1), поэтому синтетические "
        "признаки получают дробные значения вида 0.37 там, где физически возможны только 0 "
        "или 1. Для дерева такой объект — просто новое значение на числовой оси, но "
        "содержательно это «транзакция, у которой признак пропущен на 37%».")
    add("- **Медианные импутации и label-коды категорий.** Пропуски в шагах 4–7 заполнялись "
        "медианой (`fit` на train), а строковые категории — label-кодами (например, "
        "`ProductCD` ∈ {0..4}, `DeviceInfo` ∈ {0..1685}). Среднее двух кодов не является "
        "кодом реального устройства или домена — синтетический объект не соответствует ни "
        "одной существующей категории.")
    add("- **Синтетические объекты не имеют физического смысла.** Это выпуклые комбинации "
        "реальных мошенничеств в 295-мерном пространстве: они не описывают новую схему "
        "мошенничества, а лишь «размазывают» уже известные. Модель не получает новой "
        "информации о природе класса — только перевзвешивает уже виденные области.")
    add("- **Риск утечки, если применять SMOTE до сплита.** Синтетические точки строятся по "
        "соседям из minority; если в выборку, к которой применяется SMOTE, попали строки "
        "валидации или test, то синтетические объекты «помнят» их координаты, и оценка "
        "становится оптимистичной. Здесь SMOTE применялся только к 90% fit-части train, "
        "валидация и test в него не входили.")
    add("- **SMOTE искажает вероятности.** Обученная на раздутом классе модель выдаёт "
        "вероятности, откалиброванные под новый prior (33% fraud вместо 3.5%), поэтому "
        "порог 0.5 для неё не имеет смысла «доли мошенничеств» — порог тоже нужно "
        "подбирать (что и сделано по валидации).")
    add("- **Шум на границе.** При 3.5% мошенничеств часть fraud-меток шумная; интерполяция "
        "между реальным мошенничеством и шумным объектом создаёт синтетику, размазанную по "
        "области легитимных транзакций — это повышает FP и снижает precision.")
    add("")

    # ------------------------------------------------------------ стоимость ---
    add("## 6. Цена ошибок и выбор рабочего порога")
    add("")
    add("Мошенническая транзакция, пропущенная моделью (FN), как правило дороже ложной "
        "тревоги (FP): FN — прямой убыток на сумму транзакции и репутационные потери, FP — "
        "стоимость ручной проверки/блокировки. Формализуем: "
        "`Стоимость = C_FN · FN + 1 · FP` на test (118108 транзакций).")
    add("")
    cost_names = ["baseline", "threshold_f1", "threshold_recall80", "class_weight",
                  "class_weight_threshold_f1", "class_weight_threshold_recall80",
                  "undersampling_0.2_threshold_f1", "undersampling_1.0_threshold_f1",
                  "smote_0.5_threshold_f1"]
    cost_df = comp[(comp["approach"].isin(cost_names)) & (comp["model"] == "lightgbm")]
    rows = []
    for _, row in cost_df.sort_values("cost_fn10_fp1").iterrows():
        rows.append([row["approach"], f"{row['threshold']:.4f}", int(row["fp"]), int(row["fn"]),
                     int(row["tp"]), int(row["cost_fn10_fp1"]), int(row["cost_fn50_fp1"])])
    add(md_table(["Подход (LightGBM)", "Порог", "FP", "FN", "TP", "Стоимость при C_FN/C_FP = 10",
                  "Стоимость при C_FN/C_FP = 50"], rows))
    add("")
    best10 = cost_df.sort_values("cost_fn10_fp1").iloc[0]
    best50 = cost_df.sort_values("cost_fn50_fp1").iloc[0]
    add(f"- При отношении стоимостей 10:1 минимум ожидаемой стоимости даёт "
        f"`{best10['approach']}` (порог {best10['threshold']:.4f}, стоимость "
        f"{int(best10['cost_fn10_fp1'])}), при 50:1 — `{best50['approach']}` "
        f"(порог {best50['threshold']:.4f}, стоимость {int(best50['cost_fn50_fp1'])}).")
    add("- Чем дороже FN относительно FP, тем ниже должен быть порог и тем выше recall; "
        "порог 0.5 соответствует неявному предположению C_FN = C_FP, что для "
        "антифрода нереалистично.")
    add("- **Accuracy не показателен:** доля легитимных транзакций 96.50%, поэтому "
        "«всегда легитимно» даёт accuracy 96.50% при recall = 0 и F1 = 0. Все модели в этой "
        "таблице имеют accuracy ≈ 0.972–0.987, то есть различаются на 1–1.5 п.п., тогда как "
        "по recall/F1 разница достигает разы. Более того, сдвиг порога меняет recall "
        "в разы, почти не меняя accuracy — именно поэтому решение о пороге и подходе "
        "принимается по precision/recall/F1/PR-AUC и матрице рассогласования.")
    add("")

    # --------------------------------------------------------- рекомендация ---
    rec = best["recommended"]
    rec80 = best["recommended_recall_0.80"]
    add("## 7. Рекомендация")
    add("")
    add("Выбор подхода делался по F1 на 10% валидации train (валидация не задействована в "
        "обучении ни одной из моделей и не пересекается с test), поэтому приведённые ниже "
        "метрики test — независимая оценка.")
    add("")
    add(f"1. **Основной вариант — `{rec['approach']}` ({rec['model']}), порог "
        f"{rec['threshold']:.4f}.** На test: F1 {rec['f1']:.4f}, precision "
        f"{rec['precision']:.3f}, recall {rec['recall']:.3f}, PR-AUC {rec['pr_auc']:.4f}, "
        f"ROC-AUC {rec['roc_auc']:.4f}, FP {int(rec['fp'])}, FN {int(rec['fn'])}; на "
        f"валидации F1 {rec['val_f1']:.4f}.")
    add(f"2. **Если цена пропуска (FN) высока — `{rec80['approach']}` ({rec80['model']}), "
        f"порог {rec80['threshold']:.4f}**: recall {rec80['recall']:.3f} (ловится "
        f"{rec80['recall']:.1%} мошенничеств), precision {rec80['precision']:.3f}, F1 "
        f"{rec80['f1']:.4f}, FP {int(rec80['fp'])} против {int(lgb0['fp'])} у baseline при "
        f"пороге 0.5.")
    add("3. **Порог 0.5 использовать не нужно**: он выбран не по данным, а по умолчанию, и "
        f"при дисбалансе 27.6:1 не является оптимумом ни по F1, ни по стоимости ошибок "
        f"(см. раздел 6). Правильный процесс: обучить модель один раз, а порог подобрать на "
        f"отложенной части train под матрицу стоимости ошибок.")
    add("4. **Ресемплинг (undersampling) и веса классов** дают другой способ достичь "
        f"высокого recall, но не превосходят baseline с подобранным порогом: они меняют "
        f"ранжирование (PR-AUC) и калибровку вероятностей в худшую сторону. Для kNN "
        f"undersampling/ SMOTE — единственный доступный способ борьбы с дисбалансом "
        f"(весов классов у метода нет), но kNN всё равно уступает бустингам на 0.2–0.3 F1.")
    add("5. **Практический рецепт:** LightGBM (шаг 10) + порог, подобранный по PR-кривой на "
        "валидации; в продакшене порог пересчитывать при смене стоимости ошибок или доли "
        "мошенничеств, а вероятности — калибровать (isotonic/Platt), если они используются "
        "как оценки риска.")
    add("")

    # --------------------------------------------------------- время и ресурсы ---
    add("## 8. Время работы и ресурсы")
    add("")
    rows = [
        ["загрузка данных (tree 628 признаков, knn_scaled, PCA, таргеты)", f"{timings['load_data']:.1f}"],
        ["подбор порога: загрузка бустингов + предсказание на 10% валидации + FAISS для kNN",
         f"{timings['threshold']:.1f}"],
        ["веса классов: LightGBM(scale_pos_weight) + LogisticRegression(balanced)",
         f"{timings['class_weight']:.1f}"],
        ["undersampling: LightGBM ×2 + kNN 1:1", f"{timings['undersampling']:.1f}"],
        ["SMOTE: генерация + LightGBM ×2 + пересчёт PCA + kNN ×2", f"{timings['smote']:.1f}"],
        ["таблицы, графики, отчёт", f"{timings['outputs']:.1f}"],
        ["**итого**", f"**{timings['total']:.1f}**"],
    ]
    add(md_table(["Этап", "Время, с"], rows))
    add("")
    add(f"- **GPU 0** (RTX 3060 12 ГБ, `CUDA_VISIBLE_DEVICES=0`): все обучения LightGBM "
        f"(веса классов, undersampling 0.2/1.0, SMOTE, контрольная подвыборка).")
    add("- **CPU** (8 потоков, `OMP_NUM_THREADS=8`): FAISS-поиск соседей, LogisticRegression, "
        "пересчёт PCA, SMOTE, метрики и графики.")
    add("- Второй GPU и остальные ядра не использовались (параллельная задача).")

    # ------------------------------------------------------------- ограничения ---
    add("## 9. Ограничения")
    add("")
    add(f"- **Порог подбирается на 47244 строках валидации (всего {info['n_fraud_val']} "
        f"мошенничеств)** — оценка порога шумная: сдвиг порога на несколько процентных "
        f"пунктов меняет recall на ~0.01–0.02. Кросс-валидация по порогу не проводилась; "
        f"один и тот же сплит 90/10 используется и для early stopping, и для выбора порога.")
    add("- **Один seed и одно разбиение.** Undersampling и SMOTE случайны (random_state=42); "
        "разброс метрик по разным seed не оценён. Для LightGBM на GPU с subsample/colsample "
        "повторный запуск даёт отличие в третьем знаке (см. шаг 10).")
    add("- **Ресемплированные модели не сравнимы напрямую с baseline по объёму данных.** "
        f"SMOTE-набор и undersampling-выборки содержат 33–90 тыс. строк против "
        f"{info['n_fit']} у baseline; SMOTE-эксперимент к тому же использует 295 признаков "
        f"`knn_scaled` вместо 628 `tree`-признаков. Корректно сравнивать только пары "
        f"«подход / контроль на тех же данных».")
    add("- **kNN на ресемплированных подвыборках оценён при фиксированном пороге 0.5** — "
        "подбирать порог по валидации для них нельзя без утечки (валидационные строки "
        "входили бы в индекс соседей либо синтетика строилась бы по ним). Потенциал "
        "улучшения F1 за счёт порога у них не исчерпан.")
    add("- **SMOTE не решает проблему «мёртвых» бинарных признаков и label-кодов** "
        "(см. ограничения в разделе 5); SMOTENC/SMOTEN или интерполяция только по числовым "
        "признакам могли бы дать более корректные синтетические объекты.")
    add("- **Матрица стоимости ошибок не задана** — использованы иллюстративные отношения "
        "C_FN/C_FP = 10 и 50; реальное решение о пороге должно опираться на бизнес-оценку "
        "стоимости ложной тревоги и пропуска.")
    add("- **Дисбаланс 27.6:1 не является экстремальным** для бустингов: даже без весов и "
        "ресемплинга PR-AUC LightGBM = "
        f"{lgb0['pr_auc']:.4f}. Основной выигрыш шага 11 даёт не ресемплинг, а подбор порога.")
    add("")

    add("## Артефакты")
    add("")
    add("- `reports/imbalance_threshold_metrics.csv` — метрики test для моделей × правил выбора порога;")
    add("- `reports/imbalance_comparison.csv` — сводное сравнение всех подходов "
        "(включая стоимость ошибок и время обучения);")
    add("- `reports/imbalance_best.json` — рекомендации, ключевые числа, параметры;")
    add("- `reports/imbalance_summary.md` — этот отчёт;")
    add("- `reports/figures/imbalance_pr_curves.png`, `imbalance_threshold_curve.png`, "
        "`imbalance_metrics_bar.png`;")
    add("- `artifacts/imbalance_proba_*_test.npy`, `artifacts/imbalance_valproba_*.npy` — "
        "вероятности новых моделей (для повторной оценки при других порогах);")
    add("- `artifacts/imbalance_threshold_curve.csv` — кривая precision/recall/F1 по порогу "
        "(10% валидация, LightGBM).")
    add("")
    return "\n".join(md)
# ------------------------------------------------------------------ main ---
COMP_COLS = ["approach", "model", "feature_set", "train_rows", "threshold_rule", "threshold",
             "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
             "tn", "fp", "fn", "tp", "val_precision", "val_recall", "val_f1",
             "cost_fn10_fp1", "cost_fn50_fp1", "train_time_sec", "note"]
THR_COLS = ["model", "threshold_rule", "threshold", "accuracy", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "tn", "fp", "fn", "tp",
            "val_precision", "val_recall", "val_f1"]


def main() -> None:
    t_start = time.perf_counter()
    faiss.omp_set_num_threads(FAISS_THREADS)
    np.random.seed(SEED)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Шаг 11: борьба с дисбалансом классов (порог, веса, undersampling, SMOTE)")
    print("=" * 78)

    t0 = time.perf_counter()
    data = load_data()
    timings: dict[str, float] = {"load_data": time.perf_counter() - t0}
    y_train, y_test = data["y_train"], data["y_test"]
    fit_idx, val_idx = data["fit_idx"], data["val_idx"]
    info = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_fraud_train": int(y_train.sum()),
        "n_fraud_test": int(y_test.sum()),
        "fraud_rate_train": float(y_train.mean()),
        "fraud_rate_test": float(y_test.mean()),
        "imbalance_ratio": float((len(y_train) - y_train.sum()) / y_train.sum()),
        "n_fit": int(len(fit_idx)),
        "n_val": int(len(val_idx)),
        "n_fraud_fit": int(y_train[fit_idx].sum()),
        "n_fraud_val": int(y_train[val_idx].sum()),
    }
    print(f"Данные: train {info['n_train']} (fraud {info['n_fraud_train']}, "
          f"{info['fraud_rate_train']:.3%}), test {info['n_test']} "
          f"(fraud {info['n_fraud_test']}, {info['fraud_rate_test']:.3%}); "
          f"дисбаланс {info['imbalance_ratio']:.1f}:1; "
          f"fit {info['n_fit']} / val {info['n_val']} "
          f"({timings['load_data']:.1f} с)")

    comp_rows: list[dict] = []
    threshold_rows: list[dict] = []

    t0 = time.perf_counter()
    base = section_threshold(data, comp_rows, threshold_rows)
    timings["threshold"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cw = section_class_weights(data, comp_rows, threshold_rows)
    timings["class_weight"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    under = section_undersampling(data, comp_rows)
    timings["undersampling"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    smote = section_smote(data, comp_rows)
    timings["smote"] = time.perf_counter() - t0

    # ------------------------------------------------ таблицы и артефакты ---
    print("[5/5] Таблицы, графики и отчёт ...")
    t0 = time.perf_counter()
    comp = pd.DataFrame(comp_rows)[COMP_COLS]
    thr = pd.DataFrame(threshold_rows)[THR_COLS]
    comp.to_csv(REPORTS_DIR / "imbalance_comparison.csv", index=False)
    thr.to_csv(REPORTS_DIR / "imbalance_threshold_metrics.csv", index=False)

    # Кривая порога (валидация, LightGBM) — для графика и артефакта.
    y_val = y_train[val_idx]
    grid = np.unique(np.concatenate([np.linspace(0.0, 0.2, 401), np.linspace(0.2, 1.0, 321)]))
    precision, recall, f1 = prf_on_grid(y_val, base["lightgbm"]["val_proba"], grid)
    pd.DataFrame({"threshold": grid, "precision": precision, "recall": recall, "f1": f1}).to_csv(
        ARTIFACTS_DIR / "imbalance_threshold_curve.csv", index=False)

    plot_threshold_curve(y_val, base["lightgbm"]["val_proba"],
                         base["lightgbm"]["thresholds"],
                         FIG_DIR / "imbalance_threshold_curve.png")

    curves = [
        {"label": "LightGBM, baseline", "score": base["lightgbm"]["test_proba"],
         "threshold": BASE_THRESHOLD, "color": "#4c72b0", "ls": "-", "lw": 2.0},
        {"label": "LightGBM + веса классов",
         "score": cw["lightgbm_class_weight"]["test_proba"],
         "threshold": cw["lightgbm_class_weight"]["thresholds"][RULE_F1],
         "color": "#c44e52", "ls": "-"},
        {"label": "LightGBM + undersampling 0.2",
         "score": under["undersampling_0.2"]["test_proba"],
         "threshold": under["undersampling_0.2"]["thresholds"][RULE_F1],
         "color": "#dd8452", "ls": "-"},
        {"label": "LightGBM + undersampling 1.0",
         "score": under["undersampling_1.0"]["test_proba"],
         "threshold": under["undersampling_1.0"]["thresholds"][RULE_F1],
         "color": "#8172b3", "ls": "--"},
        {"label": "LightGBM + SMOTE 0.5", "score": smote["smote_0.5"]["test_proba"],
         "threshold": smote["smote_0.5"]["thresholds"][RULE_F1],
         "color": "#55a868", "ls": "-"},
        {"label": "LightGBM, подвыборка 90k без SMOTE",
         "score": smote["subsample_baseline"]["test_proba"],
         "threshold": smote["subsample_baseline"]["thresholds"][RULE_F1],
         "color": "#55a868", "ls": ":", "alpha": 0.85, "lw": 1.3},
        {"label": "kNN (k=3), baseline", "score": base["knn"]["test_proba"],
         "threshold": base["knn"]["thresholds"][RULE_F1], "color": "#937860", "ls": "-",
         "marker": "s"},
        {"label": "kNN (k=3) + undersampling 1:1",
         "score": under["knn_undersampling"]["scores"][KNN_K_BASE], "threshold": BASE_THRESHOLD,
         "color": "#8c564b", "ls": "--", "marker": "s"},
        {"label": "kNN (k=3) + SMOTE",
         "score": smote["knn_smote_0.5"]["scores"][KNN_K_BASE], "threshold": BASE_THRESHOLD,
         "color": "#bcbd22", "ls": "--", "marker": "s", "lw": 1.3},
    ]
    plot_pr_curves(y_test, curves, FIG_DIR / "imbalance_pr_curves.png")

    bar_entries = [
        ("baseline", "lightgbm", "LightGBM, baseline (порог 0.5)"),
        ("threshold_f1", "lightgbm", "LightGBM, порог max F1"),
        ("threshold_recall80", "lightgbm", "LightGBM, порог recall ≥ 0.80"),
        ("class_weight", "lightgbm", "LightGBM + веса классов (порог 0.5)"),
        ("class_weight_threshold_f1", "lightgbm", "LightGBM + веса классов, порог max F1"),
        ("undersampling_0.2", "lightgbm", "LightGBM + undersampling 0.2 (порог 0.5)"),
        ("undersampling_0.2_threshold_f1", "lightgbm",
         "LightGBM + undersampling 0.2, порог max F1"),
        ("undersampling_1.0_threshold_f1", "lightgbm",
         "LightGBM + undersampling 1.0, порог max F1"),
        ("smote_0.5_threshold_f1", "lightgbm", "LightGBM + SMOTE 0.5, порог max F1"),
        ("class_weight_logreg", "logreg", "LogReg balanced (порог 0.5)"),
        ("baseline", "knn", "kNN (k=3) baseline (порог 0.5)"),
        ("undersampling_1.0_knn_k3", "knn", "kNN (k=3) + undersampling 1:1 (порог 0.5)"),
        ("smote_0.5_knn_k3", "knn", "kNN (k=3) + SMOTE (порог 0.5)"),
    ]
    plot_metrics_bar(comp, bar_entries, FIG_DIR / "imbalance_metrics_bar.png")

    best = choose_recommendation(comp)
    timings["outputs"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start

    lgb0 = comp[(comp["approach"] == "baseline") & (comp["model"] == "lightgbm")].iloc[0]
    rec, rec80 = best["recommended"], best["recommended_recall_0.80"]
    why = (
        f"Подход выбран по F1 на 10% валидации train (валидация не участвовала в обучении "
        f"и не пересекается с test), поэтому метрики test — независимая оценка. "
        f"Лучший вариант: {rec['approach']} ({rec['model']}) с порогом {rec['threshold']:.4f}: "
        f"F1 на валидации {rec['val_f1']:.4f}, на test F1 {rec['f1']:.4f}, recall "
        f"{rec['recall']:.3f}, precision {rec['precision']:.3f}, PR-AUC {rec['pr_auc']:.4f} "
        f"против baseline F1 {lgb0['f1']:.4f}, recall {lgb0['recall']:.3f}, precision "
        f"{lgb0['precision']:.3f}, PR-AUC {lgb0['pr_auc']:.4f} при пороге 0.5. "
        f"Если стоимость пропуска (FN) существенно выше стоимости ложной тревоги, "
        f"рекомендуется {rec80['approach']} ({rec80['model']}) с порогом "
        f"{rec80['threshold']:.4f}: recall {rec80['recall']:.3f}, precision "
        f"{rec80['precision']:.3f}, F1 {rec80['f1']:.4f}, FP {int(rec80['fp'])}. "
        f"Веса классов и ресемплинг не превзошли baseline с подобранным порогом по F1/PR-AUC; "
        f"для kNN ресемплинг индекса (undersampling 1:1 / SMOTE) — единственный доступный "
        f"способ, он заметно улучшает kNN, но kNN всё равно уступает бустингам."
    )
    best_doc = {
        "primary_metric": "F1-мера на test при пороге, выбранном на 10% валидации train",
        "recommended": rec,
        "recommended_recall_0.80": rec80,
        "reference_test_f1_best": best["reference_test_f1_best"],
        "reference_test_pr_auc_best": best["reference_test_pr_auc_best"],
        "recommendation_rule": (
            "Кандидаты — все подходы с порогом, подобранным на 10% валидации train "
            "(max F1 и recall >= 0.80); выбирается максимальный F1 на валидации. "
            "reference_* — лучшие по test значения (приведены справочно, смещены, "
            "так как выбраны по test)."
        ),
        "why": why,
        "threshold_rules": {
            "fixed_0.5": "порог по умолчанию (шаги 9–10), не оптимален при дисбалансе 27.6:1",
            "max_f1_val": "порог, максимизирующий F1 на 10% валидации train",
            "recall80_val": "наибольший порог, при котором recall на валидации >= 0.80 "
                            "(максимум precision при заданной полноте)",
        },
        "settings": {
            "seed": SEED,
            "base_threshold": BASE_THRESHOLD,
            "recall_target": RECALL_TARGET,
            "knn_k_base": KNN_K_BASE,
            "knn_k_variants": list(KNN_K_VARIANTS),
            "lgb_params_base": {k: v for k, v in LGB_BASE_PARAMS.items() if k != "verbose"},
            "lgb_scale_pos_weight": cw["lightgbm_class_weight"]["scale_pos_weight"],
            "undersampling_strategies": list(UNDER_STRATEGIES),
            "smote": {
                "sampling_strategy": SMOTE_STRATEGY,
                "k_neighbors": SMOTE_K_NEIGHBORS,
                "legit_subsample_rows": SMOTE_LEGIT_ROWS,
                "n_smote_rows": smote["meta"]["n_smote_rows"],
                "n_synthetic_fraud": smote["meta"]["n_synthetic_fraud"],
                "space": "knn_scaled (295 признаков), только 90% fit-часть train",
            },
            "feature_spaces": {"tree": len(data["tree_features"]),
                               "knn_scaled": len(data["knn_features"]),
                               "knn_pca": PCA_COMPONENTS},
        },
        "data": info,
        "timings_sec": {"load_data": round(timings["load_data"], 1),
                        "threshold": round(timings["threshold"], 1),
                        "class_weight": round(timings["class_weight"], 1),
                        "undersampling": round(timings["undersampling"], 1),
                        "smote": round(timings["smote"], 1),
                        "outputs": round(timings["outputs"], 1),
                        "total": round(timings["total"], 1)},
        "hardware": {
            "gpu": "GPU 0 (RTX 3060 12 ГБ), CUDA_VISIBLE_DEVICES=0 — все обучения LightGBM",
            "cpu": "8 потоков (OMP_NUM_THREADS=8): FAISS, LogisticRegression, PCA, SMOTE, графики",
        },
        "notes": [
            "test не использовался для подбора порогов, весов классов и ресемплинга — "
            "только для финальной оценки.",
            "Бустинги шага 10 загружены из artifacts/ и предсказали вероятности на 10% "
            "валидации; обучение не повторялось.",
            "Веса классов и ресемплинг применялись только к 90% fit-части train; "
            "валидация для early stopping и подбора порога — исходная несбалансированная.",
            "SMOTE применялся к подвыборке 90% fit-части (не ко всему train) в пространстве "
            "knn_scaled; контрольный вариант subsample_baseline обучен на той же подвыборке "
            "без SMOTE.",
            "kNN на ресемплированных подвыборках оценён при пороге 0.5 (подбор порога по "
            "валидации был бы утечкой: валидационные строки входили бы в индекс соседей).",
        ],
    }
    (REPORTS_DIR / "imbalance_best.json").write_text(
        json.dumps(best_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = build_summary_md(comp, thr, info, cw, under, smote, timings, best)
    (REPORTS_DIR / "imbalance_summary.md").write_text(summary, encoding="utf-8")

    # ------------------------------------------------------------ итог ---
    print("=" * 78)
    print(f"Готово за {timings['total']:.1f} с.")
    print(f"  рекомендовано: {rec['approach']} ({rec['model']}), порог {rec['threshold']:.4f} → "
          f"F1 {rec['f1']:.4f}, recall {rec['recall']:.4f}, precision {rec['precision']:.4f}, "
          f"PR-AUC {rec['pr_auc']:.4f}")
    print(f"  recall≥0.80:  {rec80['approach']} ({rec80['model']}), порог "
          f"{rec80['threshold']:.4f} → F1 {rec80['f1']:.4f}, recall {rec80['recall']:.4f}, "
          f"precision {rec80['precision']:.4f}, PR-AUC {rec80['pr_auc']:.4f}")
    print(f"  baseline:     LightGBM @0.5 → F1 {lgb0['f1']:.4f}, recall {lgb0['recall']:.4f}, "
          f"precision {lgb0['precision']:.4f}, PR-AUC {lgb0['pr_auc']:.4f}")
    print(f"  строк в imbalance_comparison.csv: {len(comp)}, "
          f"в imbalance_threshold_metrics.csv: {len(thr)}")
    print("Артефакты: reports/imbalance_comparison.csv, reports/imbalance_threshold_metrics.csv, "
          "reports/imbalance_best.json, reports/imbalance_summary.md, "
          "reports/figures/imbalance_*.png, artifacts/imbalance_*")


if __name__ == "__main__":
    main()
