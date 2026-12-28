"""Шаги 4–7: выбросы, пропуски, категориальные признаки, нормализация.

Запуск: .venv/bin/python scripts/03_preprocess.py
Артефакты:
- data/processed/tree_train.parquet, tree_test.parquet
- data/processed/knn_scaled_{train,test}.npy, knn_pca_{train,test}.npy
- data/processed/y_{train,test}.npy, feature_meta.json
- reports/preproc_outliers.csv, reports/preproc_missing_after.csv,
  reports/03_preprocess_summary.txt
- reports/figures/preproc_amount_transform.png, preproc_pca_variance.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import PROCESSED_DIR, REPORTS_DIR, TARGET, load_splits  # noqa: E402
from src.preprocessing import (  # noqa: E402
    CLIP_VALUE,
    KNN_INDICATOR_MAX_MISSING,
    MISSING_DROP_THRESHOLD,
    PCA_COMPONENTS,
    FraudPreprocessor,
    add_engineered_features,
    iqr_outlier_stats,
    save_preprocessed,
)

FIG_DIR = REPORTS_DIR / "figures"


def main() -> None:
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    train_df, test_df = load_splits()
    y_train = train_df[TARGET].to_numpy()
    log(f"Загружены сплиты: train {train_df.shape}, test {test_df.shape}")

    # ------------------------------------------------------------------ Шаг 4
    log("\n" + "=" * 78)
    log("ШАГ 4. Выбросы")
    log("=" * 78)
    key_num = ["TransactionAmt", "D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15",
               "dist1", "id_01"] + [f"C{i}" for i in range(1, 15)]
    v_cols = [c for c in train_df.columns if c.startswith("V")]
    v_corr = train_df[v_cols].corrwith(train_df[TARGET]).abs().sort_values(ascending=False)
    v_top20 = v_corr.head(20).index.tolist()
    outlier_df = iqr_outlier_stats(train_df, key_num + v_top20, y_train)
    outlier_df.to_csv(REPORTS_DIR / "preproc_outliers.csv", index=False)

    amt_stats = outlier_df.set_index("column").loc["TransactionAmt"]
    log(f"IQR-правило (Q1-1.5*IQR, Q3+1.5*IQR) по {len(outlier_df)} ключевым признакам.")
    log(f"TransactionAmt: границы [{amt_stats['lower_bound']:.2f}; "
        f"{amt_stats['upper_bound']:.2f}], выбросов {amt_stats['outlier_share']:.2%} "
        f"({int(amt_stats['n_outliers'])} строк), max={amt_stats['max']:.2f}")
    log(f"  доля fraud среди выбросов TransactionAmt: {amt_stats['fraud_rate_outliers']:.2%} "
        f"против {amt_stats['fraud_rate_normal']:.2%} среди остальных "
        f"(отношение {amt_stats['fraud_rate_outliers'] / amt_stats['fraud_rate_normal']:.2f}x)")
    top_out = outlier_df.sort_values("outlier_share", ascending=False).head(8)
    log("Топ признаков по доле выбросов:")
    log(top_out[["column", "outlier_share", "fraud_rate_outliers",
                 "fraud_rate_normal"]].to_string(index=False))

    # Сравнение распределения суммы до/после log1p
    amt = train_df["TransactionAmt"].to_numpy(dtype=np.float64)
    log_amt = np.log1p(amt)
    skew_before = float(pd.Series(amt).skew())
    skew_after = float(pd.Series(log_amt).skew())
    log(f"\nСкошенность TransactionAmt: skew={skew_before:.2f} -> после log1p skew={skew_after:.2f}; "
        f"mean={amt.mean():.1f} vs median={np.median(amt):.1f} "
        f"(среднее в {amt.mean() / np.median(amt):.1f} раза больше медианы).")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(amt, bins=100, color="#4c72b0")
    axes[0].set_title("TransactionAmt до преобразования")
    axes[0].set_xlabel("Сумма транзакции, USD")
    axes[0].set_ylabel("Число транзакций")
    axes[1].hist(log_amt, bins=100, color="#55a868")
    axes[1].set_title("log1p(TransactionAmt) после преобразования")
    axes[1].set_xlabel("log1p(сумма транзакции)")
    axes[1].set_ylabel("Число транзакций")
    fig.suptitle("Шаг 4: логарифмирование суммы снижает скошенность")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "preproc_amount_transform.png", dpi=130)
    plt.close(fig)

    log("Решение: строки-выбросы НЕ удаляем — аномальные суммы являются реальными "
        "событиями и несут сигнал мошенничества (доля fraud среди выбросов заметно "
        "отличается от средней). Вместо удаления: (1) log1p(TransactionAmt) и "
        "signed log1p для скошенных признаков, (2) RobustScaler (медиана/IQR) и "
        f"клиппинг в [-{CLIP_VALUE}, {CLIP_VALUE}] для kNN-набора.")

    # --------------------------------------------------------------- Шаги 5–7
    log("\n" + "=" * 78)
    log("ШАГИ 5–7. Пропуски, категориальные признаки, нормализация")
    log("=" * 78)

    res = save_preprocessed(train_df, test_df, PROCESSED_DIR)
    meta = res["meta"]
    tree_train, tree_test = res["tree_train"], res["tree_test"]
    prep: FraudPreprocessor = res["preprocessor"]

    # --- пропуски ---
    all_cols = [c for c in train_df.columns if c not in ("TransactionID", TARGET)]
    miss_before = train_df[all_cols].isna().mean()
    miss_after_tree = tree_train.drop(columns=[TARGET]).isna().mean()
    miss_after_knn = pd.Series(
        np.isnan(res["knn_scaled_train"]).mean(axis=0), index=meta["knn_features"]
    )
    missing_after = pd.DataFrame({
        "column": list(all_cols) + list(miss_after_tree.index),
        "stage": ["before"] * len(all_cols) + ["tree_after"] * len(miss_after_tree),
        "missing_share": list(miss_before.values) + list(miss_after_tree.values),
    })
    missing_after.to_csv(REPORTS_DIR / "preproc_missing_after.csv", index=False)

    n_drop = meta["n_dropped_missing"]
    log(f"Удалено колонок с долей пропусков > {MISSING_DROP_THRESHOLD:.0%}: {n_drop}")
    log(f"  {meta['dropped_missing']}")
    log(f"Удалено константных колонок: {len(meta['dropped_constant'])}")
    log(f"Всего колонок с пропусками в train: {(miss_before > 0).sum()} из {len(all_cols)} "
        f"({(miss_before > 0).mean():.1%}); средняя доля пропусков {miss_before.mean():.1%}")
    log(f"Пропусков в tree-матрице после обработки: {int(tree_train.isna().sum().sum())} "
        f"(в test: {int(tree_test.isna().sum().sum())})")
    log(f"NaN/inf в kNN-матрице: {int(np.isnan(res['knn_scaled_train']).sum())} / "
        f"{int(np.isinf(res['knn_scaled_train']).sum())}")

    log(f"\nСтратегия пропусков:")
    log(f"  - удалены колонки с >{MISSING_DROP_THRESHOLD:.0%} пропусков ({n_drop} шт.: "
        "в основном id_21–id_27, D6–D8/D12–D14, dist2, V140–V166, V322–V339);")
    log(f"  - числовые: медиана (fit на train) + бинарный индикатор пропуска для "
        f"колонок с долей пропусков >= 1% (tree: {len(meta['tree_indicator_cols'])} индикаторов);")
    log(f"  - для kNN: индикаторы только для «умеренных» пропусков 1–{KNN_INDICATOR_MAX_MISSING:.0%} "
        f"({len(meta['knn_indicator_cols'])} шт.), т.к. пропуски >70% означают отсутствие "
        "записи в identity и полностью покрываются признаком has_identity;")
    log("  - категориальные: пропуск — отдельная категория (-1 / one-hot __missing / "
        "частота пропуска в frequency-кодировании).")

    # --- категориальные ---
    log(f"\nКатегориальные признаки:")
    log(f"  строковых колонок (label-encoding, категория пропуска = -1): "
        f"{len(meta['label_encoded_cols'])}")
    log(f"  кардинальность: {meta['label_cardinality']}")
    log(f"  frequency-кодирование: {len(meta['freq_cols'])} категориальных колонок; "
        f"в tree-наборе только высококардинальные (>30 уникальных): {meta['tree_freq_cols']}")
    log(f"  one-hot для kNN (низкая кардинальность <=10): {meta['knn_onehot_cols']}")

    # --- нормализация и размерности ---
    log(f"\nНормализация и снижение размерности:")
    log(f"  tree-набор: {meta['n_tree_features']} признаков (масштабирование не нужно — "
        "деревья инвариантны к масштабу);")
    log(f"  kNN-набор: {meta['n_knn_features']} признаков -> signed log1p для "
        f"{len(meta['knn_skewed_cols'])} скошенных (|skew|>{meta.get('skew_threshold', 2.0)}) -> "
        f"RobustScaler (fit на train) -> клиппинг [-{CLIP_VALUE}, {CLIP_VALUE}] -> "
        f"PCA: {meta['pca_components']} компонент, объяснено "
        f"{meta['pca_cumulative_variance']:.1%} дисперсии.")
    log(f"  топ-{len(meta['v_top'])} V-признаков для kNN по |corr| с таргетом: {meta['v_top'][:10]} ...")
    log(f"  форма tree_train: {tree_train.shape}, tree_test: {tree_test.shape}; "
        f"knn_pca_train: {res['knn_pca_train'].shape}, knn_pca_test: {res['knn_pca_test'].shape}")

    # --- график дисперсии PCA ---
    evr = np.array(meta["pca_explained_variance_ratio"])
    cum = np.cumsum(evr)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(np.arange(1, len(evr) + 1), evr, color="#4c72b0", label="Доля дисперсии компоненты")
    ax.plot(np.arange(1, len(evr) + 1), cum, color="#c44e52", marker="o", markersize=3,
            label="Накопленная доля")
    ax.axhline(0.9, color="gray", linestyle="--", linewidth=1, label="Уровень 90%")
    ax.set_xlabel("Номер главной компоненты")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax.set_title("PCA для kNN-набора: объяснённая дисперсия")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "preproc_pca_variance.png", dpi=130)
    plt.close(fig)

    log(f"\nГотово за {time.time() - t0:.1f} с. Артефакты в data/processed/ и reports/.")
    (REPORTS_DIR / "03_preprocess_summary.txt").write_text("\n".join(lines) + "\n",
                                                           encoding="utf-8")
    print(f"\nСохранено: {REPORTS_DIR / '03_preprocess_summary.txt'}")


if __name__ == "__main__":
    main()
