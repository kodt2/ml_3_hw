"""Шаги 1–2: чтение данных, объединение transaction+identity, train/test split.

Запуск: .venv/bin/python scripts/01_load_split.py
Артефакты:
- data/processed/train.parquet, data/processed/test.parquet, split_meta.json
- reports/column_summary.csv — сводка по колонкам (тип, пропуски, уникальность)
- reports/01_data_summary.txt — текстовый отчёт по шагам 1–2
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    CATEGORICAL_COLS,
    ID_COL,
    RAW_DIR,
    REPORTS_DIR,
    TARGET,
    describe_columns,
    load_merged_train,
    save_splits,
    split_train_test,
)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 78)
    log("ШАГ 1. Чтение и объединение данных")
    log("=" * 78)

    tx = pd.read_csv(RAW_DIR / "train_transaction.csv", low_memory=False)
    identity = pd.read_csv(RAW_DIR / "train_identity.csv", low_memory=False)
    log(f"train_transaction.csv: {tx.shape[0]} строк × {tx.shape[1]} колонок, "
        f"память {tx.memory_usage(deep=True).sum() / 1e6:.1f} МБ")
    log(f"train_identity.csv:    {identity.shape[0]} строк × {identity.shape[1]} колонок, "
        f"память {identity.memory_usage(deep=True).sum() / 1e6:.1f} МБ")
    log(f"Доля транзакций с записью в identity: "
        f"{tx[ID_COL].isin(identity[ID_COL]).mean():.3%}")
    del tx, identity
    gc.collect()

    df = load_merged_train()
    log(f"Объединённая таблица (left join): {df.shape[0]} строк × {df.shape[1]} колонок, "
        f"память {df.memory_usage(deep=True).sum() / 1e6:.1f} МБ")
    log(f"Пропусков в isFraud: {df[TARGET].isna().sum()}; "
        f"дубликатов TransactionID: {df[ID_COL].duplicated().sum()}")

    # Группы колонок
    obj_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in (ID_COL, TARGET)]
    log(f"\nЧисловых признаков: {len(num_cols)}; строковых (object/string): {len(obj_cols)}")
    log(f"Строковые колонки ({len(obj_cols)}): {obj_cols}")
    log(f"Семантически категориальные (включая числовые коды): {len(CATEGORICAL_COLS)}")

    # Целевая переменная
    vc = df[TARGET].value_counts().sort_index()
    log("\nРаспределение целевой переменной isFraud:")
    for cls, cnt in vc.items():
        log(f"  класс {cls}: {cnt} ({cnt / len(df):.4%})")
    log(f"  дисбаланс (0/1): {vc[0] / vc[1]:.1f} : 1")

    # Первые строки (ключевые колонки)
    key_cols = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
                "card4", "card6", "P_emaildomain", "C1", "D1", "V1", "has_identity"]
    log("\nПервые 3 строки (ключевые колонки):")
    log(df[key_cols].head(3).to_string(index=False))

    # Сводка по колонкам
    col_summary = describe_columns(df)
    col_summary.to_csv(REPORTS_DIR / "column_summary.csv", index=False)
    n_fully_missing = int((col_summary["missing_share"] == 1.0).sum())
    log(f"\nКолонок с 100% пропусков: {n_fully_missing}")
    log("Топ-15 колонок по доле пропусков:")
    log(col_summary.sort_values("missing_share", ascending=False)
        .head(15)[["column", "dtype", "n_unique", "missing_share"]]
        .to_string(index=False))

    # --- Шаг 2. Разбиение ---
    log("\n" + "=" * 78)
    log("ШАГ 2. Стратифицированное разбиение train/test (80/20, seed=42)")
    log("=" * 78)
    train_df, test_df = split_train_test(df)
    del df
    gc.collect()

    meta = save_splits(train_df, test_df)
    log(f"train: {meta['n_train']} строк, fraud rate = {meta['train_fraud_rate']:.4%} "
        f"({meta['n_train_fraud']} fraud)")
    log(f"test:  {meta['n_test']} строк, fraud rate = {meta['test_fraud_rate']:.4%} "
        f"({meta['n_test_fraud']} fraud)")
    log(f"Признаков (без TransactionID и isFraud): {meta['n_features_total']}")
    log(f"Память train: {train_df.memory_usage(deep=True).sum() / 1e6:.1f} МБ; "
        f"test: {test_df.memory_usage(deep=True).sum() / 1e6:.1f} МБ")
    log(f"Сплиты сохранены: data/processed/train.parquet, test.parquet, split_meta.json")
    log("\nОбоснование: стратификация сохраняет долю мошенничеств ~3.5% в обеих "
        "выборках; фиксированный seed=42 делает сплит воспроизводимым и единым для "
        "всех последующих шагов. В реальной задаче сплит следовало бы делать по "
        "времени (TransactionDT), т.к. мошенники адаптируются; для учебного "
        "сравнения моделей используется случайный стратифицированный сплит.")

    (REPORTS_DIR / "01_data_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nСохранено: {REPORTS_DIR / '01_data_summary.txt'}")


if __name__ == "__main__":
    main()
