"""Загрузка и подготовка сырых данных IEEE-CIS Fraud Detection.

Модуль отвечает за шаги 1–2 плана:
- чтение `train_transaction.csv` и `train_identity.csv` с экономией памяти;
- объединение (left join по `TransactionID`);
- единый стратифицированный train/test split (seed=42) с сохранением в
  `data/processed/`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Пути проекта (относительно корня репозитория)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TEST_SIZE = 0.2
TARGET = "isFraud"
ID_COL = "TransactionID"

# Категориальные (по смыслу) признаки. Часть из них хранится в CSV как числа
# (card1–card3, card5, addr1, addr2, id_*), но по смыслу это коды категорий.
CATEGORICAL_COLS = [
    "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
    *[f"id_{i:02d}" for i in range(12, 39)],
]

# Служебные колонки, которые не являются признаками
SERVICE_COLS = [ID_COL, TARGET]


def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Понижает разрядность числовых колонок (float64 -> float32, int64 -> int32/int8).

    Экономит память без потери информации: все значения датасета укладываются
    в float32/int32. Целевая переменная кодируется int8.
    """
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_float_dtype(dtype):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype):
            if col == TARGET:
                df[col] = df[col].astype(np.int8)
            elif col == ID_COL:
                df[col] = df[col].astype(np.int64)
            else:
                df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def load_merged_train(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Читает train_transaction + train_identity и объединяет их left join по TransactionID."""
    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"

    tx = pd.read_csv(tx_path, low_memory=False)
    tx = downcast_numeric(tx)
    gc.collect()

    identity = pd.read_csv(id_path, low_memory=False)
    identity = downcast_numeric(identity)
    gc.collect()

    df = tx.merge(identity, on=ID_COL, how="left", validate="one_to_one")
    del tx, identity
    gc.collect()

    # Признак наличия записи в identity (пропуски в identity не случайны:
    # запись отсутствует у ~76% транзакций и сама по себе информативна)
    df["has_identity"] = df["DeviceType"].notna().astype(np.int8)
    return df


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение на train/test по isFraud."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Сохраняет сплиты в parquet и метаданные в JSON."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.parquet"
    test_path = processed_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    meta = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features_total": int(train_df.shape[1] - len(SERVICE_COLS)),
        "train_fraud_rate": float(train_df[TARGET].mean()),
        "test_fraud_rate": float(test_df[TARGET].mean()),
        "n_train_fraud": int(train_df[TARGET].sum()),
        "n_test_fraud": int(test_df[TARGET].sum()),
        "train_parquet": str(train_path.relative_to(ROOT)),
        "test_parquet": str(test_path.relative_to(ROOT)),
    }
    with open(processed_dir / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_splits(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загружает сохранённые train/test сплиты."""
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    return train_df, test_df


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица по колонкам: тип, доля пропусков, число уникальных."""
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_unique": int(s.nunique(dropna=True)),
                "missing_share": float(s.isna().mean()),
                "n_missing": int(s.isna().sum()),
                "is_semantic_categorical": col in CATEGORICAL_COLS,
            }
        )
    return pd.DataFrame(rows)
