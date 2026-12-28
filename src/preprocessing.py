"""Препроцессинг IEEE-CIS Fraud Detection (шаги 4–7 плана).

Все параметры (медианы импутации, словари кодирования, частоты категорий,
список V-признаков, PCA, scaler) вычисляются ТОЛЬКО на train и применяются к
test — утечки данных нет.

Готовятся два набора признаков:
1. `tree` — для древовидных моделей (LightGBM / XGBoost / CatBoost / RF):
   все числовые признаки + label-encoding строковых категорий + frequency
   encoding высококардинальных категорий + индикаторы пропусков + engineered
   признаки; пропуски заполнены медианой (плюс индикатор).
2. `knn` — для kNN и линейных моделей: компактный числовой набор
   (log-сумма, календарные признаки, C*/D*/id_*, топ-V по связи с таргетом,
   frequency/one-hot кодирование категорий, индикаторы пропусков), затем
   signed log1p для скошенных признаков, RobustScaler и PCA (50 компонент).

Решения по выбросам: строки не удаляются (мошенничество часто связано с
аномальными суммами), TransactionAmt логарифмируется, для kNN после
масштабирования значения клиппируются в [-10, 10], чтобы один признак не
доминировал в евклидовом расстоянии.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

from src.data import CATEGORICAL_COLS, ID_COL, SEED, TARGET

# --- Константы препроцессинга ---
MISSING_DROP_THRESHOLD = 0.85   # колонки с долей пропусков выше — удаляем
INDICATOR_MIN_MISSING = 0.01    # индикатор пропуска добавляем при доле >= 1%
KNN_INDICATOR_MAX_MISSING = 0.70  # для kNN: пропуски >70% объясняются отсутствием identity
V_TOP_N = 30                    # число V-признаков для kNN (топ по |corr| с таргетом)
SKEW_THRESHOLD = 2.0            # порог |skew| для signed log1p (kNN)
PCA_COMPONENTS = 50
CLIP_VALUE = 10.0               # клиппинг после RobustScaler для kNN
HIGH_CARDINALITY_MIN = 30       # порог уникальности для freq-кодирования в tree-наборе
LOW_CARDINALITY_MAX = 10        # порог для one-hot в kNN-наборе
FREQ_SCALE_LOG = True           # log1p(count) для frequency-признаков в kNN

# Числовые коды категорий (по смыслу категориальные, но хранятся числами)
NUM_CODED_CAT_COLS = [
    "card1", "card2", "card3", "card5", "addr1", "addr2",
    "id_13", "id_14", "id_17", "id_19", "id_20", "id_32",
]

ENGINEERED_NUMERIC = ["log_amt", "amt_decimal", "hour", "dow", "day"]
KNN_ENGINEERED_NUMERIC = ENGINEERED_NUMERIC + ["D1_minus_D2", "has_identity"]


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Логарифмирование с сохранением знака: sign(x) * log1p(|x|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет engineered признаки (не зависят от обучающей выборки)."""
    out = df.copy()
    amt = out["TransactionAmt"].astype(np.float32)
    out["log_amt"] = np.log1p(amt).astype(np.float32)
    out["amt_decimal"] = (amt - np.floor(amt)).astype(np.float32)
    dt = out["TransactionDT"].astype(np.float64)
    out["hour"] = ((dt // 3600) % 24).astype(np.float32)
    out["dow"] = ((dt // 86400) % 7).astype(np.float32)
    out["day"] = (dt // 86400).astype(np.float32)
    out["D1_minus_D2"] = (out["D1"] - out["D2"]).astype(np.float32)
    return out


class FraudPreprocessor:
    """Препроцессор, обучаемый только на train-выборке."""

    def __init__(
        self,
        missing_drop_threshold: float = MISSING_DROP_THRESHOLD,
        indicator_min_missing: float = INDICATOR_MIN_MISSING,
        v_top_n: int = V_TOP_N,
        pca_components: int = PCA_COMPONENTS,
        clip_value: float = CLIP_VALUE,
    ) -> None:
        self.missing_drop_threshold = missing_drop_threshold
        self.indicator_min_missing = indicator_min_missing
        self.v_top_n = v_top_n
        self.pca_components = pca_components
        self.clip_value = clip_value
        self.plan_: dict = {}
        self.scaler_: RobustScaler | None = None
        self.pca_: PCA | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, train_df: pd.DataFrame) -> "FraudPreprocessor":
        """Определяет все параметры препроцессинга по train_df."""
        y = train_df[TARGET].to_numpy()
        all_cols = [c for c in train_df.columns if c not in (ID_COL, TARGET)]
        miss = train_df[all_cols].isna().mean()
        nunique = train_df[all_cols].nunique(dropna=True)
        is_num = train_df[all_cols].dtypes.map(pd.api.types.is_numeric_dtype)

        dropped_missing = sorted(miss[miss > self.missing_drop_threshold].index.tolist())
        rest = [c for c in all_cols if c not in dropped_missing]
        dropped_constant = sorted([c for c in rest if nunique[c] <= 1])
        kept = [c for c in rest if c not in dropped_constant]

        # has_identity — отдельный engineered-признак, не дублируем его в num_cols
        num_cols = [c for c in kept if is_num[c] and c != "has_identity"]
        str_cols = [c for c in kept if not is_num[c]]

        # --- label-encoding строковых категорий (категории фиксируем по train) ---
        label_maps: dict[str, dict] = {}
        for col in str_cols:
            vals = sorted(train_df[col].dropna().astype(str).unique().tolist())
            label_maps[col] = {v: i for i, v in enumerate(vals)}

        # --- frequency encoding: все категориальные колонки из kept ---
        freq_cols = [c for c in CATEGORICAL_COLS if c in kept]
        freq_maps: dict[str, dict] = {}
        for col in freq_cols:
            vc = train_df[col].value_counts(normalize=True, dropna=False)
            mapping: dict = {}
            for k, v in vc.items():
                # NaN не может быть надёжным ключом словаря — храним под явным именем
                mapping["__missing__" if pd.isna(k) else k] = float(v)
            freq_maps[col] = mapping
        n_train = len(train_df)

        # --- медианы импутации (только train) ---
        medians: dict[str, float] = {}
        for col in num_cols:
            medians[col] = float(train_df[col].median())
        # медианы engineered признаков считаем по уже вычисленным значениям
        eng = add_engineered_features(train_df[["TransactionAmt", "TransactionDT", "D1", "D2"]])
        for col in ENGINEERED_NUMERIC + ["D1_minus_D2"]:
            medians[col] = float(eng[col].median())

        # --- индикаторы пропусков для tree-набора ---
        tree_indicator_cols = sorted(
            [c for c in kept if miss[c] >= self.indicator_min_missing]
        )
        # для kNN: индикаторы только для «умеренных» пропусков (1–70%)
        knn_indicator_cols = sorted(
            [c for c in kept
             if self.indicator_min_missing <= miss[c] <= KNN_INDICATOR_MAX_MISSING]
        )

        # --- топ V-признаков для kNN по point-biserial корреляции с таргетом ---
        v_cols = [c for c in num_cols if c.startswith("V")]
        corr = train_df[v_cols].corrwith(pd.Series(y, index=train_df.index))
        v_top = corr.abs().sort_values(ascending=False).head(self.v_top_n).index.tolist()

        # --- списки признаков kNN ---
        c_cols = [c for c in num_cols if c.startswith("C")]
        d_cols = [c for c in num_cols if c.startswith("D") and c != "D1_minus_D2"]
        id_num_cols = [c for c in num_cols if c.startswith("id_")]
        knn_numeric_cols = (
            ["log_amt", "amt_decimal", "hour", "dow", "day", "D1_minus_D2", "has_identity"]
            + c_cols + d_cols + [c for c in ("dist1",) if c in num_cols]
            + id_num_cols + v_top
        )
        # one-hot для низкокардинальных строковых категорий
        onehot_cols = [c for c in str_cols if nunique[c] <= LOW_CARDINALITY_MAX]
        # freq для всех категориальных (строковых + числовых кодов)
        knn_freq_cols = freq_cols

        self.plan_ = {
            "n_train": n_train,
            "all_cols": all_cols,
            "dropped_missing": dropped_missing,
            "dropped_constant": dropped_constant,
            "kept_cols": kept,
            "num_cols": num_cols,
            "str_cols": str_cols,
            "label_maps": label_maps,
            "freq_cols": freq_cols,
            "freq_maps": freq_maps,
            "medians": medians,
            "tree_indicator_cols": tree_indicator_cols,
            "knn_indicator_cols": knn_indicator_cols,
            "v_top": v_top,
            "v_corr_with_target": {c: float(corr[c]) for c in v_top},
            "knn_numeric_cols": knn_numeric_cols,
            "onehot_cols": onehot_cols,
            "knn_freq_cols": knn_freq_cols,
            "tree_freq_cols": [c for c in freq_cols if nunique[c] > HIGH_CARDINALITY_MIN],
            "missing_share_train": {c: float(miss[c]) for c in all_cols},
        }
        return self

    # ------------------------------------------------------------- transform
    def _encode_categoricals(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Возвращает (label-коды строковых категорий, frequency-признаки)."""
        plan = self.plan_
        label_data = {}
        for col in plan["str_cols"]:
            mapping = plan["label_maps"][col]
            codes = df[col].astype("object").map(mapping).fillna(-1).astype(np.int16)
            label_data[col] = codes
        label_df = pd.DataFrame(label_data, index=df.index)

        freq_data = {}
        for col in plan["freq_cols"]:
            mapping = plan["freq_maps"][col]
            values = df[col]
            # NaN кодируем отдельной частотой (если она есть в train), unseen -> 0
            mapped = values.map(mapping)
            if values.isna().any():
                nan_share = mapping.get("__missing__", 0.0)
                mapped = mapped.where(values.notna(), nan_share)
            freq_data[f"{col}__freq"] = mapped.fillna(0.0).astype(np.float32)
        freq_df = pd.DataFrame(freq_data, index=df.index)
        return label_df, freq_df

    def transform_tree(self, df: pd.DataFrame) -> pd.DataFrame:
        """Строит матрицу признаков для древовидных моделей."""
        plan = self.plan_
        parts: list[pd.DataFrame] = []

        # числовые признаки (медиана + индикатор пропуска)
        ind = pd.DataFrame(
            {f"{col}__isna": df[col].isna().astype(np.int8)
             for col in plan["tree_indicator_cols"]},
            index=df.index,
        )
        num = df[plan["num_cols"]].astype(np.float32)
        num = num.fillna(pd.Series({c: plan["medians"][c] for c in num.columns}))
        parts.extend([ind, num])

        # engineered
        eng = add_engineered_features(df[["TransactionAmt", "TransactionDT", "D1", "D2"]])
        eng = eng[ENGINEERED_NUMERIC + ["D1_minus_D2"]].astype(np.float32)
        eng = eng.fillna(pd.Series({k: plan["medians"][k] for k in eng.columns}))
        parts.append(eng)

        # has_identity (int8)
        parts.append(df[["has_identity"]].astype(np.int8))

        # label-encoding строковых категорий
        label_df, freq_df = self._encode_categoricals(df)
        parts.append(label_df)

        # frequency encoding только для высококардинальных категорий
        tree_freq = [f"{c}__freq" for c in plan["tree_freq_cols"]]
        if tree_freq:
            parts.append(freq_df[tree_freq])

        return pd.concat(parts, axis=1)

    def build_knn_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        """Сырая (до масштабирования) матрица признаков для kNN/линейных моделей."""
        plan = self.plan_
        eng = add_engineered_features(df[["TransactionAmt", "TransactionDT", "D1", "D2"]])
        parts: list[pd.DataFrame] = []

        # engineered + has_identity
        base_eng = eng[["log_amt", "amt_decimal", "hour", "dow", "day", "D1_minus_D2"]].astype(np.float32)
        base_eng["has_identity"] = df["has_identity"].astype(np.float32)
        parts.append(base_eng)

        # числовые признаки kNN-набора
        numeric_cols = [c for c in plan["knn_numeric_cols"]
                        if c not in ("log_amt", "amt_decimal", "hour", "dow", "day",
                                     "D1_minus_D2", "has_identity")]
        num = df[numeric_cols].astype(np.float32)
        for col in plan["knn_indicator_cols"]:
            if col in numeric_cols:
                parts.append(pd.DataFrame({f"{col}__isna": df[col].isna().astype(np.float32)},
                                          index=df.index))
        parts.append(num)
        # индикаторы для не-числовых колонок из knn_indicator_cols
        other_ind = [c for c in plan["knn_indicator_cols"] if c not in numeric_cols]
        if other_ind:
            ind_df = pd.DataFrame(
                {f"{c}__isna": df[c].isna().astype(np.float32) for c in other_ind},
                index=df.index,
            )
            parts.append(ind_df)

        # frequency encoding (log1p(count) для сжатия хвоста)
        _, freq_df = self._encode_categoricals(df)
        freq_share = freq_df[[f"{c}__freq" for c in plan["knn_freq_cols"]]]
        freq_counts = freq_share.to_numpy(dtype=np.float32) * plan["n_train"]
        freq_log = pd.DataFrame(
            np.log1p(freq_counts).astype(np.float32),
            columns=[f"{c}__logfreq" for c in plan["knn_freq_cols"]],
            index=df.index,
        )
        parts.append(freq_log)

        # one-hot для низкокардинальных строковых категорий
        for col in plan["onehot_cols"]:
            values = df[col].astype("object")
            cats = sorted(plan["label_maps"][col].keys())
            for cat in cats:
                parts.append(
                    pd.DataFrame({f"{col}__{cat}": (values == cat).astype(np.float32)},
                                 index=df.index)
                )
            parts.append(pd.DataFrame({f"{col}__missing": values.isna().astype(np.float32)},
                                      index=df.index))

        raw = pd.concat(parts, axis=1)
        # убираем дублирующиеся имена колонок (если один и тот же индикатор добавлен дважды)
        raw = raw.loc[:, ~raw.columns.duplicated()]
        return raw

    def fit_knn_transformers(self, train_df: pd.DataFrame) -> None:
        """Обучает импутацию, signed log1p-список, RobustScaler и PCA на train."""
        plan = self.plan_
        raw = self.build_knn_raw(train_df)

        # 1) медианы импутации
        knn_medians = raw.median(numeric_only=True).astype(np.float64)
        self.plan_["knn_medians"] = {k: float(v) for k, v in knn_medians.items()}
        filled = raw.fillna(knn_medians)

        # 2) список скошенных признаков (|skew| > 2 и не бинарный)
        skew = filled.skew(numeric_only=True)
        nunique = filled.nunique()
        skewed_cols = sorted([
            c for c in filled.columns
            if abs(skew[c]) > SKEW_THRESHOLD and nunique[c] > 2
        ])
        self.plan_["knn_skewed_cols"] = skewed_cols
        self.plan_["knn_feature_names"] = list(filled.columns)

        arr = filled.to_numpy(dtype=np.float32, copy=True)
        skew_idx = [filled.columns.get_loc(c) for c in skewed_cols]
        arr[:, skew_idx] = signed_log1p(arr[:, skew_idx])

        # 3) RobustScaler (устойчив к выбросам: медиана и межквартильный размах)
        self.scaler_ = RobustScaler()
        scaled = self.scaler_.fit_transform(arr).astype(np.float32)
        np.clip(scaled, -self.clip_value, self.clip_value, out=scaled)

        # 4) PCA
        n_comp = min(self.pca_components, scaled.shape[1])
        self.pca_ = PCA(n_components=n_comp, svd_solver="randomized", random_state=SEED)
        self.pca_.fit(scaled)
        self.plan_["pca_explained_variance_ratio"] = [
            float(v) for v in self.pca_.explained_variance_ratio_
        ]
        self.plan_["pca_cumulative_variance"] = float(
            np.cumsum(self.pca_.explained_variance_ratio_)[-1]
        )

    def transform_knn(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает (scaled, pca) матрицы для kNN/линейных моделей."""
        plan = self.plan_
        raw = self.build_knn_raw(df)
        # порядок колонок как при обучении
        raw = raw[plan["knn_feature_names"]]
        raw = raw.fillna(pd.Series(plan["knn_medians"]))
        arr = raw.to_numpy(dtype=np.float32, copy=True)
        skew_idx = [raw.columns.get_loc(c) for c in plan["knn_skewed_cols"]]
        if skew_idx:
            arr[:, skew_idx] = signed_log1p(arr[:, skew_idx])
        scaled = self.scaler_.transform(arr).astype(np.float32)
        np.clip(scaled, -self.clip_value, self.clip_value, out=scaled)
        pca = self.pca_.transform(scaled).astype(np.float32)
        return scaled, pca


def iqr_outlier_stats(df: pd.DataFrame, cols: list[str], y: np.ndarray) -> pd.DataFrame:
    """Доля выбросов по правилу Тьюки (Q1-1.5*IQR, Q3+1.5*IQR) и доля fraud в них."""
    rows = []
    for col in cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        n_out = int(mask.sum())
        rows.append({
            "column": col,
            "q1": float(q1), "q3": float(q3), "iqr": float(iqr),
            "lower_bound": float(lo), "upper_bound": float(hi),
            "min": float(s.min()), "max": float(s.max()),
            "n_outliers": n_out,
            "outlier_share": float(n_out / len(df)),
            "fraud_rate_outliers": float(y[mask.to_numpy()].mean()) if n_out else np.nan,
            "fraud_rate_normal": float(y[~mask.to_numpy()].mean()),
        })
    return pd.DataFrame(rows)


def save_preprocessed(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path,
) -> dict:
    """Полный цикл fit на train -> transform train/test -> сохранение артефактов."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    prep = FraudPreprocessor().fit(train_df)

    # --- tree-набор ---
    tree_train = prep.transform_tree(train_df)
    tree_test = prep.transform_tree(test_df)
    tree_train = pd.concat(
        [tree_train, pd.Series(train_df[TARGET].to_numpy(), name=TARGET)], axis=1
    )
    tree_test = pd.concat(
        [tree_test, pd.Series(test_df[TARGET].to_numpy(), name=TARGET)], axis=1
    )
    tree_train.to_parquet(processed_dir / "tree_train.parquet", index=False)
    tree_test.to_parquet(processed_dir / "tree_test.parquet", index=False)

    # --- knn-набор ---
    prep.fit_knn_transformers(train_df)
    knn_scaled_train, knn_pca_train = prep.transform_knn(train_df)
    knn_scaled_test, knn_pca_test = prep.transform_knn(test_df)
    np.save(processed_dir / "knn_scaled_train.npy", knn_scaled_train)
    np.save(processed_dir / "knn_scaled_test.npy", knn_scaled_test)
    np.save(processed_dir / "knn_pca_train.npy", knn_pca_train)
    np.save(processed_dir / "knn_pca_test.npy", knn_pca_test)
    np.save(processed_dir / "y_train.npy", train_df[TARGET].to_numpy(dtype=np.int8))
    np.save(processed_dir / "y_test.npy", test_df[TARGET].to_numpy(dtype=np.int8))
    np.save(processed_dir / "transaction_id_train.npy",
            train_df[ID_COL].to_numpy(dtype=np.int64))
    np.save(processed_dir / "transaction_id_test.npy",
            test_df[ID_COL].to_numpy(dtype=np.int64))

    # --- метаданные (без тяжёлых словарей) ---
    plan = prep.plan_
    meta = {
        "missing_drop_threshold": MISSING_DROP_THRESHOLD,
        "indicator_min_missing": INDICATOR_MIN_MISSING,
        "knn_indicator_max_missing": KNN_INDICATOR_MAX_MISSING,
        "skew_threshold": SKEW_THRESHOLD,
        "freq_cols": plan["freq_cols"],
        "clip_value": CLIP_VALUE,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "dropped_missing": plan["dropped_missing"],
        "dropped_constant": plan["dropped_constant"],
        "n_dropped_missing": len(plan["dropped_missing"]),
        "tree_features": list(tree_train.columns.drop(TARGET)),
        "n_tree_features": int(tree_train.shape[1] - 1),
        "tree_indicator_cols": plan["tree_indicator_cols"],
        "tree_freq_cols": plan["tree_freq_cols"],
        "label_encoded_cols": plan["str_cols"],
        "label_cardinality": {c: len(plan["label_maps"][c]) for c in plan["str_cols"]},
        "knn_features": plan["knn_feature_names"],
        "n_knn_features": len(plan["knn_feature_names"]),
        "knn_skewed_cols": plan["knn_skewed_cols"],
        "knn_numeric_cols": plan["knn_numeric_cols"],
        "knn_onehot_cols": plan["onehot_cols"],
        "knn_freq_cols": plan["knn_freq_cols"],
        "knn_indicator_cols": plan["knn_indicator_cols"],
        "v_top": plan["v_top"],
        "v_corr_with_target": plan["v_corr_with_target"],
        "pca_components": int(prep.pca_.n_components_),
        "pca_cumulative_variance": plan["pca_cumulative_variance"],
        "pca_explained_variance_ratio": plan["pca_explained_variance_ratio"],
        "medians": plan["medians"],
    }
    with open(processed_dir / "feature_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "preprocessor": prep,
        "tree_train": tree_train,
        "tree_test": tree_test,
        "knn_scaled_train": knn_scaled_train,
        "knn_scaled_test": knn_scaled_test,
        "knn_pca_train": knn_pca_train,
        "knn_pca_test": knn_pca_test,
        "meta": meta,
    }
