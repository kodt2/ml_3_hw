"""Шаги 3–4 плана: EDA (визуализация и статистики) и анализ выбросов.

Данные: только train-выборка (`data/processed/train.parquet`, 472 432 строки).
Тестовая выборка в EDA не используется — все статистики, графики и пороги
считаются на train, чтобы не было утечки информации.

Запуск: .venv/bin/python scripts/02_eda.py  (из корня репозитория)

Артефакты:
- reports/eda_descriptive_stats.csv      — описательные статистики ключевых числовых признаков
- reports/eda_amount_by_class.csv        — TransactionAmt по классам isFraud
- reports/eda_target_associations.csv    — связь числовых признаков с isFraud (point-biserial)
- reports/eda_categorical_fraud_rates.csv — доля мошенничеств по уровням категорий
- reports/eda_correlations_top.csv       — топ-40 пар по |Spearman r| (подвыборка 50k)
- reports/eda_correlations_high.csv      — все пары с |Spearman r| > 0.9
- reports/eda_missing.csv                — пропуски по колонкам (тип, уникальность, доля)
- reports/eda_missing_by_group.csv       — пропуски по группам признаков
- reports/eda_missing_vs_target.csv      — связь пропусков с таргетом
- reports/eda_outliers.csv               — выбросы (IQR, z-score) и их связь с таргетом
- reports/eda_summary.md                 — отчёт с интерпретацией и рекомендациями
- reports/figures/eda_*.png              — графики (dpi >= 120)
"""

from __future__ import annotations

import gc
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # безголовый backend: скрипт запускается из консоли

import matplotlib.pyplot as plt  # noqa: E402
import missingno as msno  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import ID_COL, PROCESSED_DIR, REPORTS_DIR, SEED, TARGET  # noqa: E402

FIG_DIR = REPORTS_DIR / "figures"

AMT = "TransactionAmt"
AMT_LOG = "TransactionAmt_log1p"
DAY_SECONDS = 86400
HOUR_SECONDS = 3600
MISSING_LABEL = "(пропуск)"

# Подвыборки для тяжёлых вычислений: ранговые корреляции по 402 признакам
# считаются по 50 000 строк (устойчивая оценка ранговой связи, ~90 с),
# карта пропусков missingno — по 20 000 строк (иначе рисунок нечитаем),
# KDE для fraud/non-fraud — по 50 000 строк на класс.
CORR_SUBSAMPLE = 50_000
MISSINGNO_SUBSAMPLE = 20_000
KDE_SUBSAMPLE = 50_000

N_TOP_TARGET = 40  # строк в таблице связи с таргетом
N_TOP_CORR_PAIRS = 40  # пар в eda_correlations_top.csv
HIGH_CORR_THRESHOLD = 0.9  # порог «сильно коррелированные пары»
N_HEATMAP_FEATURES = 28  # числовых признаков на тепловой карте (+ isFraud)
N_TOP_V_DESC = 5  # V-признаков в описательных статистиках
N_TOP_V_OUTLIERS = 20  # V-признаков в таблице выбросов
Z_THRESHOLD = 3.0  # порог z-score для альтернативной оценки выбросов

C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS_DESC = [f"D{i}" for i in range(1, 6)] + ["D15"]
OUTLIER_D_COLS = ["D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15"]
OUTLIER_EXTRA = ["dist1", "id_01"]

# Признаки для панелей с долей мошенничеств по категориям
CATS_FOR_FIGURE = ["ProductCD", "card4", "card6", "DeviceType"]
# (признак, сколько уровней оставить; None — все уровни). Для
# высококардинальных признаков редкие уровни сворачиваются в «прочие».
CATS_FOR_ASSOC: list[tuple[str, int | None]] = [
    ("ProductCD", None),
    ("card4", None),
    ("card6", None),
    ("DeviceType", None),
    ("M4", None),
    ("card1", 10),
    ("P_emaildomain", 10),
    ("id_31", 10),
    ("addr1", 10),
]

# Группы колонок для анализа пропусков: (название группы, регулярное выражение).
# Порядок важен: первое совпадение определяет группу, «прочие» — последняя.
MISSING_GROUPS: list[tuple[str, str]] = [
    ("V* (агрегаты Vesta)", r"^V\d+$"),
    ("C* (счётчики)", r"^C\d+$"),
    ("D* (временные дельты)", r"^D\d+$"),
    ("M* (матчи)", r"^M\d$"),
    ("id_* (identity)", r"^id_\d+$"),
    ("card* (карта)", r"^card\d$"),
    ("addr* (адрес)", r"^addr\d$"),
    ("dist* (расстояния)", r"^dist\d$"),
    ("email (P_/R_emaildomain)", r"^[PR]_emaildomain$"),
    ("Device* (устройство)", r"^Device"),
    ("прочие", r".*"),
]


# --------------------------------------------------------------------------
# Вспомогательные функции
# --------------------------------------------------------------------------
def fmt_int(value: float) -> str:
    """Целое число с пробелом как разделителем тысяч: 472 432."""
    return f"{int(round(value)):,}".replace(",", " ")


def fmt_pct(value: float, digits: int = 2) -> str:
    """Доля (0..1) в проценты: 0.0349 -> «3.50%»."""
    return f"{value * 100:.{digits}f}%"


def set_plot_style() -> None:
    """Единый стиль графиков: шрифт с кириллицей, сетка, размеры."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.axisbelow": True,
            "figure.dpi": 100,
            "savefig.dpi": 130,
        }
    )


def save_figure(fig: plt.Figure, name: str, log) -> Path:
    """Сохраняет график в reports/figures и закрывает фигуру."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log(f"  сохранён график {path.relative_to(ROOT)}")
    return path


def numeric_feature_cols(df: pd.DataFrame) -> list[str]:
    """Числовые колонки-признаки (без TransactionID и целевой переменной)."""
    return [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in (ID_COL, TARGET)
    ]


def load_train() -> pd.DataFrame:
    """Загружает train-сплит и добавляет log1p(TransactionAmt)."""
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    train[AMT_LOG] = np.log1p(train[AMT]).astype(np.float32)
    return train


def column_group(col: str) -> str:
    """Группа колонки по префиксу (для агрегации пропусков)."""
    for name, pattern in MISSING_GROUPS:
        if re.match(pattern, col):
            return name
    return "прочие"


def as_category_series(series: pd.Series) -> pd.Series:
    """Приводит признак к строковым категориям, NaN -> «(пропуск)»."""
    obj = series.astype("object")
    return obj.where(obj.notna(), MISSING_LABEL).astype(str)


def md_table(frame: pd.DataFrame, col_formats: dict[str, str] | None = None) -> str:
    """Markdown-таблица из DataFrame (без зависимости от tabulate)."""
    col_formats = col_formats or {}
    cols = list(frame.columns)

    def cell(col: str, value) -> str:
        if pd.isna(value):
            return "—"
        spec = col_formats.get(col)
        if spec == "int":
            return fmt_int(value)
        if spec == "pct":
            return fmt_pct(value)
        if spec == "pct1":
            return fmt_pct(value, 1)
        if spec == "num2":
            return f"{float(value):,.2f}".replace(",", " ")
        if spec:
            return format(float(value), spec)
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}"
        return str(value)

    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(cell(c, row[c]) for c in cols) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Статистики
# --------------------------------------------------------------------------
def target_associations(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Связь числовых признаков с isFraud: point-biserial корреляция.

    Point-biserial r — это обычная корреляция Пирсона между числовым
    признаком и бинарным таргетом; считается по строкам без пропусков,
    чтобы пропуски не искажали связь (их влияние оценивается отдельно).
    """
    y = df[TARGET].to_numpy(dtype=np.float64)
    rows = []
    for col in cols:
        x = df[col].to_numpy(dtype=np.float64)
        mask = ~np.isnan(x)
        xv, yv = x[mask], y[mask]
        if xv.size < 3 or xv.std() == 0 or yv.std() == 0:
            r = np.nan
        else:
            r = float(np.corrcoef(xv, yv)[0, 1])
        is_fraud = yv == 1
        rows.append(
            {
                "feature": col,
                "point_biserial_r": r,
                "abs_r": abs(r) if r is not None and not np.isnan(r) else np.nan,
                "n_non_null": int(mask.sum()),
                "missing_share": float(1.0 - mask.mean()),
                "mean_fraud": float(xv[is_fraud].mean()) if is_fraud.any() else np.nan,
                "mean_nonfraud": float(xv[~is_fraud].mean()) if (~is_fraud).any() else np.nan,
                "median_fraud": float(np.median(xv[is_fraud])) if is_fraud.any() else np.nan,
                "median_nonfraud": float(np.median(xv[~is_fraud])) if (~is_fraud).any() else np.nan,
            }
        )
    out = pd.DataFrame(rows).sort_values("abs_r", ascending=False).reset_index(drop=True)
    return out


def descriptive_stats(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Описательные статистики: count/mean/median/std/квартили/min/max/skew/kurt.

    skew() — выборочная асимметрия (0 — симметричное распределение),
    kurt() — избыточный эксцесс (0 — как у нормального, >0 — тяжёлые хвосты).
    """
    rows = []
    n = len(df)
    for col in cols:
        s = df[col].dropna().astype(np.float64)
        rows.append(
            {
                "feature": col,
                "count": int(s.size),
                "missing_share": float(1.0 - s.size / n),
                "mean": float(s.mean()),
                "median": float(s.median()),
                "std": float(s.std()),
                "min": float(s.min()),
                "q25": float(s.quantile(0.25)),
                "q75": float(s.quantile(0.75)),
                "max": float(s.max()),
                "skewness": float(s.skew()),
                "kurtosis": float(s.kurt()),
            }
        )
    return pd.DataFrame(rows)


def amount_by_class(df: pd.DataFrame) -> pd.DataFrame:
    """Статистики TransactionAmt отдельно для легитимных и мошеннических транзакций."""
    rows = []
    for cls, name in ((0, "легитимные (isFraud=0)"), (1, "мошеннические (isFraud=1)")):
        s = df.loc[df[TARGET] == cls, AMT].astype(np.float64)
        log_s = df.loc[df[TARGET] == cls, AMT_LOG].astype(np.float64)
        rows.append(
            {
                "class": name,
                "n_transactions": int(s.size),
                "amount_mean": float(s.mean()),
                "amount_median": float(s.median()),
                "amount_std": float(s.std()),
                "amount_q25": float(s.quantile(0.25)),
                "amount_q75": float(s.quantile(0.75)),
                "amount_q99": float(s.quantile(0.99)),
                "amount_max": float(s.max()),
                "amount_skewness": float(s.skew()),
                "log1p_amount_mean": float(log_s.mean()),
                "log1p_amount_median": float(log_s.median()),
                "log1p_amount_skewness": float(log_s.skew()),
            }
        )
    return pd.DataFrame(rows)


def categorical_stats(df: pd.DataFrame, col: str, max_levels: int | None) -> pd.DataFrame:
    """Доля мошенничеств и объём по уровням категориального признака.

    Для высококардинальных признаков оставляются `max_levels` самых частых
    уровней, остальные сворачиваются в одну строку «прочие».
    """
    cats = as_category_series(df[col])
    grouped = (
        pd.DataFrame({"category": cats, TARGET: df[TARGET]})
        .groupby("category")[TARGET]
        .agg(n="size", n_fraud="sum", fraud_rate="mean")
        .reset_index()
    )
    grouped = grouped.sort_values("n", ascending=False).reset_index(drop=True)
    if max_levels is not None and len(grouped) > max_levels:
        rest = grouped.iloc[max_levels:]
        n_rest = int(rest["n"].sum())
        head = grouped.iloc[:max_levels].copy()
        head.loc[len(head)] = {
            "category": f"прочие ({len(rest)} уровней)",
            "n": n_rest,
            "n_fraud": int(rest["n_fraud"].sum()),
            "fraud_rate": float(rest["n_fraud"].sum() / n_rest) if n_rest else np.nan,
        }
        grouped = head
    grouped.insert(0, "feature", col)
    grouped["share_of_transactions"] = grouped["n"] / len(df)
    return grouped[["feature", "category", "n", "n_fraud", "fraud_rate", "share_of_transactions"]]


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Пропуски по каждой колонке: тип, число уникальных, доля пропусков, группа."""
    n = len(df)
    rows = []
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "group": column_group(col),
                "n_unique": int(s.nunique(dropna=True)),
                "n_missing": n_missing,
                "missing_share": n_missing / n,
            }
        )
    return pd.DataFrame(rows).sort_values("missing_share", ascending=False).reset_index(drop=True)


def missing_by_group(missing: pd.DataFrame) -> pd.DataFrame:
    """Агрегация пропусков по группам признаков."""
    out = (
        missing.groupby("group")["missing_share"]
        .agg(n_columns="size", mean_missing_share="mean", median_missing_share="median",
             max_missing_share="max")
        .reset_index()
        .sort_values("mean_missing_share", ascending=False)
        .reset_index(drop=True)
    )
    return out


def missing_vs_target(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Связь пропусков с таргетом: доля fraud при пропуске и при наличии значения."""
    overall = float(df[TARGET].mean())
    rows = [
        {
            "feature": "(вся train-выборка)",
            "condition": "все строки",
            "n_rows": int(len(df)),
            "n_fraud": int(df[TARGET].sum()),
            "fraud_rate": overall,
            "delta_pp_vs_overall": 0.0,
        }
    ]

    for value, sub in df.groupby("has_identity"):
        rate = float(sub[TARGET].mean())
        rows.append(
            {
                "feature": "has_identity",
                "condition": f"has_identity={int(value)}",
                "n_rows": int(len(sub)),
                "n_fraud": int(sub[TARGET].sum()),
                "fraud_rate": rate,
                "delta_pp_vs_overall": (rate - overall) * 100,
            }
        )

    for col in cols:
        for condition, mask in (("пропуск", df[col].isna()), ("значение есть", df[col].notna())):
            sub = df.loc[mask, TARGET]
            if len(sub) == 0:
                continue
            rate = float(sub.mean())
            rows.append(
                {
                    "feature": col,
                    "condition": condition,
                    "n_rows": int(len(sub)),
                    "n_fraud": int(sub.sum()),
                    "fraud_rate": rate,
                    "delta_pp_vs_overall": (rate - overall) * 100,
                }
            )
    return pd.DataFrame(rows)


def outliers_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Выбросы по правилу Тьюки (IQR) и z-score, связь выбросов с таргетом.

    Границы Тьюки: [Q1 - 1.5*IQR; Q3 + 1.5*IQR]. Дополнительно считается
    доля значений с |z| > 3 и доля fraud выше 99-го процентиля — чтобы
    отделить «статистические» выбросы от экстремального хвоста.
    """
    y = df[TARGET].to_numpy(dtype=np.float64)
    overall = float(y.mean())
    rows = []
    for col in cols:
        x = df[col].to_numpy(dtype=np.float64)
        mask = ~np.isnan(x)
        xv, yv = x[mask], y[mask]
        q1, q3 = np.percentile(xv, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        below = xv < lower
        above = xv > upper
        outlier = below | above
        mean, std = xv.mean(), xv.std()
        if std > 0:
            z_out = np.abs((xv - mean) / std) > Z_THRESHOLD
        else:
            z_out = np.zeros_like(xv, dtype=bool)
        q99 = float(np.percentile(xv, 99))
        top1 = xv > q99
        rows.append(
            {
                "feature": col,
                "count": int(xv.size),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "min": float(xv.min()),
                "max": float(xv.max()),
                "n_outliers": int(outlier.sum()),
                "share_outliers": float(outlier.mean()),
                "share_below_lower": float(below.mean()),
                "share_above_upper": float(above.mean()),
                "share_z_gt_3": float(z_out.mean()),
                "fraud_rate_outliers": float(yv[outlier].mean()) if outlier.any() else np.nan,
                "fraud_rate_non_outliers": float(yv[~outlier].mean()) if (~outlier).any() else np.nan,
                "fraud_rate_above_q99": float(yv[top1].mean()) if top1.any() else np.nan,
                "overall_fraud_rate": overall,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Графики
# --------------------------------------------------------------------------
def plot_class_balance(df: pd.DataFrame, log) -> Path:
    """Дисбаланс классов: столбцы (лог. шкала) и круговая диаграмма."""
    counts = df[TARGET].value_counts().sort_index()
    labels = ["Легитимные (0)", "Мошеннические (1)"]
    shares = counts.to_numpy() / len(df)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    bars = ax.bar(labels, counts.to_numpy(), color=["#4C72B0", "#C44E52"], width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Число транзакций (логарифмическая шкала)")
    ax.set_title("Дисбаланс классов isFraud (train, лог. шкала)")
    for bar, value, share in zip(bars, counts.to_numpy(), shares):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.25,
            f"{fmt_int(value)}\n({fmt_pct(share)})",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_ylim(top=counts.max() * 4)

    ax = axes[1]
    ax.pie(
        counts.to_numpy(),
        labels=labels,
        colors=["#4C72B0", "#C44E52"],
        autopct=lambda p: f"{p:.2f}%",
        startangle=90,
        textprops={"fontsize": 11},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title(f"Доли классов: дисбаланс {counts[0] / counts[1]:.1f} : 1")
    ax.grid(False)

    fig.suptitle(
        f"Дисбаланс классов isFraud: n = {fmt_int(len(df))}, "
        f"доля мошенничеств = {fmt_pct(df[TARGET].mean())}",
        fontsize=13,
    )
    fig.tight_layout()
    return save_figure(fig, "eda_class_balance.png", log)


def plot_amount_distribution(df: pd.DataFrame, log) -> Path:
    """TransactionAmt до и после log1p: гистограммы, среднее и медиана."""
    amt = df[AMT].to_numpy(dtype=np.float64)
    amt_log = df[AMT_LOG].to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.hist(amt, bins=120, color="#4C72B0", alpha=0.85)
    ax.set_yscale("log")
    ax.axvline(amt.mean(), color="#C44E52", lw=2, label=f"среднее = {amt.mean():.1f}")
    ax.axvline(np.median(amt), color="#55A868", lw=2, ls="--", label=f"медиана = {np.median(amt):.1f}")
    ax.set_title("TransactionAmt без преобразования")
    ax.set_xlabel("Сумма транзакции, у.е.")
    ax.set_ylabel("Число транзакций (лог. шкала)")
    ax.legend()

    ax = axes[1]
    ax.hist(amt_log, bins=120, color="#55A868", alpha=0.85)
    ax.axvline(amt_log.mean(), color="#C44E52", lw=2, label=f"среднее = {amt_log.mean():.2f}")
    ax.axvline(np.median(amt_log), color="#4C72B0", lw=2, ls="--", label=f"медиана = {np.median(amt_log):.2f}")
    ax.set_title("log1p(TransactionAmt)")
    ax.set_xlabel("log1p(сумма транзакции)")
    ax.set_ylabel("Число транзакций")
    ax.legend()

    fig.suptitle(
        "Распределение суммы транзакции: логарифмирование убирает правую скошенность "
        f"(асимметрия {df[AMT].skew():.2f} → {df[AMT_LOG].skew():.2f})",
        fontsize=13,
    )
    fig.tight_layout()
    return save_figure(fig, "eda_amount_dist.png", log)


def plot_amount_by_fraud(df: pd.DataFrame, log) -> Path:
    """log1p(TransactionAmt) для мошеннических и легитимных транзакций: ящик + плотность."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    data = [df.loc[df[TARGET] == 0, AMT_LOG].to_numpy(np.float64),
            df.loc[df[TARGET] == 1, AMT_LOG].to_numpy(np.float64)]
    bp = ax.boxplot(
        data,
        tick_labels=["легитимные (0)", "мошеннические (1)"],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 2, "alpha": 0.25, "markeredgecolor": "#888888"},
        medianprops={"color": "#C44E52", "lw": 2},
    )
    for patch, color in zip(bp["boxes"], ["#4C72B0", "#C44E52"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for i, values in enumerate(data, start=1):
        ax.text(i, np.median(values), f"медиана = {np.median(values):.2f}",
                ha="center", va="bottom", fontsize=9,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    ax.set_title("log1p(TransactionAmt): ящики с усами")
    ax.set_ylabel("log1p(сумма транзакции)")
    ax.set_xlabel("Класс")

    ax = axes[1]
    rng = np.random.default_rng(SEED)
    for cls, color, name in ((0, "#4C72B0", "легитимные (0)"), (1, "#C44E52", "мошеннические (1)")):
        values = df.loc[df[TARGET] == cls, AMT_LOG].to_numpy(np.float64)
        if values.size > KDE_SUBSAMPLE:
            values = rng.choice(values, size=KDE_SUBSAMPLE, replace=False)
        sns.kdeplot(x=values, ax=ax, color=color, lw=2, label=name, fill=True, alpha=0.2, common_norm=False)
    ax.set_title("Плотность распределения по классам")
    ax.set_xlabel("log1p(сумма транзакции)")
    ax.set_ylabel("Плотность (нормировано на класс)")
    ax.legend()

    fig.suptitle(
        "Сумма транзакции и мошенничество: медиана "
        f"{df.loc[df[TARGET] == 0, AMT].median():.1f} (легитимные) против "
        f"{df.loc[df[TARGET] == 1, AMT].median():.1f} (мошеннические)",
        fontsize=13,
    )
    fig.tight_layout()
    return save_figure(fig, "eda_amount_by_fraud.png", log)


def plot_time_dynamics(df: pd.DataFrame, log) -> Path:
    """Динамика по дням: число транзакций и доля мошенничеств."""
    day = (df["TransactionDT"] // DAY_SECONDS).astype(int)
    daily = df.groupby(day)[TARGET].agg(n="size", fraud_rate="mean")
    overall = float(df[TARGET].mean())

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    ax = axes[0]
    ax.bar(daily.index, daily["n"], color="#4C72B0", width=0.85)
    ax.set_title("Число транзакций по дням")
    ax.set_ylabel("Число транзакций")
    ax.set_xlabel("День от начала наблюдения (TransactionDT // 86400)")

    ax = axes[1]
    ax.plot(daily.index, daily["fraud_rate"] * 100, color="#C44E52", lw=1.5, marker="o", ms=2.5,
            label="доля мошенничеств за день")
    ax.axhline(overall * 100, color="#555555", ls="--", lw=1.5,
               label=f"средняя доля по train = {overall * 100:.2f}%")
    worst_day = int(daily["fraud_rate"].idxmax())
    ax.annotate(
        f"максимум: день {worst_day}, {daily['fraud_rate'].max() * 100:.2f}%",
        xy=(worst_day, daily["fraud_rate"].max() * 100),
        xytext=(worst_day + 12, daily["fraud_rate"].max() * 100 * 0.92),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=10,
    )
    ax.set_title("Доля мошенничеств по дням")
    ax.set_ylabel("Доля мошенничеств, %")
    ax.set_xlabel("День от начала наблюдения (TransactionDT // 86400)")
    ax.legend()

    fig.suptitle(
        f"Временная динамика (дней: {daily.shape[0]}): объём транзакций колеблется "
        f"от {fmt_int(daily['n'].min())} до {fmt_int(daily['n'].max())} в день",
        fontsize=13,
    )
    fig.tight_layout()
    return save_figure(fig, "eda_time_dynamics.png", log)


def plot_fraud_rate_by_hour(df: pd.DataFrame, log) -> Path:
    """Доля мошенничеств и объём транзакций по часу суток."""
    hour = ((df["TransactionDT"] // HOUR_SECONDS) % 24).astype(int)
    hourly = df.groupby(hour)[TARGET].agg(n="size", fraud_rate="mean").reindex(range(24))
    overall = float(df[TARGET].mean())

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(hourly.index, hourly["fraud_rate"] * 100, color="#4C72B0", width=0.8,
                  label="доля мошенничеств")
    ax.axhline(overall * 100, color="#555555", ls="--", lw=1.5,
               label=f"средняя доля по train = {overall * 100:.2f}%")
    for bar, rate in zip(bars, hourly["fraud_rate"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.08, f"{rate:.1f}",
                ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(range(24))
    ax.set_xlabel("Час суток (TransactionDT // 3600 % 24)")
    ax.set_ylabel("Доля мошенничеств, %")
    ax.set_title("Доля мошенничеств по часу суток (столбцы) и число транзакций (линия)")
    ax.set_ylim(0, hourly["fraud_rate"].max() * 100 * 1.35)

    ax2 = ax.twinx()
    ax2.plot(hourly.index, hourly["n"], color="#C44E52", marker="o", ms=4, lw=1.8,
             label="число транзакций")
    ax2.set_ylabel("Число транзакций (правая ось)")
    ax2.grid(False)

    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(handles, labels, loc="upper left")
    fig.tight_layout()
    return save_figure(fig, "eda_fraud_rate_by_hour.png", log)


def plot_categorical_fraud_rate(df: pd.DataFrame, log) -> Path:
    """4 панели: доля мошенничеств и объём по уровням категориальных признаков."""
    overall = float(df[TARGET].mean())
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, col in zip(axes.ravel(), CATS_FOR_FIGURE):
        table = categorical_stats(df, col, max_levels=None)
        table = table.sort_values("fraud_rate", ascending=False).reset_index(drop=True)
        labels = table["category"].tolist()
        rates = table["fraud_rate"].to_numpy() * 100
        ns = table["n"].to_numpy()
        colors = ["#DD8452" if lab == MISSING_LABEL else "#4C72B0" for lab in labels]
        bars = ax.bar(range(len(labels)), rates, color=colors, width=0.65)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        for bar, rate, n in zip(bars, rates, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + rates.max() * 0.02,
                    f"{rate:.1f}%\nn={fmt_int(n)}", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, rates.max() * 1.35)
        ax.set_title(f"{col}: доля мошенничеств (категории упорядочены по доле)")
        ax.set_ylabel("Доля мошенничеств, %")
        ax.set_xlabel(col)
        handles = [
            Patch(facecolor="#4C72B0", label="значение категории"),
            Patch(facecolor="#DD8452", label="пропуск (нет записи в identity)"),
            plt.Line2D([], [], color="#555555", ls="--",
                       label=f"средняя доля по train = {overall * 100:.2f}%"),
        ]
        legend = ax.legend(handles=handles, loc="upper right", fontsize=8.5)
        legend.get_frame().set_alpha(0.9)
        ax.axhline(overall * 100, color="#555555", ls="--", lw=1.2)

    fig.suptitle("Доля мошенничеств и объём транзакций по категориям признаков (train)", fontsize=14)
    fig.tight_layout()
    return save_figure(fig, "eda_categorical_fraud_rate.png", log)


def plot_missing(df: pd.DataFrame, missing: pd.DataFrame, groups: pd.DataFrame, log) -> list[Path]:
    """Пропуски: топ-30 колонок, распределение долей, агрегация по группам + missingno."""
    paths = []
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.35, wspace=0.28)

    # Топ-30 колонок по доле пропусков
    ax = fig.add_subplot(gs[0, 0])
    top = missing.head(30).iloc[::-1]
    ax.barh(top["column"], top["missing_share"] * 100, color="#4C72B0")
    ax.set_xlabel("Доля пропусков, %")
    ax.set_title("Топ-30 колонок по доле пропусков")
    ax.tick_params(axis="y", labelsize=7.5)
    for y, value in enumerate(top["missing_share"] * 100):
        ax.text(value + 0.6, y, f"{value:.1f}", va="center", fontsize=7)
    ax.set_xlim(0, 105)

    # Гистограмма долей пропусков по всем колонкам
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(missing["missing_share"] * 100, bins=20, color="#55A868", edgecolor="white")
    ax.set_xlabel("Доля пропусков в колонке, %")
    ax.set_ylabel("Число колонок")
    ax.set_title(f"Распределение долей пропусков (всего колонок: {len(missing)})")
    for threshold in (50, 80):
        n_above = int((missing["missing_share"] * 100 > threshold).sum())
        ax.axvline(threshold, color="#C44E52", ls="--", lw=1.2)
        ax.text(threshold - 2, ax.get_ylim()[1] * 0.9, f">{threshold}%: {n_above}",
                ha="right", fontsize=9, color="#C44E52")

    # Агрегация по группам признаков
    ax = fig.add_subplot(gs[1, :])
    g = groups.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(g))
    height = 0.4
    ax.barh(y_pos + height / 2, g["mean_missing_share"] * 100, height=height,
            color="#4C72B0", label="средняя доля пропусков в группе")
    ax.barh(y_pos - height / 2, g["max_missing_share"] * 100, height=height,
            color="#DD8452", label="максимальная доля пропусков в группе")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{name}  (колонок: {n})" for name, n in zip(g["group"], g["n_columns"])],
                       fontsize=9)
    ax.set_xlabel("Доля пропусков, %")
    ax.set_title("Пропуски по группам признаков")
    ax.set_xlim(0, 118)
    for y, (mean_v, max_v) in enumerate(zip(g["mean_missing_share"] * 100, g["max_missing_share"] * 100)):
        ax.text(mean_v + 1, y + height / 2, f"{mean_v:.1f}", va="center", fontsize=8)
        ax.text(max_v + 1, y - height / 2, f"{max_v:.1f}", va="center", fontsize=8)
    ax.legend(loc="lower right")

    fig.suptitle("Карта пропусков в train-выборке (472 432 строки × 435 колонок)", fontsize=14)
    paths.append(save_figure(fig, "eda_missing.png", log))

    # missingno.matrix на подвыборке: наглядная картина «блоков» пропусков.
    # Подписи колонок отключены: при 435 колонках они нечитаемы.
    sub = df.sample(MISSINGNO_SUBSAMPLE, random_state=SEED).drop(
        columns=[AMT_LOG], errors="ignore")
    ax = msno.matrix(sub, sparkline=False, figsize=(13, 6), fontsize=8, labels=False)
    ax.set_title(
        f"Карта пропусков missingno (случайная подвыборка {fmt_int(MISSINGNO_SUBSAMPLE)} строк; "
        "белое — пропуск, тёмное — значение)",
        fontsize=11,
    )
    fig2 = ax.figure
    fig2.tight_layout()
    paths.append(save_figure(fig2, "eda_missingno.png", log))
    return paths


def plot_correlation_heatmap(corr: pd.DataFrame, log) -> Path:
    """Тепловая карта корреляций Спирмена с иерархическим упорядочиванием."""
    filled = corr.fillna(0.0).to_numpy()
    distance = 1.0 - filled
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2.0
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    ordered = corr.iloc[order, order]

    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        ordered,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 6.5},
        linewidths=0.2,
        linecolor="white",
        cbar_kws={"label": "Коэффициент ранговой корреляции Спирмена", "shrink": 0.8},
    )
    ax.set_title(
        "Корреляции Спирмена: топ-28 числовых признаков по связи с isFraud "
        f"(подвыборка {fmt_int(CORR_SUBSAMPLE)} строк, ветви упорядочены кластеризацией)",
        fontsize=12,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.5)
    ax.grid(False)
    fig.tight_layout()
    return save_figure(fig, "eda_correlation_heatmap.png", log)


def plot_outliers_boxplots(df: pd.DataFrame, outliers: pd.DataFrame, log) -> Path:
    """Ящики с усами для ключевых числовых признаков (доля выбросов в заголовке)."""
    panels = [
        (AMT, "TransactionAmt"),
        (AMT_LOG, "log1p(TransactionAmt)"),
        ("D1", "D1"),
        ("D15", "D15"),
        ("C1", "C1"),
        ("C13", "C13"),
    ]
    shares = outliers.set_index("feature")["share_outliers"].to_dict()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (col, title) in zip(axes.ravel(), panels):
        values = df[col].dropna().to_numpy(dtype=np.float64)
        ax.boxplot(
            values,
            patch_artist=True,
            showfliers=True,
            boxprops={"facecolor": "#4C72B0", "alpha": 0.55},
            medianprops={"color": "#C44E52", "lw": 2},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.3, "markeredgecolor": "#777777"},
        )
        ax.set_xticks([])
        ax.set_title(f"{title}\nвыбросов по IQR: {fmt_pct(shares[col])}")
        ax.set_ylabel("Значение признака")

    fig.suptitle(
        "Выбросы в ключевых числовых признаках (правило Тьюки: Q1 - 1.5·IQR / Q3 + 1.5·IQR)",
        fontsize=13,
    )
    fig.tight_layout()
    return save_figure(fig, "eda_outliers_boxplots.png", log)


# --------------------------------------------------------------------------
# Основной сценарий
# --------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("=" * 78)
    log("ШАГИ 3–4. EDA и анализ выбросов (только train-выборка)")
    log("=" * 78)

    train = load_train()
    # n_cols — без производной колонки log1p(TransactionAmt), добавленной для анализа
    n_cols = train.shape[1] - 1
    n_rows = len(train)
    n_features = n_cols - 2  # без TransactionID и isFraud
    log(f"Загружено: {n_rows} строк × {n_cols} колонок "
        f"(признаков без TransactionID/isFraud: {n_features}); "
        f"память {train.memory_usage(deep=True).sum() / 1e6:.0f} МБ")

    # Числовые признаки-кандидаты. Производный log1p(TransactionAmt) исключён
    # из корреляционного анализа (это преобразование исходного признака),
    # но участвует в описательных статистиках и анализе выбросов.
    num_cols = [c for c in numeric_feature_cols(train) if c != AMT_LOG]
    log(f"Числовых признаков: {len(num_cols)}")

    # --- 1. Дисбаланс классов ---
    log("\n[1] Дисбаланс классов")
    counts = train[TARGET].value_counts().sort_index()
    fraud_rate = float(train[TARGET].mean())
    n_fraud, n_legit = int(counts[1]), int(counts[0])
    imbalance = n_legit / n_fraud
    log(f"  легитимные: {n_legit} ({1 - fraud_rate:.4%}), мошеннические: {n_fraud} ({fraud_rate:.4%})")
    log(f"  дисбаланс: {imbalance:.1f} : 1")
    plot_class_balance(train, log)

    # --- 2. Связь числовых признаков с таргетом (нужна для отбора V-признаков) ---
    log("\n[2] Связь числовых признаков с isFraud (point-biserial корреляция)")
    assoc = target_associations(train, num_cols)
    assoc.head(N_TOP_TARGET).to_csv(REPORTS_DIR / "eda_target_associations.csv", index=False)
    log("  топ-10 по |r|:")
    log(assoc.head(10)[["feature", "point_biserial_r", "median_fraud", "median_nonfraud",
                        "missing_share"]].to_string(index=False))

    v_cols_all = [c for c in num_cols if re.match(r"^V\d+$", c)]
    v_top5 = assoc[assoc["feature"].isin(v_cols_all)]["feature"].head(N_TOP_V_DESC).tolist()
    v_top20 = assoc[assoc["feature"].isin(v_cols_all)]["feature"].head(N_TOP_V_OUTLIERS).tolist()
    v_top3 = v_top5[:3]
    log(f"  V-признаков всего: {len(v_cols_all)}; топ-{N_TOP_V_DESC} по |r|: {v_top5}")

    # --- 3. Описательные статистики ---
    log("\n[3] Описательные статистики ключевых числовых признаков")
    desc_cols = [AMT, AMT_LOG, "TransactionDT", *D_COLS_DESC, *C_COLS, "dist1", "id_01", *v_top5]
    desc = descriptive_stats(train, desc_cols)
    desc.to_csv(REPORTS_DIR / "eda_descriptive_stats.csv", index=False)
    log(desc[desc["feature"].isin([AMT, AMT_LOG, "TransactionDT", "D1", "C13", "dist1", "id_01"])]
        [["feature", "mean", "median", "std", "max", "skewness", "kurtosis", "missing_share"]]
        .to_string(index=False))

    # --- 4. TransactionAmt по классам ---
    log("\n[4] TransactionAmt по классам isFraud")
    amt_class = amount_by_class(train)
    amt_class.to_csv(REPORTS_DIR / "eda_amount_by_class.csv", index=False)
    log(amt_class[["class", "n_transactions", "amount_mean", "amount_median", "amount_q99",
                   "log1p_amount_mean", "log1p_amount_skewness"]].to_string(index=False))
    plot_amount_distribution(train, log)
    plot_amount_by_fraud(train, log)

    # --- 5. Временная динамика и час суток ---
    log("\n[5] Временная динамика (день от начала) и час суток")
    day = (train["TransactionDT"] // DAY_SECONDS).astype(int)
    daily = train.groupby(day)[TARGET].agg(n="size", fraud_rate="mean")
    log(f"  дней: {daily.shape[0]}; транзакций в день: {daily['n'].min()}..{daily['n'].max()}; "
        f"доля fraud по дням: {daily['fraud_rate'].min():.2%}..{daily['fraud_rate'].max():.2%} "
        f"(максимум в день {int(daily['fraud_rate'].idxmax())})")
    plot_time_dynamics(train, log)

    hour = ((train["TransactionDT"] // HOUR_SECONDS) % 24).astype(int)
    hourly = train.groupby(hour)[TARGET].agg(n="size", fraud_rate="mean").reindex(range(24))
    hour_max, hour_min = int(hourly["fraud_rate"].idxmax()), int(hourly["fraud_rate"].idxmin())
    log(f"  час суток: максимум доли fraud в {hour_max}:00 ({hourly['fraud_rate'].max():.2%}), "
        f"минимум в {hour_min}:00 ({hourly['fraud_rate'].min():.2%})")
    plot_fraud_rate_by_hour(train, log)

    # --- 6. Категориальные признаки ---
    log("\n[6] Доля мошенничеств по категориальным признакам")
    cat_tables = [categorical_stats(train, col, max_levels) for col, max_levels in CATS_FOR_ASSOC]
    cat_table = pd.concat(cat_tables, ignore_index=True)
    cat_table.to_csv(REPORTS_DIR / "eda_categorical_fraud_rates.csv", index=False)
    for col in CATS_FOR_FIGURE:
        sub = cat_table[cat_table["feature"] == col].sort_values("fraud_rate", ascending=False)
        log(f"  {col}: " + ", ".join(f"{r.category}={r.fraud_rate:.2%} (n={r.n})"
                                     for r in sub.itertuples(index=False)))
    plot_categorical_fraud_rate(train, log)

    # --- 7. Корреляции (Спирмен, подвыборка 50k) ---
    log(f"\n[7] Корреляции Спирмена на подвыборке {CORR_SUBSAMPLE} строк")
    sub_full = train.sample(CORR_SUBSAMPLE, random_state=SEED)
    sub_num = sub_full[num_cols]
    corr = sub_num.corr(method="spearman")
    tri = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = (
        corr.where(tri)
        .stack()
        .rename("spearman_r")
        .reset_index()
    )
    pairs.columns = ["feature_1", "feature_2", "spearman_r"]
    # В pandas 3 stack() сохраняет NaN — убираем нижний треугольник явно
    pairs = pairs.dropna(subset=["spearman_r"])
    pairs["abs_r"] = pairs["spearman_r"].abs()
    pairs = pairs.sort_values("abs_r", ascending=False).reset_index(drop=True)
    pairs["n_common"] = [
        int((sub_num[a].notna() & sub_num[b].notna()).sum())
        for a, b in zip(pairs["feature_1"], pairs["feature_2"])
    ]
    top_pairs = pairs.head(N_TOP_CORR_PAIRS)
    top_pairs.to_csv(REPORTS_DIR / "eda_correlations_top.csv", index=False)
    high_pairs = pairs[pairs["abs_r"] > HIGH_CORR_THRESHOLD]
    high_pairs.to_csv(REPORTS_DIR / "eda_correlations_high.csv", index=False)
    n_high_v = int(sum(
        bool(re.match(r"^V\d+$", a)) and bool(re.match(r"^V\d+$", b))
        for a, b in zip(high_pairs["feature_1"], high_pairs["feature_2"])
    ))
    n_pairs_total = int(len(pairs))
    n_high = int(len(high_pairs))
    log(f"  всего пар: {n_pairs_total}; пар с |r| > {HIGH_CORR_THRESHOLD}: {n_high} "
        f"(из них V*–V*: {n_high_v})")
    log("  топ-10 пар:")
    log(top_pairs.head(10).to_string(index=False))

    # Тепловая карта: топ-28 числовых признаков по связи с таргетом + сам таргет
    heat_cols = [TARGET] + assoc["feature"].head(N_HEATMAP_FEATURES).tolist()
    corr_heat = sub_full[heat_cols].corr(method="spearman")
    plot_correlation_heatmap(corr_heat, log)
    del sub_full, sub_num, corr
    del pairs, high_pairs
    gc.collect()

    # --- 8. Пропуски ---
    log("\n[8] Пропуски")
    miss = missing_table(train.drop(columns=[AMT_LOG]))
    miss.to_csv(REPORTS_DIR / "eda_missing.csv", index=False)
    miss_groups = missing_by_group(miss)
    miss_groups.to_csv(REPORTS_DIR / "eda_missing_by_group.csv", index=False)
    miss_vs_target = missing_vs_target(train, ["D1", "C1", "dist1", *v_top3])
    miss_vs_target.to_csv(REPORTS_DIR / "eda_missing_vs_target.csv", index=False)
    n_gt50 = int((miss["missing_share"] > 0.5).sum())
    n_gt80 = int((miss["missing_share"] > 0.8).sum())
    n_gt90 = int((miss["missing_share"] > 0.9).sum())
    log(f"  колонок без пропусков: {int((miss['missing_share'] == 0).sum())}; "
        f">50%: {n_gt50}; >80%: {n_gt80}; >90%: {n_gt90}; 100%: "
        f"{int((miss['missing_share'] == 1.0).sum())}")
    log(miss_groups.to_string(index=False))
    log("  связь пропусков с таргетом:")
    log(miss_vs_target.to_string(index=False))
    plot_missing(train, miss, miss_groups, log)

    # --- 9. Выбросы (шаг 4) ---
    log("\n[9] Выбросы (шаг 4)")
    outlier_cols = [AMT, AMT_LOG, *OUTLIER_D_COLS, *C_COLS, *OUTLIER_EXTRA, *v_top20]
    outliers = outliers_table(train, outlier_cols)
    outliers.to_csv(REPORTS_DIR / "eda_outliers.csv", index=False)
    log(outliers[outliers["feature"].isin([AMT, AMT_LOG, "D1", "D15", "C1", "C13", "dist1"])]
        [["feature", "lower_bound", "upper_bound", "share_outliers", "fraud_rate_outliers",
          "fraud_rate_non_outliers", "fraud_rate_above_q99"]].to_string(index=False))
    plot_outliers_boxplots(train, outliers, log)

    # --- 10. Сводный отчёт ---
    top_days = max(1, int(round(daily.shape[0] * 0.1)))
    daily_sorted = daily.sort_values("fraud_rate", ascending=False)
    freq_amounts = train[AMT].value_counts().head(10)
    facts = {
        "freq_amounts": freq_amounts,
        "freq_amounts_fraud_rate": float(
            train.loc[train[AMT].isin(freq_amounts.index), TARGET].mean()),
        "amt_clip_q999": float(train[AMT].quantile(0.999)),
        "amt_q99": float(train[AMT].quantile(0.99)),
        "daily_vol_rate_corr": float(np.corrcoef(daily["n"], daily["fraud_rate"])[0, 1]),
        "top_days_n": top_days,
        "top_days_fraud_share": float(daily_sorted.head(top_days)["n"].mul(
            daily_sorted.head(top_days)["fraud_rate"]).sum() / n_fraud),
        "top_days_volume_share": float(daily_sorted.head(top_days)["n"].sum() / n_rows),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_features": n_features,
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "fraud_rate": fraud_rate,
        "imbalance": imbalance,
        "n_numeric": len(num_cols),
        "desc": desc,
        "amt_class": amt_class,
        "assoc": assoc,
        "v_cols_total": len(v_cols_all),
        "v_top5": v_top5,
        "v_top20": v_top20,
        "daily": daily,
        "hourly": hourly,
        "cat_table": cat_table,
        "n_pairs": n_pairs_total,
        "n_top_pairs": N_TOP_CORR_PAIRS,
        "top_pairs": top_pairs,
        "n_high": n_high,
        "n_high_v": n_high_v,
        "heat_cols": heat_cols,
        "miss": miss,
        "miss_groups": miss_groups,
        "miss_vs_target": miss_vs_target,
        "n_gt50": n_gt50,
        "n_gt80": n_gt80,
        "n_gt90": n_gt90,
        "outliers": outliers,
        "runtime": time.time() - start,
    }
    summary = build_summary(facts)
    (REPORTS_DIR / "eda_summary.md").write_text(summary, encoding="utf-8")
    log(f"\nОтчёт сохранён: {(REPORTS_DIR / 'eda_summary.md').relative_to(ROOT)}")
    log(f"Готово за {time.time() - start:.1f} с")


# --------------------------------------------------------------------------
# Сводный отчёт
# --------------------------------------------------------------------------
def build_summary(facts: dict) -> str:
    """Собирает отчёт reports/eda_summary.md с интерпретацией и рекомендациями."""
    desc = facts["desc"].set_index("feature")
    assoc = facts["assoc"]
    amt_cls = facts["amt_class"].set_index("class")
    out = facts["outliers"].set_index("feature")
    daily, hourly = facts["daily"], facts["hourly"]
    cats = facts["cat_table"]
    miss = facts["miss"].set_index("column")
    miss_groups = facts["miss_groups"]
    mvt = facts["miss_vs_target"]
    float_rate = facts["fraud_rate"]
    n_fraud = facts["n_fraud"]
    n_rows = facts["n_rows"]
    amt_d, log_d = desc.loc[AMT], desc.loc[AMT_LOG]
    legit, fraud = amt_cls.iloc[0], amt_cls.iloc[1]
    overall_pct = fmt_pct(float_rate)

    def cat_view(col: str) -> pd.DataFrame:
        sub = cats[cats["feature"] == col].sort_values("fraud_rate", ascending=False)
        sub = sub.assign(feature=col)
        return sub[["feature", "category", "n", "n_fraud", "fraud_rate",
                    "share_of_transactions"]]

    p: list[str] = []
    add = p.append

    add("# Шаги 3–4. EDA и анализ выбросов (IEEE-CIS Fraud Detection)")
    add("")
    add(f"> Отчёт сгенерирован скриптом `scripts/02_eda.py` (seed = {SEED}).")
    add(f"> Все числа посчитаны **только на train-выборке** "
        f"(`data/processed/train.parquet`: {fmt_int(n_rows)} строк × {facts['n_cols']} колонок, "
        f"из них {facts['n_features']} признаков). Тестовая выборка не открывалась — "
        f"утечки информации из test в EDA нет.")
    add(f"> Время выполнения скрипта: {facts['runtime']:.0f} с.")
    add("")

    # --- Что сделано ---
    add("## 0. Что посчитано")
    add("")
    add("| Раздел | Что посчитано | Артефакты |")
    add("|---|---|---|")
    add("| Дисбаланс классов | доли классов, соотношение | `figures/eda_class_balance.png` |")
    add("| Распределения | описательные статистики ключевых числовых признаков; "
        "сумма до/после log1p; ящики и плотности по классам | `eda_descriptive_stats.csv`, "
        "`eda_amount_by_class.csv`, `figures/eda_amount_dist.png`, "
        "`figures/eda_amount_by_fraud.png` |")
    add("| Время | число транзакций и доля мошенничеств по дням; доля по часу суток | "
        "`figures/eda_time_dynamics.png`, `figures/eda_fraud_rate_by_hour.png` |")
    add("| Категории | доля мошенничеств и объём по уровням | "
        "`eda_categorical_fraud_rates.csv`, `figures/eda_categorical_fraud_rate.png` |")
    add("| Связь с таргетом | point-biserial корреляция числовых признаков (топ-40) | "
        "`eda_target_associations.csv` |")
    add(f"| Корреляции | Spearman по подвыборке {fmt_int(CORR_SUBSAMPLE)} строк: "
        f"топ-{facts['n_top_pairs']} пар и все пары с |r| > {HIGH_CORR_THRESHOLD}; "
        "тепловая карта топ-28 признаков | `eda_correlations_top.csv`, "
        "`eda_correlations_high.csv`, `figures/eda_correlation_heatmap.png` |")
    add("| Пропуски | доля по колонкам, по группам, связь с таргетом | `eda_missing.csv`, "
        "`eda_missing_by_group.csv`, `eda_missing_vs_target.csv`, "
        "`figures/eda_missing.png`, `figures/eda_missingno.png` |")
    add("| Выбросы (шаг 4) | правило Тьюки (IQR), z-score, связь выбросов с isFraud | "
        "`eda_outliers.csv`, `figures/eda_outliers_boxplots.png` |")
    add("")

    # --- 1. Дисбаланс ---
    add("## 1. Дисбаланс классов")
    add("")
    add(f"- Мошеннических транзакций: **{fmt_int(n_fraud)} ({overall_pct})**, "
        f"легитимных: {fmt_int(facts['n_legit'])} ({fmt_pct(1 - float_rate)}).")
    add(f"- Соотношение классов: **{facts['imbalance']:.1f} : 1**.")
    add(f"- Accuracy «наивной» модели (всегда класс 0) = "
        f"{fmt_pct(1 - float_rate)} при recall = 0.00 и PR-AUC ≈ {overall_pct}.")
    add("")
    add("**Интерпретация.** Задача сильно несбалансирована. Accuracy здесь не "
        "критерий: модель, всегда предсказывающая «легитимно», получает "
        f"{fmt_pct(1 - float_rate)} accuracy, не найдя ни одного мошенничества. "
        "Поэтому основные метрики — **ROC-AUC** (оценивает ранжирование, "
        "не зависит от порога и от баланса классов) и **PR-AUC** (чувствительна "
        f"к дисбалансу: базовый уровень случайного классификатора ≈ {overall_pct}), "
        "а для интерпретации — precision/recall/F1 и матрица рассогласования при "
        "выбранном пороге. Стоимость ошибок асимметрична: пропуск мошенничества (FN) "
        "дороже ложной тревоги (FP), поэтому порог имеет смысл смещать в сторону "
        "полноты (recall), жертвуя частью точности.")
    add("")
    add("**Рекомендации.** Стратификация сплита уже выполнена (доли классов в train и "
        "test совпадают). Для шагов 9 и 11: настраивать порог по PR-кривой на train "
        "(внутри кросс-валидации), пробовать `class_weight='balanced'`; "
        "oversampling/SMOTE — только внутри train и только после сплита.")
    add("")

    # --- 2. Распределения ---
    add("## 2. Распределения и скошенность числовых признаков")
    add("")
    add("Фрагмент `eda_descriptive_stats.csv` (полная таблица — "
        f"{len(desc)} признаков, включая D1–D5, D15, C1–C14, dist1, id_01 и топ-5 "
        "V-признаков по связи с таргетом). `kurtosis` — избыточный эксцесс (0 у "
        "нормального распределения, > 0 — тяжёлые хвосты).")
    add("")
    show = desc.loc[[AMT, AMT_LOG, "TransactionDT", "D1", "D15", "C1", "C13", "dist1",
                     "id_01", *facts["v_top5"][:2]]]
    show = show.reset_index()[["feature", "count", "missing_share", "mean", "median", "std",
                               "min", "q25", "q75", "max", "skewness", "kurtosis"]]
    add(md_table(
        show,
        {"count": "int", "missing_share": "pct1", "mean": "num2", "median": "num2",
         "std": "num2", "min": "num2", "q25": "num2", "q75": "num2", "max": "num2",
         "skewness": ".2f", "kurtosis": ".1f"},
    ))
    add("")
    add(f"**`TransactionAmt`.** Среднее {amt_d['mean']:.1f} при медиане "
        f"{amt_d['median']:.1f}: распределение резко скошено вправо "
        f"(асимметрия {amt_d['skewness']:.2f}, эксцесс {amt_d['kurtosis']:.0f}). "
        f"75% транзакций — до {amt_d['q75']:.0f} у.е., при этом максимум "
        f"{amt_d['max']:.0f} у.е. Среднее «не про типичную транзакцию» — его "
        "сдвигают редкие крупные платежи, поэтому describe-статистики ниже "
        "приведены вместе с медианой и квартилями. Практический вывод: для "
        "методов, чувствительных к масштабу и форме расстояний (kNN, "
        "логистическая регрессия), сумму нужно логарифмировать.")
    add("")
    add(f"**`log1p(TransactionAmt)`.** После логарифмирования асимметрия падает "
        f"с {amt_d['skewness']:.2f} до {log_d['skewness']:.2f}, эксцесс — с "
        f"{amt_d['kurtosis']:.0f} до {log_d['kurtosis']:.2f}; распределение "
        f"становится почти симметричным (среднее {log_d['mean']:.2f} ≈ медиана "
        f"{log_d['median']:.2f}, диапазон {log_d['min']:.2f}…{log_d['max']:.2f}). "
        "Это подтверждает, что трансформация `log1p` снимает главную проблему "
        "суммы — тяжёлый правый хвост.")
    add("")
    add(f"**`TransactionDT`.** Монотонный счётчик времени в секундах: "
        f"{fmt_int(desc.loc['TransactionDT', 'min'])} … "
        f"{fmt_int(desc.loc['TransactionDT', 'max'])}, то есть "
        f"{desc.loc['TransactionDT', 'max'] / DAY_SECONDS:.0f} дней наблюдения. "
        "Как признак «в лоб» он бесполезен (монотонный тренд, модель будет "
        "экстраполировать), но из него получаются информативные производные: "
        "день, час суток, день недели (см. раздел 4).")
    add("")
    add(f"**`D1` (дней с первой транзакции карты).** Медиана "
        f"{desc.loc['D1', 'median']:.0f} дня, а 75-й процентиль — "
        f"{desc.loc['D1', 'q75']:.0f} дней (максимум "
        f"{desc.loc['D1', 'max']:.0f}): распределение бимодальное — либо карта "
        "совсем новая (0–3 дня), либо используется давно. Пропусков почти нет "
        f"({fmt_pct(desc.loc['D1', 'missing_share'])}), поэтому признак удобен "
        "для моделей.")
    add("")
    add(f"**`C1`…`C14` (счётчики).** У большинства счетчиков медиана 0–1, а "
        f"максимумы в тысячи (C1: {desc.loc['C1', 'max']:.0f}, C13: "
        f"{desc.loc['C13', 'max']:.0f}), асимметрия "
        f"{desc.loc['C1', 'skewness']:.0f}–{desc.loc['C3', 'skewness']:.0f}, "
        "эксцесс — сотни и тысячи. Это классические счётчики «сколько раз "
        "карта/адрес/устройство встречались в окне»: почти всегда мало, изредка "
        "очень много. Как показано в разделе 9, именно эти редкие большие "
        "значения сильнее всего связаны с мошенничеством.")
    add("")
    add(f"**`dist1`** заполнен только у {fmt_pct(1 - desc.loc['dist1', 'missing_share'], 1)} "
        f"строк, медиана {desc.loc['dist1', 'median']:.0f}, максимум "
        f"{desc.loc['dist1', 'max']:.0f}, асимметрия "
        f"{desc.loc['dist1', 'skewness']:.2f}. **`id_01`** есть только у "
        f"{fmt_pct(1 - desc.loc['id_01', 'missing_share'], 1)} строк (identity-блок), "
        f"значения от {desc.loc['id_01', 'min']:.0f} до {desc.loc['id_01', 'max']:.0f}; "
        "сам факт наличия значения информативен (раздел 8).")
    add("")
    add(f"**V-признаки** (топ-5 по |r| с таргетом: {', '.join(facts['v_top5'])}). "
        "Это агрегаты Vesta: медиана 1, максимум 20–55, пропуски 76–86%. "
        "Скошенность 11–16 — счётная природа; логарифмирование или "
        "бинаризация «значение > 1» делают распределение компактным.")
    add("")
    # --- 3. Сумма и класс ---
    add("## 3. Сумма транзакции и класс (fraud vs non-fraud)")
    add("")
    amt_tbl = facts["amt_class"].copy()
    add(md_table(
        amt_tbl[["class", "n_transactions", "amount_mean", "amount_median", "amount_q25",
                 "amount_q75", "amount_q99", "amount_max", "amount_skewness",
                 "log1p_amount_mean", "log1p_amount_median"]],
        {"n_transactions": "int", "amount_mean": "num2", "amount_median": ".2f",
         "amount_q25": ".2f", "amount_q75": ".2f", "amount_q99": ".2f", "amount_max": ".2f",
         "amount_skewness": ".2f", "log1p_amount_mean": ".3f", "log1p_amount_median": ".3f"},
    ))
    add("")
    r_amt = float(assoc.loc[assoc["feature"] == AMT, "point_biserial_r"].iloc[0])
    add(f"**Интерпретация.** Мошеннические транзакции в среднем немного крупнее "
        f"(медиана {fraud['amount_median']:.1f} против {legit['amount_median']:.1f} у.е., "
        f"среднее {fraud['amount_mean']:.1f} против {legit['amount_mean']:.1f}), но "
        f"распределения почти полностью перекрываются: point-biserial корреляция "
        f"суммы с таргетом всего r = {r_amt:.3f}. При этом у мошеннических "
        f"транзакций хвост легче (асимметрия {fraud['amount_skewness']:.2f} против "
        f"{legit['amount_skewness']:.2f}, максимум {fraud['amount_max']:.0f} против "
        f"{legit['amount_max']:.0f}): гигантские суммы характерны для легитимных "
        f"крупных покупок, а не для мошенничества. Нижний квартиль у мошенничества "
        f"ниже ({fraud['amount_q25']:.1f} против {legit['amount_q25']:.1f}) — "
        "характерны и «пробные» мелкие списания. "
        f"Распределение `log1p(TransactionAmt)` многомодально: на гистограмме видны "
        f"острые пики на повторяющихся суммах "
        f"({', '.join(f'{v:.1f}' for v in facts['freq_amounts'].index[:5])} у.е. — на топ-10 "
        f"таких значений приходится "
        f"{fmt_pct(float(facts['freq_amounts'].sum()) / n_rows, 1)} всех транзакций). "
        f"Доля мошенничеств на этих «частых» суммах — "
        f"{fmt_pct(facts['freq_amounts_fraud_rate'])} против {overall_pct} в среднем: "
        "типовые суммы скорее легитимны, мошенничество чаще встречается на "
        "«некруглых» значениях. Вывод: **сумма — слабый "
        "самостоятельный признак**; использовать её стоит в связке с другими "
        "(категории, счётчики C*, агрегаты V*) и обязательно в виде `log1p`.")
    add("")

    # --- 4. Время ---
    add("## 4. Временная динамика и час суток")
    add("")
    worst_day = int(daily["fraud_rate"].idxmax())
    best_day = int(daily["fraud_rate"].idxmin())
    add(f"- Дней наблюдения: **{daily.shape[0]}**; транзакций в день: "
        f"{fmt_int(daily['n'].min())} … {fmt_int(daily['n'].max())}.")
    add(f"- Доля мошенничеств по дням: от {fmt_pct(daily['fraud_rate'].min())} "
        f"(день {best_day}) до {fmt_pct(daily['fraud_rate'].max())} (день {worst_day}) "
        f"при средней {overall_pct} — разброс почти в 7 раз.")
    add(f"- На {facts['top_days_n']} самых «плохих» дней (10% периода) приходится "
        f"{fmt_pct(facts['top_days_fraud_share'], 1)} всех мошенничеств и "
        f"{fmt_pct(facts['top_days_volume_share'], 1)} всех транзакций.")
    add(f"- Корреляция между числом транзакций за день и долей мошенничеств: "
        f"r = {facts['daily_vol_rate_corr']:.2f} — в «тихие» дни доля мошенничеств выше.")
    add(f"- Час суток: максимум доли мошенничеств — {int(hourly['fraud_rate'].idxmax())}:00 "
        f"({fmt_pct(hourly['fraud_rate'].max())}), минимум — "
        f"{int(hourly['fraud_rate'].idxmin())}:00 ({fmt_pct(hourly['fraud_rate'].min())}).")
    add("")
    add("**Интерпретация.** Мошенническая активность распределена по времени "
        "неравномерно: есть дни с долей 1% и дни с долей 5–8%, то есть мошенники "
        "работают «волнами» (кампаниями). Отрицательная связь объёма и доли "
        "мошенничеств говорит о том, что всплески мошенничества не совпадают с "
        "пиками покупательской активности; отчасти это эффект знаменателя, но "
        "тот же паттерн виден и по часу суток (раздел ниже). Это означает, что "
        "случайный стратифицированный сплит (шаг 2) смешивает разные периоды, и "
        "метрики на test могут быть оптимистичнее реальных: в продакшене модель "
        "обучают на прошлом и проверяют на будущем. Для учебного сравнения моделей "
        "сплит оставлен случайным (как требует план), но этот эффект стоит помнить "
        "при интерпретации метрик и в финальном отчёте.")
    add("")
    add("По часу суток доля мошенничеств выше ночью и ранним утром (пик около "
        f"{int(hourly['fraud_rate'].idxmax())}:00) и ниже днём: ночные транзакции "
        f"аномальнее для владельца карты. При этом объём транзакций в час пика "
        f"минимален ({fmt_int(hourly.loc[hourly['fraud_rate'].idxmax(), 'n'])} против "
        f"{fmt_int(hourly['n'].max())} в самый загруженный час), то есть высокая "
        "доля fraud в утренние часы — это высокий риск на малочисленных "
        "транзакциях. Час суток стоит включить в признаки; для kNN и линейных "
        "моделей его лучше кодировать циклически (`sin`/`cos` от 2π·час/24), "
        "чтобы 23:00 и 00:00 были рядом, а не на противоположных концах шкалы.")
    add("")

    # --- 5. Категориальные ---
    add("## 5. Категориальные признаки: доля мошенничеств и объём")
    add("")
    cat_show = pd.concat([cat_view(col) for col in CATS_FOR_FIGURE], ignore_index=True)
    add(md_table(
        cat_show,
        {"n": "int", "n_fraud": "int", "fraud_rate": "pct", "share_of_transactions": "pct1"},
    ))
    add("")
    prod = cat_view("ProductCD").set_index("category")
    card6 = cat_view("card6").set_index("category")
    card4 = cat_view("card4").set_index("category")
    dev = cat_view("DeviceType").set_index("category")
    add(f"**Интерпретация.** Разброс по категориям очень большой, и он "
        f"содержательный, а не шумовой:")
    add(f"- **ProductCD**: тип C — {fmt_pct(prod.loc['C', 'fraud_rate'], 1)} мошенничества "
        f"против {fmt_pct(prod.loc['W', 'fraud_rate'], 1)} у самого массового W "
        f"({fmt_pct(prod.loc['W', 'share_of_transactions'], 1)} всех транзакций) — "
        f"разница в {prod.loc['C', 'fraud_rate'] / prod.loc['W', 'fraud_rate']:.1f} раза. "
        "Категория C (и в меньшей степени S, H, R) — зона повышенного риска.")
    add(f"- **card6**: кредитные карты ({fmt_pct(card6.loc['credit', 'fraud_rate'], 1)}) "
        f"рискованнее дебетовых ({fmt_pct(card6.loc['debit', 'fraud_rate'], 1)}) в "
        f"{card6.loc['credit', 'fraud_rate'] / card6.loc['debit', 'fraud_rate']:.1f} раза; "
        "редкие уровни «charge card» и «debit or credit» имеют единичный объём, "
        "по ним оценка доли ненадёжна (0 мошенничеств из 13 и 25 транзакций).")
    add(f"- **card4**: discover ({fmt_pct(card4.loc['discover', 'fraud_rate'], 1)}) "
        "заметно рискованнее visa/mastercard (≈3.4%).")
    add(f"- **DeviceType**: mobile ({fmt_pct(dev.loc['mobile', 'fraud_rate'], 1)}) "
        f"рискованнее desktop ({fmt_pct(dev.loc['desktop', 'fraud_rate'], 1)}), "
        f"а «{MISSING_LABEL}» — {fmt_pct(dev.loc[MISSING_LABEL, 'fraud_rate'], 1)}. "
        "Последнее — не случайный пропуск, а отсутствие записи в `train_identity.csv`: "
        "такие транзакции в 3.8 раза реже оказываются мошенническими (см. раздел 8).")
    add("")
    add("**Рекомендации для шага 6.** Признаки с малым числом уровней "
        "(ProductCD, card4, card6, DeviceType, M4 — 3–5 уровней) кодировать "
        "one-hot для kNN/линейных моделей и label encoding / нативными "
        "категориями для деревьев. Для высококардинальных (card1, P_emaildomain, "
        "id_31, addr1, DeviceInfo) — frequency/target encoding с кросс-валидацией "
        "внутри train (иначе target encoding переобучается). Пропуск кодировать "
        "отдельным уровнем «missing», а не модой: он несёт собственную информацию.")
    add("")

    # --- 6. Связь с таргетом ---
    add("## 6. Связь числовых признаков с таргетом (point-biserial)")
    add("")
    add("Полная таблица — `eda_target_associations.csv` (топ-40 по |r|). "
        "Point-biserial r — корреляция Пирсона между числовым признаком и "
        "бинарным `isFraud`, посчитанная по строкам без пропусков.")
    add("")
    add(md_table(
        assoc.head(12)[["feature", "point_biserial_r", "n_non_null", "missing_share",
                        "mean_fraud", "mean_nonfraud", "median_fraud", "median_nonfraud"]],
        {"point_biserial_r": ".3f", "n_non_null": "int", "missing_share": "pct1",
         "mean_fraud": ".2f", "mean_nonfraud": ".2f", "median_fraud": ".1f",
         "median_nonfraud": ".1f"},
    ))
    add("")
    non_v = assoc[~assoc["feature"].str.match(r"^V\d+$")].head(8)
    add("Лучшие **не-V** признаки: " + ", ".join(
        f"`{r.feature}` (r = {r.point_biserial_r:.3f})" for r in non_v.itertuples(index=False)) + ".")
    add("")
    add(f"**Интерпретация.** Среди первых 15 признаков по силе связи "
        f"{int(assoc.head(15)['feature'].str.match(r'^V\d+$').sum())} — V-признаки "
        f"(лидер V257: r = {assoc.iloc[0]['point_biserial_r']:.3f}): у мошеннических "
        f"транзакций их средние в "
        f"{(assoc.head(8)['mean_fraud'] / assoc.head(8)['mean_nonfraud']).min():.1f}–"
        f"{(assoc.head(8)['mean_fraud'] / assoc.head(8)['mean_nonfraud']).max():.1f} раза выше "
        f"({assoc.iloc[0]['mean_fraud']:.2f} против {assoc.iloc[0]['mean_nonfraud']:.2f}), "
        "а медиана сдвигается с 1 на 2. Это означает, что основной сигнал лежит "
        "в агрегатах Vesta, но именно у V-признаков больше всего пропусков "
        "(76–86%), поэтому при импутации важно сохранить индикатор пропуска — "
        "иначе часть сигнала потеряется.")
    add("")
    add("Отдельно отметим: `point_biserial_r` считается только по строкам, где "
        "значение есть, поэтому для признаков с высокой долей пропусков "
        "(V*, dist1, id_*) он **не учитывает** связь самого факта пропуска с "
        "мошенничеством. В разделе 8 показано, что эта связь сильная (например, "
        "V257: 2.3% fraud при пропуске против 7.8% при наличии значения), так что "
        "признаки с пропусками нужно рассматривать вместе с индикатором.")
    add("")
    # --- 7. Корреляции ---
    add("## 7. Корреляции между признаками (мультиколлинеарность)")
    add("")
    add(f"Ранговая корреляция Спирмена посчитана по подвыборке "
        f"{fmt_int(CORR_SUBSAMPLE)} строк (все {facts['n_numeric']} числовых признаков, "
        f"без TransactionID и isFraud; всего {fmt_int(facts['n_pairs'])} пар). "
        f"Spearman выбран, потому что большинство признаков сильно скошены и "
        f"имеют выбросы (раздел 2): ранговая корреляция к ним устойчива.")
    add("")
    add(f"Топ-10 пар (`eda_correlations_top.csv` — топ-{facts['n_top_pairs']}, "
        f"`eda_correlations_high.csv` — все пары с |r| > {HIGH_CORR_THRESHOLD}):")
    add("")
    add(md_table(
        facts["top_pairs"].head(10)[["feature_1", "feature_2", "spearman_r", "n_common"]],
        {"spearman_r": ".3f", "n_common": "int"},
    ))
    add("")
    add(f"**Интерпретация.** Из {fmt_int(facts['n_pairs'])} пар "
        f"**{fmt_int(facts['n_high'])}** имеют |r| > {HIGH_CORR_THRESHOLD}, из них "
        f"{fmt_int(facts['n_high_v'])} — пары внутри блока V* (всего V-признаков "
        f"{facts['v_cols_total']}). Блок V* — это сгенерированные Vesta агрегаты "
        "с сильной избыточностью: десятки признаков несут почти одну и ту же "
        "информацию. Последствия:")
    add("")
    add("- **kNN** (шаг 8) считает евклидово расстояние: группа из 20 почти "
        "одинаковых признаков получает в 20 раз больший вес, чем одиночный "
        "признак. Это искажает метрику соседства — коррелированные блоки нужно "
        "прореживать (шаг 12) или снижать размерность (PCA на стандартизованных "
        "признаках).")
    add("- **Линейные модели** теряют устойчивость коэффициентов "
        "(мультиколлинеарность), хотя качество прогноза падает мало.")
    add("- **Деревьям** (LightGBM/XGBoost/CatBoost) коррелированные признаки "
        "почти не мешают: они выбирают один из них наугад, но время обучения и "
        "объём памяти растут.")
    add("")
    add("Тепловая карта (`figures/eda_correlation_heatmap.png`) показывает "
        "корреляции топ-28 числовых признаков, отобранных по |r| с таргетом: "
        "видно, что V-признаки образуют плотные скоррелированные кластеры, а "
        f"связь с `isFraud` у них умеренная "
        f"({assoc.head(N_HEATMAP_FEATURES)['abs_r'].min():.2f}–"
        f"{assoc.head(N_HEATMAP_FEATURES)['abs_r'].max():.2f}) — ни один признак по "
        "отдельности не разделяет классы.")
    add("")

    # --- 8. Пропуски ---
    add("## 8. Пропуски в данных")
    add("")
    add("Полная таблица по колонкам — `eda_missing.csv`, разбивка по группам — "
        "`eda_missing_by_group.csv`.")
    add("")
    add(md_table(
        miss_groups,
        {"n_columns": "int", "mean_missing_share": "pct1",
         "median_missing_share": "pct1", "max_missing_share": "pct1"},
    ))
    add("")
    add(f"Колонок без пропусков: {int((facts['miss']['missing_share'] == 0).sum())}, "
        f"с долей > 50%: {facts['n_gt50']}, > 80%: {facts['n_gt80']}, "
        f"> 90%: {facts['n_gt90']}, с 100% пропусков: "
        f"{int((facts['miss']['missing_share'] == 1.0).sum())}.")
    add("")
    drop_cols = facts["miss"][facts["miss"]["missing_share"] > 0.9]
    add(f"Колонки с долей пропусков > 90% ({len(drop_cols)}): " +
        ", ".join(f"`{c}` ({fmt_pct(float(miss.loc[c, 'missing_share']), 1)})"
                  for c in drop_cols["column"]) + ".")
    add("")
    top_missing = facts["miss"].head(10)
    add("Топ-10 по доле пропусков: " +
        ", ".join(f"`{r.column}` ({fmt_pct(float(r.missing_share), 1)})"
                  for r in top_missing.itertuples(index=False)) + ".")
    add("")
    add("**Связь пропусков с таргетом** (`eda_missing_vs_target.csv`):")
    add("")
    add(md_table(
        mvt,
        {"n_rows": "int", "n_fraud": "int", "fraud_rate": "pct",
         "delta_pp_vs_overall": ".2f"},
    ))
    add("")
    mvt_idx = mvt.set_index(["feature", "condition"])["fraud_rate"]
    has0 = float(mvt_idx.loc[("has_identity", "has_identity=0")])
    has1 = float(mvt_idx.loc[("has_identity", "has_identity=1")])
    add(f"**Интерпретация.** Пропуски в этом датасете **не случайны (MNAR)**. "
        f"Признаки identity-блока (id_*, Device*, часть V* и dist*) отсутствуют "
        f"у ~75.6% строк просто потому, что для этих транзакций нет записи в "
        f"`train_identity.csv` (объединение left join). Это самостоятельный "
        f"признак: `has_identity=1` → {fmt_pct(has1)} мошенничеств, "
        f"`has_identity=0` → {fmt_pct(has0)}, разница в "
        f"{has1 / has0:.1f} раза. Аналогично для отдельных признаков:")
    add("")
    add(f"- `D1`: пропуск → {fmt_pct(float(mvt_idx.loc[('D1', 'пропуск')]))} fraud "
        f"против {fmt_pct(float(mvt_idx.loc[('D1', 'значение есть')]))} при наличии "
        "значения — пропуск в D1 практически не связан с таргетом (всего 0.2% строк).")
    if ("C1", "пропуск") in mvt_idx.index:
        add(f"- `C1`: пропуск → {fmt_pct(float(mvt_idx.loc[('C1', 'пропуск')]))} fraud.")
    else:
        add("- `C1`: пропусков нет вообще (0%), поэтому индикатор пропуска для C1 "
            "не нужен.")
    for col in facts["v_top5"][:1] + ["dist1"]:
        if (col, "пропуск") in mvt_idx.index:
            r_miss = float(mvt_idx.loc[(col, "пропуск")])
            r_has = float(mvt_idx.loc[(col, "значение есть")])
            if r_miss >= r_has:
                ratio = f"в {r_miss / r_has:.1f} раза выше"
            else:
                ratio = f"в {r_has / r_miss:.1f} раза **ниже**"
            add(f"- `{col}`: пропуск → {fmt_pct(r_miss)} fraud против {fmt_pct(r_has)} "
                f"при наличии значения (при пропуске доля {ratio}).")
    add("")
    add("Практический вывод: **пропуск — это информация, а не «отсутствие "
        "информации»**. Заполнение пропусков одной медианой без индикатора "
        "уничтожит часть сигнала; удаление строк с пропусками невозможно "
        "(у 76% строк нет identity-блока, у 43% в среднем пропущены V-признаки).")
    add("")

    # --- 9. Выбросы ---
    add("## 9. Выбросы (шаг 4)")
    add("")
    add("Правило Тьюки: выброс — значение вне `[Q1 - 1.5·IQR; Q3 + 1.5·IQR]`. "
        f"Полная таблица — `eda_outliers.csv` ({len(out)} признаков: TransactionAmt, "
        "log1p(TransactionAmt), D1–D5, D10, D11, D15, C1–C14, dist1, id_01 и "
        f"топ-{N_TOP_V_OUTLIERS} V-признаков по |r| с таргетом).")
    add("")
    out_show = out.loc[[AMT, AMT_LOG, "D1", "D3", "D5", "D15", "C1", "C4", "C7", "C13",
                        "dist1", "id_01", *facts["v_top5"][:2]]]
    out_show = out_show.reset_index()
    add(md_table(
        out_show[["feature", "lower_bound", "upper_bound", "min", "max", "share_outliers",
                  "share_above_upper", "share_z_gt_3", "fraud_rate_outliers",
                  "fraud_rate_non_outliers", "fraud_rate_above_q99"]],
        {"lower_bound": ".1f", "upper_bound": ".1f", "min": ".1f", "max": ".1f",
         "share_outliers": "pct1", "share_above_upper": "pct1", "share_z_gt_3": "pct1",
         "fraud_rate_outliers": "pct", "fraud_rate_non_outliers": "pct",
         "fraud_rate_above_q99": "pct"},
    ))
    add("")
    a = out.loc[AMT]
    c4 = out.loc["C4"]
    c7 = out.loc["C7"]
    d1 = out.loc["D1"]
    v244 = out.loc["V244"]
    add(f"**`TransactionAmt`.** Верхняя граница Тьюки — {a['upper_bound']:.1f} у.е., "
        f"выше неё лежит {fmt_pct(a['share_above_upper'], 1)} транзакций (нижняя "
        f"граница {a['lower_bound']:.1f} отрицательна, поэтому «малых» выбросов нет). "
        f"Доля мошенничеств среди этих «выбросов» — {fmt_pct(a['fraud_rate_outliers'])} "
        f"против {fmt_pct(a['fraud_rate_non_outliers'])} у остальных, то есть в "
        f"{a['fraud_rate_outliers'] / a['fraud_rate_non_outliers']:.1f} раза выше. "
        f"Но в крайнем хвосте картина обратная: среди 1% самых крупных сумм "
        f"(> {facts['amt_q99']:.0f} у.е., 99-й процентиль) доля мошенничеств всего "
        f"{fmt_pct(a['fraud_rate_above_q99'])} — ниже средней. Иными словами, "
        "повышенный риск связан с «средне-крупными» суммами (250–1100 у.е.), а "
        "экстремальные суммы в десятки тысяч — это реальные крупные легитимные "
        "покупки, а не ошибки ввода.")
    add("")
    add("**Это ошибки или реальные события?** Проверка показывает, что выбросы в "
        "датасете — **реальные редкие события, а не ошибки**:")
    c_out = out.loc[C_COLS]
    c_active = ["C1", "C2", "C4", "C6", "C7", "C8", "C10", "C11", "C12"]
    c_act = out.loc[c_active]
    c_flat = [c for c in C_COLS if c not in c_active]
    c_fl = out.loc[c_flat]
    add(f"- `C1`–`C14` — счётчики активности. У большинства из них IQR = 0 "
        f"(Q1 = Q3 = 0), поэтому правило Тьюки вырождается: «выбросом» становится "
        f"любое ненулевое значение (доля от {fmt_pct(c_out['share_outliers'].min(), 1)} "
        f"до {fmt_pct(c_out['share_outliers'].max(), 1)}). Для «вспыхивающих» "
        f"счётчиков ({', '.join(c_active)}) доля мошенничеств среди «выбросов» "
        f"составляет {fmt_pct(c_act['fraud_rate_outliers'].min())}–"
        f"{fmt_pct(c_act['fraud_rate_outliers'].max())} против "
        f"{fmt_pct(c_act['fraud_rate_non_outliers'].min())}–"
        f"{fmt_pct(c_act['fraud_rate_non_outliers'].max())} у остальных, а выше "
        f"99-го процентиля достигает {fmt_pct(c4['fraud_rate_above_q99'])} (C4) и "
        f"{fmt_pct(c7['fraud_rate_above_q99'])} (C7) — "
        f"в {c7['fraud_rate_above_q99'] / float_rate:.0f} раз выше средней. Клиппинг "
        "или удаление таких значений уничтожил бы сильнейший сигнал мошенничества "
        "(карта/адрес, «засветившиеся» в сотнях транзакций). При этом у «плоских» "
        f"счётчиков ({', '.join(c_flat)}) правило Тьюки, наоборот, помечает "
        f"выбросом редкие ненулевые значения, и доля мошенничеств там "
        f"{fmt_pct(c_fl['fraud_rate_outliers'].min())}–"
        f"{fmt_pct(c_fl['fraud_rate_outliers'].max())} — связи с мошенничеством нет "
        "или она отрицательная: ещё один аргумент против механического удаления "
        "«выбросов» по IQR.")
    add(f"- `D1`–`D15` — «возраст» карты/адреса в днях. Выбросы D1 "
        f"(> {d1['upper_bound']:.0f} дней) — это давние клиенты: доля мошенничеств "
        f"среди них {fmt_pct(d1['fraud_rate_outliers'])} против "
        f"{fmt_pct(d1['fraud_rate_non_outliers'])} у остальных, то есть **ниже**. "
        "Отрицательные значения (D15 min = "
        f"{desc.loc['D15', 'min']:.0f}, D4 min = {desc.loc['D4', 'min']:.0f}) — не "
        "ошибки, а смысл признака (разность дат между связанными транзакциями).")
    v_max = out.loc[facts["v_top20"]].sort_values("fraud_rate_outliers", ascending=False).iloc[0]
    v_max_name = out.loc[facts["v_top20"]]["fraud_rate_outliers"].idxmax()
    add(f"- `V*` — агрегаты Vesta: граница Тьюки вырождается в 1, «выбросы» — "
        f"значения > 1 ({fmt_pct(v244['share_outliers'], 1)} у V244); доля "
        f"мошенничеств среди них {fmt_pct(v244['fraud_rate_outliers'])} против "
        f"{fmt_pct(v244['fraud_rate_non_outliers'])}, а у `{v_max_name}` достигает "
        f"{fmt_pct(v_max['fraud_rate_outliers'], 1)}. Это редкие «ненулевые "
        "агрегаты» — сигнал, а не шум.")
    add(f"- `id_01` — выбросы это значения ниже {out.loc['id_01', 'lower_bound']:.1f} "
        f"(до {desc.loc['id_01', 'min']:.0f}): доля мошенничеств "
        f"{fmt_pct(out.loc['id_01', 'fraud_rate_outliers'])} против "
        f"{fmt_pct(out.loc['id_01', 'fraud_rate_non_outliers'])}.")
    add("")
    add(f"**Решение для шага 4 (не удалять выбросы без обоснования).**")
    add("")
    add("1. Строки-выбросы **не удаляем**: они составляют 10–25% выборки и несут "
        "информацию о мошенничестве; удаление исказит баланс классов и лишит "
        "модель сигнала.")
    add(f"2. `TransactionAmt` → `log1p` (асимметрия {amt_d['skewness']:.2f} → "
        f"{log_d['skewness']:.2f}). Дополнительно, только для kNN и линейных "
        f"моделей, допустим клиппинг по квантилю 99.9% (значение "
        f"{facts['amt_clip_q999']:.0f} у.е., fit на train) — он срежет ~"
        f"{fmt_pct(1 - 0.999)} строк с экстремальными суммами и стабилизирует "
        "расстояния. Для деревьев клиппинг не нужен.")
    add("3. `C*`, `V*` (счётчики) — не клиппировать; при желании `log1p` для "
        "счётчиков, но проверять качество: хвосты здесь информативны.")
    add("4. `D*`, `dist1` — оставить как есть; выбросы реальны и не связаны с "
        "ошибками.")
    add("5. Отрицательные значения D-признаков не «чинить»: это часть семантики.")
    add("")
    # --- 10. Рекомендации ---
    add("## 10. Рекомендации для шагов 4–7")
    add("")
    add("**Шаг 4 (выбросы).** Не удалять строки и не клиппировать счётчики; "
        "`TransactionAmt` → `log1p`; клиппинг по 99.9-му процентилю "
        f"({facts['amt_clip_q999']:.0f} у.е.) — только как опция для kNN/линейных "
        "моделей и только с fit на train. Деревьям преобразования не нужны.")
    add("")
    add(f"**Шаг 5 (пропуски).** (а) Колонки с > 90% пропусков "
        f"({len(drop_cols)} шт.: {', '.join('`' + c + '`' for c in drop_cols['column'])}) "
        "— удалить: информации в них < 10% строк, а индикатор пропуска для них "
        "почти константа и дублирует `has_identity`. (б) Колонки identity-блока и "
        "V* с 40–90% пропусков — оставить: медиана (или -999) + **бинарный "
        "индикатор пропуска**. (в) Категориальные — отдельный уровень «missing» "
        "(он информативен: раздел 5). (г) `C*` не требуют импутации вовсе "
        "(пропусков нет). (д) Всё, что оценивается (медианы, моды, доли), "
        "считать только на train и применять к test.")
    add("")
    card_cols = ["ProductCD", "card4", "card6", "DeviceType", "M4", "card1", "card2",
                 "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
                 "id_31", "id_33", "DeviceInfo"]
    card_info = ", ".join(f"`{c}` ({fmt_int(float(miss.loc[c, 'n_unique']))})"
                          for c in card_cols if c in miss.index)
    add("**Шаг 6 (категориальные признаки).** Кардинальность: " + card_info + ".")
    add("")
    add("- низкая кардинальность (ProductCD, card4, card6, DeviceType, M4, M1–M9): "
        "one-hot для kNN и логистической регрессии, label encoding или нативные "
        "категории для деревьев;")
    add("- высокая кардинальность (card1, card2, card3, card5, addr1, addr2, "
        "P_emaildomain, R_emaildomain, id_31, DeviceInfo, id_33): "
        "frequency encoding (доля строк с данным уровнем, fit на train) и/или "
        "target encoding с кросс-валидацией внутри train; one-hot для них "
        "непригоден (сотни–тысячи уровней);")
    add("- `has_identity` и индикаторы пропусков сохранить как отдельные "
        "бинарные признаки;")
    add("- `TransactionDT` заменить производными: день, час суток (sin/cos), "
        "день недели; сам счётчик как признак не использовать.")
    add("")
    add("**Шаг 7 (нормализация).** Для kNN и логистической регрессии — "
        "обязательно: сначала `log1p` для `TransactionAmt` и счётчиков `C*`/`V*`, "
        "затем `StandardScaler` (fit только на train). Из-за тяжёлых хвостов "
        "разумной альтернативой/дополнением является `RobustScaler` (медиана и "
        "IQR вместо среднего и σ), а для kNN — ограничение размерности (PCA или "
        "отбор признаков), поскольку 472 тыс. строк × 435 признаков делают kNN "
        "на полной выборке вычислительно недоступным. Деревьям (LightGBM, "
        "XGBoost, CatBoost) нормализация не требуется — они инвариантны к "
        "монотонным преобразованиям шкалы; достаточно `log1p` для суммы и "
        "корректной обработки пропусков.")
    add("")

    # --- 11. Ограничения ---
    add("## 11. Ограничения анализа")
    add("")
    add(f"- Ранговые корреляции посчитаны на подвыборке {fmt_int(CORR_SUBSAMPLE)} "
        "строк: стандартная ошибка оценки r ≈ 1/√n ≈ 0.005, порядок пар и вывод "
        "о блоках V* устойчивы, но точные значения r на полной выборке могут "
        "отличаться в третьем знаке.")
    add("- `point_biserial_r` и статистики по классам считаются по строкам без "
        "пропусков, поэтому для признаков с большой долей пропусков они "
        "описывают только «видимую» часть распределения; связь самого факта "
        "пропуска с таргетом вынесена в раздел 8.")
    add("- Сплит train/test случайный, а доля мошенничеств по дням меняется в "
        "7 раз (раздел 4): на практике дрейф во времени сделал бы оценку "
        "качества на будущем пессимистичнее. В финальном отчёте это стоит "
        "упомянуть как ограничение.")
    add("- В EDA не использовалась тестовая выборка: все выводы и пороги "
        "(медианы, индикаторы, клиппинг) должны вычисляться на train.")
    add("")
    add("---")
    add("")
    add(f"*Время выполнения `scripts/02_eda.py`: {facts['runtime']:.1f} с. "
        f"Seed = {SEED}; все случайные подвыборки воспроизводимы.*")
    return "\n".join(p) + "\n"


if __name__ == "__main__":
    main()
