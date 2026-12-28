"""Генерация презентации (доклада) по результатам лабораторных 3–4.

Создаёт:
- reports/presentation/slides.pdf — 14 слайдов 16:9 (все числа берутся из
  сохранённых артефактов reports/*.csv, *.json и графиков reports/figures/);
- /tmp/slides_preview/slide_XX.png — превью слайдов (для визуальной проверки).

Запуск: .venv/bin/python scripts/09_presentation.py
"""

from __future__ import annotations

import json
import sys
import textwrap
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

FIG = REPORTS_DIR / "figures"
OUT_DIR = REPORTS_DIR / "presentation"
PREVIEW_DIR = Path("/tmp/slides_preview")

SLIDE_W, SLIDE_H = 13.333, 7.5
NAVY = "#1f3864"
ACCENT = "#2e75b6"
TEXT = "#222222"
GRAY = "#6b6b6b"
LIGHT = "#f2f5fa"
GREEN = "#2e7d32"
RED = "#c0392b"


# ------------------------------------------------------------ загрузка чисел ---
def load_numbers() -> dict:
    n: dict = {}
    split = json.loads((PROCESSED_DIR / "split_meta.json").read_text(encoding="utf-8"))
    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    n["split"] = split
    n["meta"] = meta
    n["n_total"] = split["n_train"] + split["n_test"]
    n["n_train"], n["n_test"] = split["n_train"], split["n_test"]
    n["d_total"] = split["n_features_total"]

    cols = pd.read_csv(REPORTS_DIR / "column_summary.csv")
    cols = cols[~cols["column"].isin(["TransactionID", "isFraud"])]
    n["n_num"] = int(cols["dtype"].str.contains("int|float").sum())
    n["n_str"] = int((~cols["dtype"].str.contains("int|float")).sum())

    miss = pd.read_csv(REPORTS_DIR / "eda_missing.csv")
    miss = miss[~miss["column"].isin(["TransactionID", "isFraud"])]
    n["miss_n_cols"] = int((miss["missing_share"] > 0).sum())
    n["miss_mean"] = float(miss["missing_share"].mean())
    n["miss_gt50"] = int((miss["missing_share"] > 0.5).sum())
    n["miss_gt80"] = int((miss["missing_share"] > 0.8).sum())
    n["miss_gt90"] = int((miss["missing_share"] > 0.9).sum())
    n["miss_max_col"] = str(miss.loc[miss["missing_share"].idxmax(), "column"])
    n["miss_max"] = float(miss["missing_share"].max())

    mvt = pd.read_csv(REPORTS_DIR / "eda_missing_vs_target.csv")
    hi = mvt[mvt["feature"] == "has_identity"].set_index("condition")["fraud_rate"]
    n["fraud_has_id_1"] = float(hi["has_identity=1"])
    n["fraud_has_id_0"] = float(hi["has_identity=0"])
    n["share_has_id"] = float(
        mvt.loc[mvt["condition"] == "has_identity=1", "n_rows"].iloc[0] / n["n_train"]
    )

    desc = pd.read_csv(REPORTS_DIR / "eda_descriptive_stats.csv").set_index("feature")
    n["amt"] = desc.loc["TransactionAmt"].to_dict()
    n["amt_log"] = desc.loc["TransactionAmt_log1p"].to_dict()

    outl = pd.read_csv(REPORTS_DIR / "eda_outliers.csv").set_index("feature")
    n["amt_outl"] = outl.loc["TransactionAmt"].to_dict()

    corr_high = pd.read_csv(REPORTS_DIR / "eda_correlations_high.csv")
    n["corr_high_n"] = int(len(corr_high))
    n["corr_high_v"] = int((corr_high["feature_1"].str.startswith("V")
                            & corr_high["feature_2"].str.startswith("V")).sum())
    n["corr_top"] = corr_high.head(6)[["feature_1", "feature_2", "spearman_r"]].values.tolist()

    assoc = pd.read_csv(REPORTS_DIR / "eda_target_associations.csv")
    n["assoc_top"] = assoc.head(3)[["feature", "point_biserial_r"]].values.tolist()
    non_v = assoc[~assoc["feature"].str.startswith("V")]
    n["assoc_best_non_v"] = non_v.head(3)[["feature", "point_biserial_r"]].values.tolist()

    # модели (шаг 10)
    mc = pd.read_csv(REPORTS_DIR / "models_comparison.csv")
    n["models_test"] = mc[mc["split"] == "test"].set_index("model")
    cm = pd.read_csv(REPORTS_DIR / "models_confusion_matrices.csv")
    n["cm_test"] = cm[cm["split"] == "test"].set_index("model")
    imp = pd.read_csv(REPORTS_DIR / "models_lightgbm_importance.csv")
    n["lgb_top"] = imp.head(8)[["feature", "gain_share"]].values.tolist()

    # kNN (шаг 9)
    n["knn"] = json.loads((REPORTS_DIR / "knn_best.json").read_text(encoding="utf-8"))

    # дисбаланс (шаг 11)
    n["imb"] = json.loads((REPORTS_DIR / "imbalance_best.json").read_text(encoding="utf-8"))
    imb_cmp = pd.read_csv(REPORTS_DIR / "imbalance_comparison.csv")
    n["imb_cmp"] = imb_cmp
    n["imb_by"] = imb_cmp.set_index(["approach", "model"])

    # коррелированные признаки (шаг 12)
    n["corr"] = json.loads((REPORTS_DIR / "corr_best.json").read_text(encoding="utf-8"))
    cc = pd.read_csv(REPORTS_DIR / "corr_comparison.csv").drop_duplicates(["model", "variant"], keep="last")
    n["corr_cmp"] = cc.set_index(["model", "variant"])

    # кластеризация (лаб. 4)
    n["cl_best"] = json.loads((REPORTS_DIR / "clustering_best.json").read_text(encoding="utf-8"))
    n["cl_label"] = pd.read_csv(REPORTS_DIR / "clustering_label_metrics.csv")
    n["cl_det"] = pd.read_csv(REPORTS_DIR / "clustering_detection_metrics.csv")
    n["cl_fraud"] = pd.read_csv(REPORTS_DIR / "clustering_cluster_fraud_rates.csv")
    n["cl_prof"] = pd.read_csv(REPORTS_DIR / "clustering_cluster_profiles.csv")
    n["cl_robust"] = pd.read_csv(REPORTS_DIR / "clustering_no_y_selection_check.csv")
    return n


N = load_numbers()


# ---------------------------------------------------------------- стиль ---
@lru_cache(maxsize=8)
def _font_prop(weight: str) -> FontProperties:
    return FontProperties(family="DejaVu Sans", weight=weight)


def text_width_in(text: str, fontsize: float, weight: str = "normal") -> float:
    """Ширина строки в дюймах (точное измерение шрифта DejaVu Sans)."""
    if not text:
        return 0.0
    tp = TextPath((0, 0), text, size=fontsize, prop=_font_prop(weight))
    return float(tp.get_extents().width) / 72.0


def wrap_to_width(text: str, max_width_in: float, fontsize: float,
                  weight: str = "normal") -> str:
    """Переносит текст по словам так, чтобы каждая строка влезала в max_width_in."""
    words = text.split()
    if not words:
        return ""
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if not cur or text_width_in(cand, fontsize, weight) <= max_width_in:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def new_slide(title: str, subtitle: str | None, num: int):
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), dpi=120)
    fig.patch.set_facecolor("white")
    fig.patches.append(Rectangle((0.0, 0.885), 1.0, 0.115, transform=fig.transFigure,
                                 facecolor=NAVY, edgecolor="none", zorder=0))
    fig.patches.append(Rectangle((0.0, 0.885), 0.012, 0.115, transform=fig.transFigure,
                                 facecolor="#f2b134", edgecolor="none", zorder=1))
    fig.text(0.028, 0.955, title, color="white", fontsize=20, fontweight="bold", va="center")
    if subtitle:
        fig.text(0.028, 0.915, subtitle, color="#c9d6ea", fontsize=11, va="center")
    fig.text(0.028, 0.018, "МО-3 · IEEE-CIS Fraud Detection · лабораторные 3–4",
             color="#8a8a8a", fontsize=8.5, va="center")
    fig.text(0.972, 0.018, f"{num} / 14", color="#8a8a8a", fontsize=9, ha="right", va="center")
    return fig


def add_block(fig, x: float, y_top: float, heading: str, text: str, width_frac: float,
              fontsize: float = 11.0, heading_size: float = 12.5,
              heading_color: str = ACCENT, text_color: str = TEXT,
              gap: float = 0.016, bold_text: bool = False) -> float:
    """Добавляет блок «заголовок + абзац» с переносом строк; возвращает новый y (top)."""
    max_w_in = width_frac * SLIDE_W - 0.05
    wrapped = wrap_to_width(text, max_w_in, fontsize) if text else ""
    n_text = wrapped.count("\n") + 1 if wrapped else 0
    lh = fontsize * 1.36 / 72.0 / SLIDE_H
    hh = heading_size * 1.36 / 72.0 / SLIDE_H
    y = y_top
    if heading:
        fig.text(x, y, heading, fontsize=heading_size, fontweight="bold",
                 color=heading_color, va="top")
        y -= hh + 0.004
    if wrapped:
        fig.text(x, y, wrapped, fontsize=fontsize, color=text_color, va="top",
                 linespacing=1.32, fontweight=("bold" if bold_text else "normal"))
        y -= n_text * lh
    return y - gap


def add_bullets(fig, x: float, y_top: float, items: list[str], width_frac: float,
                fontsize: float = 10.8, bullet_color: str = ACCENT,
                gap: float = 0.012, line_gap: float = 0.004) -> float:
    """Список пунктов «• текст» с переносом строк."""
    max_w_in = (width_frac - 0.018) * SLIDE_W - 0.05
    lh = fontsize * 1.34 / 72.0 / SLIDE_H
    y = y_top
    for item in items:
        wrapped = wrap_to_width(item, max_w_in, fontsize)
        n_lines = wrapped.count("\n") + 1
        fig.text(x, y, "•", fontsize=fontsize + 1, color=bullet_color,
                 fontweight="bold", va="top")
        fig.text(x + 0.018, y, wrapped, fontsize=fontsize, color=TEXT, va="top",
                 linespacing=1.30)
        y -= n_lines * lh + line_gap + gap
    return y


def add_image(fig, name: str, left: float, top: float, width_frac: float,
              caption: str | None = None, max_height_frac: float | None = None) -> float:
    """Вставляет PNG из reports/figures по ширине (с сохранением пропорций).

    Возвращает нижнюю границу изображения (fig fraction).
    """
    img = plt.imread(FIG / name)
    h_px, w_px = img.shape[:2]
    height = width_frac * SLIDE_W * (h_px / w_px) / SLIDE_H
    if max_height_frac is not None and height > max_height_frac:
        height = max_height_frac
        width_frac = height * SLIDE_H * (w_px / h_px) / SLIDE_W
    bottom = top - height
    ax = fig.add_axes([left, bottom, width_frac, height])
    ax.imshow(img)
    ax.axis("off")
    if caption:
        fig.text(left + width_frac / 2, bottom - 0.012, caption, fontsize=8.8,
                 color=GRAY, ha="center", va="top")
        bottom -= 0.03
    return bottom


def add_table(fig, header: list[str], rows: list[list[str]], left: float, top: float,
              width: float, col_widths: list[float] | None = None,
              fontsize: float = 9.3, header_fontsize: float = 9.5,
              row_h: float = 0.043, highlight_rows: set[int] | None = None,
              highlight_color: str = "#fff1c9") -> float:
    """Рисует таблицу; возвращает нижнюю границу."""
    n_rows = len(rows) + 1
    height = row_h * n_rows
    ax = fig.add_axes([left, top - height, width, height])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n_rows)
    ax.axis("off")
    if col_widths is None:
        col_widths = [1.0 / len(header)] * len(header)
    xs = np.concatenate([[0.0], np.cumsum(col_widths)])
    ax.add_patch(Rectangle((0, n_rows - 1), 1, 1, facecolor=NAVY,
                           edgecolor="white", linewidth=0.6))
    for j, htxt in enumerate(header):
        ax.text((xs[j] + xs[j + 1]) / 2, n_rows - 0.5, htxt, ha="center", va="center",
                color="white", fontsize=header_fontsize, fontweight="bold")
    for i, row in enumerate(rows):
        y = n_rows - 2 - i
        fc = highlight_color if (highlight_rows and i in highlight_rows) else (
            LIGHT if i % 2 == 0 else "white")
        ax.add_patch(Rectangle((0, y), 1, 1, facecolor=fc, edgecolor="#cfd6e0",
                               linewidth=0.5))
        for j, val in enumerate(row):
            ax.text((xs[j] + xs[j + 1]) / 2, y + 0.5, str(val), ha="center", va="center",
                    fontsize=fontsize, color=TEXT)
    for xv in xs[1:-1]:
        ax.plot([xv, xv], [0, n_rows], color="#cfd6e0", linewidth=0.5)
    return top - height


def pct(v: float, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f}%"


def f3(v: float) -> str:
    return f"{v:.3f}"


def f4(v: float) -> str:
    return f"{v:.4f}"


def make_missing_summary_figure() -> str:
    """Компактный слайд-график пропусков: гистограмма долей + средние по группам."""
    miss = pd.read_csv(REPORTS_DIR / "eda_missing.csv")
    miss = miss[~miss["column"].isin(["TransactionID", "isFraud"])]
    grp = pd.read_csv(REPORTS_DIR / "eda_missing_by_group.csv").sort_values(
        "mean_missing_share")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=130)
    ax = axes[0]
    ax.hist(miss["missing_share"] * 100, bins=20, color="#4c72b0", edgecolor="white")
    mean_pct = miss["missing_share"].mean() * 100
    ax.axvline(mean_pct, color="#c44e52", linestyle="--", linewidth=1.4,
               label=f"среднее = {mean_pct:.1f}%")
    ax.set_xlabel("Доля пропусков в колонке, %")
    ax.set_ylabel("Число колонок")
    ax.set_title("Распределение доли пропусков\n(433 признака, train)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.97, 0.95, f">50%: {(miss['missing_share'] > 0.5).sum()} колонок\n"
                        f">80%: {(miss['missing_share'] > 0.8).sum()} колонок",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff6e0", edgecolor="#e0c080"))
    ax = axes[1]
    y = np.arange(len(grp))
    ax.barh(y, grp["mean_missing_share"] * 100, color="#55a868")
    for yi, v, nc in zip(y, grp["mean_missing_share"] * 100, grp["n_columns"]):
        ax.text(v + 1.5, yi, f"{v:.0f}% ({nc})", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(grp["group"], fontsize=8)
    ax.set_xlabel("Средняя доля пропусков, %")
    ax.set_xlim(0, 108)
    ax.set_title("Средняя доля пропусков по группам\n(в скобках — число колонок)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = FIG / "pres_missing_summary.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out.name


# ============================================================== СЛАЙДЫ ===
def slide_01():
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), dpi=120)
    fig.patches.append(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                                 facecolor=NAVY, edgecolor="none", zorder=0))
    fig.patches.append(Rectangle((0.07, 0.60), 0.008, 0.29, transform=fig.transFigure,
                                 facecolor="#f2b134", edgecolor="none", zorder=1))
    fig.text(0.10, 0.82, "IEEE-CIS Fraud Detection:", fontsize=36, color="white",
             fontweight="bold", va="center")
    fig.text(0.10, 0.735, "классификация мошеннических транзакций", fontsize=28,
             color="white", fontweight="bold", va="center")
    fig.text(0.10, 0.665, "и кластеризация без учителя", fontsize=28, color="#c9d6ea",
             va="center")
    fig.text(0.10, 0.545, "Учебный проект по курсу «Машинное обучение» (МО-3) · "
             "лабораторные 3–4", fontsize=15, color="#e8eef7", va="center")
    items = [
        "Данные: Kaggle IEEE-CIS Fraud Detection — "
        + f"{N['n_total']:,}".replace(",", " ")
        + f" транзакций, {N['d_total']} признака, 2 класса "
        + f"(fraud {pct(N['split']['train_fraud_rate'], 2)})",
        "Классификация: kNN, LogisticRegression, ExtraTrees, LightGBM, XGBoost, CatBoost; "
        "кластеризация: KMeans, GaussianMixture, DBSCAN",
        "Стек: Python 3.12, scikit-learn 1.10, LightGBM 4.7, XGBoost 3.5, CatBoost 1.2, "
        "FAISS; seed = 42; GPU NVIDIA RTX 3060",
    ]
    y = 0.44
    for it in items:
        fig.text(0.10, y, "•", fontsize=13, color="#f2b134", fontweight="bold", va="top")
        fig.text(0.125, y, textwrap.fill(it, width=92), fontsize=13, color="#e8eef7",
                 va="top", linespacing=1.35)
        y -= 0.075
    fig.text(0.10, 0.075, "Репозиторий: ml_3_hw · ветка presentation · отчёты: "
             "reports/REPORT.md, reports/clustering_summary.md, reports/presentation/doklad.md",
             fontsize=9.5, color="#9fb3d1", va="center")
    return fig


def slide_02():
    fig = new_slide("Задача, объём данных и типы признаков",
                    "Что предсказываем · N, d, K · типы признаков", 2)
    y = add_block(fig, 0.03, 0.855, "Что предсказываем",
                  "Бинарная классификация isFraud: мошенническая транзакция (1) или "
                  "легитимная (0). Платёжная система (Vesta) хочет автоматически выявлять "
                  "мошенничество — блокировать транзакцию или отправлять её на ручную "
                  "проверку, не мешая легитимным клиентам.", 0.44, fontsize=12.2)
    y = add_block(fig, 0.03, y, "Дополнительно (лаб. 4)",
                  "Кластеризация тех же транзакций без учителя (KMeans, GaussianMixture, "
                  "DBSCAN): можно ли выделить мошенничество, не используя метки.", 0.44,
                  fontsize=12.2)
    add_block(fig, 0.03, y, "Что подаём на вход",
              "Сумма и время транзакции; тип продукта и карты; адреса и e-mail-домены; "
              "счётчики активности C1–C14; временные дельты D1–D15; матчи M1–M9; "
              "339 агрегатов Vesta V1–V339; блок identity (устройство, id_01–id_38).",
              0.44, fontsize=12.2)

    header = ["Параметр", "Значение"]
    rows = [
        ["N — объекты", f"{N['n_total']:,} транзакций (train)".replace(",", " ")],
        ["d — признаки", f"{N['d_total']} = {N['n_num']} числовых + {N['n_str']} строковых"],
        ["K — классы", "2: легитимные (0) / мошеннические (1)"],
        ["Сплит 80/20", f"train {N['n_train']:,} · test {N['n_test']:,}".replace(",", " ")],
        ["После предобработки", f"{N['meta']['n_tree_features']} (tree) · "
                                f"{N['meta']['n_knn_features']} → PCA-{N['meta']['pca_components']} (kNN)"],
    ]
    yt = add_table(fig, header, rows, 0.52, 0.855, 0.45, col_widths=[0.38, 0.62],
                   fontsize=11.0, header_fontsize=11.3, row_h=0.056)
    add_block(fig, 0.52, yt - 0.03, "Типы признаков",
              "Непрерывные: TransactionAmt, dist1/2, V1–V339, D1–D15, C1–C14, id_01–id_11. "
              "Категориальные строковые: ProductCD, card4/6, P/R_emaildomain, M1–M9, "
              "DeviceType, DeviceInfo, id_12–id_38. Числовые коды категорий: card1–card3, "
              "card5, addr1/2. Время: TransactionDT (182 дня).", 0.45, fontsize=12.2)
    return fig


def slide_03():
    fig = new_slide("Пропуски и дисбаланс классов",
                    "95.6% колонок с пропусками (MNAR) · fraud 3.50% (27.6 : 1)", 3)
    y = add_block(fig, 0.03, 0.855, "Пропуски есть почти везде",
                  f"{N['miss_n_cols']} из {N['d_total']} колонок ({N['miss_n_cols'] / N['d_total']:.1%}), "
                  f"средняя доля {pct(N['miss_mean'])}; >50% — {N['miss_gt50']} колонок, "
                  f">80% — {N['miss_gt80']}, >90% — {N['miss_gt90']}; колонок со 100% пропусков "
                  f"нет (максимум {pct(N['miss_max'], 1)} — {N['miss_max_col']}).",
                  0.49, fontsize=11.4)
    y = add_block(fig, 0.03, y, "Пропуски не случайны (MNAR)",
                  f"identity-блок отсутствует у {pct(1 - N['share_has_id'])} строк "
                  f"(has_identity = 1 у {pct(N['share_has_id'])}): fraud "
                  f"{pct(N['fraud_has_id_1'], 2)} против {pct(N['fraud_has_id_0'], 2)} (×3.8). "
                  "V257: значение есть — 7.78% fraud, пропуск — 2.28%. dist1: пропуск — 4.50%, "
                  "значение — 2.02%. Пропуск — это информация, а не «отсутствие информации».",
                  0.49, fontsize=11.4)
    y = add_block(fig, 0.03, y, "Классы сильно несбалансированы",
                  "0 — 96.50% (569 877), 1 — 3.50% (20 663); соотношение 27.6 : 1. "
                  f"В train-сплите 3.4989% ({N['split']['n_train_fraud']:,} fraud), в test — "
                  f"3.4993% ({N['split']['n_test_fraud']:,} fraud).".replace(",", " "),
                  0.49, fontsize=11.4)
    add_block(fig, 0.03, y, "Что это значит для метрик",
              "accuracy неинформативна: модель «всегда 0» даёт 96.50% accuracy при recall = 0 "
              "и F1 = 0. Основные метрики — PR-AUC (случайный уровень 0.035), ROC-AUC, "
              "precision / recall / F1 и матрица рассогласования.", 0.49, fontsize=11.4)
    miss_fig = make_missing_summary_figure()
    bottom = add_image(fig, "eda_class_balance.png", 0.55, 0.855, 0.42,
                       caption="Дисбаланс классов (train, 472 432 строки)", max_height_frac=0.27)
    add_image(fig, miss_fig, 0.55, bottom - 0.02, 0.42,
              caption="Пропуски: распределение по колонкам и по группам признаков",
              max_height_frac=0.42)
    return fig


def slide_04():
    fig = new_slide("Диаграммы рассеивания: классы линейно не разделимы",
                    "Проекция PCA-2 (35.2% дисперсии) и сумма транзакции по классам", 4)
    add_image(fig, "clustering_pca2d_methods.png", 0.025, 0.86, 0.58,
              caption="PCA-2: KMeans (k=3), GMM (k=10), DBSCAN и истинные метки isFraud "
                      "(30 000 случайных транзакций)", max_height_frac=0.79)
    y = add_block(fig, 0.625, 0.855, "Диаграмма рассеивания (PCA-2)",
                  "Красные точки — мошеннические транзакции. Отдельного «острова "
                  "мошенничества» нет: fraud распределён по всему облаку; сгущения — в "
                  "левой части (транзакции с записью в identity) и вдоль вытянутых полос.",
                  0.36, fontsize=10.8)
    y = add_block(fig, 0.625, y, "Сумма транзакции по классам",
                  f"Медиана {N['amt']['median']:.1f} у fraud против 68.5 у легитимных; "
                  "распределения почти полностью перекрываются, r(TransactionAmt, isFraud) = "
                  "0.010; у мошенничества хвост легче (max 5 191 против 31 937 у.е.).",
                  0.36, fontsize=10.8)
    add_block(fig, 0.625, y, "Выводы",
              "Классы линейно не разделимы; сумма — слабый самостоятельный признак; нужны "
              "нелинейные модели и комбинации признаков (карта × устройство × время × "
              "счётчики).", 0.36, fontsize=10.8)
    return fig


def slide_05():
    fig = new_slide("Матрица корреляций: избыточность V* и слабая связь с y",
                    "Спирмен, подвыборка 50 000 строк train", 5)
    add_image(fig, "eda_correlation_heatmap.png", 0.025, 0.86, 0.52,
              caption="Тепловая карта корреляций (топ-28 признаков по |r| с isFraud)",
              max_height_frac=0.79)
    y = add_block(fig, 0.565, 0.855, "Матрица корреляций (Спирмен, 50 000 строк)",
                  f"{N['corr_high_n']} пар с |r| > 0.9, из них {N['corr_high_v']} — внутри "
                  "блока V*: V41–V65, V27–V28, V17–V18, V15–V16, V21–V22, V104–V135 — "
                  "r = 1.000. Блок V* (339 агрегатов Vesta) сильно избыточен.", 0.41,
                  fontsize=10.8)
    y = add_block(fig, 0.565, y, "Связь с целевой переменной",
                  f"Максимум |r| = {N['assoc_top'][0][1]:.3f} ({N['assoc_top'][0][0]}); топ-15 — "
                  "все V-признаки (в топ-40 CSV — только V). Лучшие не-V (из "
                  "reports/eda_summary.md): card3 (0.154), id_17 (0.150), has_identity (0.135). "
                  "Ни один признак не разделяет классы линейно.", 0.41, fontsize=10.8)
    add_block(fig, 0.565, y, "Выводы для моделирования",
              "(1) Мультиколлинеарность V* → для kNN нужны PCA или прореживание, линейным "
              "моделям — регуляризация. (2) Нужны нелинейные модели. (3) Сильная скошенность "
              f"(skew суммы {N['amt']['skewness']:.2f}) → логарифмирование log1p.", 0.41,
              fontsize=10.8)
    return fig


def slide_06():
    fig = new_slide("Предобработка данных",
                    "Без утечки test: все параметры fit только на train · seed = 42", 6)
    items = [
        "Сплит: стратифицированный 80/20 (seed 42) до любых преобразований; все параметры "
        "(медианы, словари кодирования, scaler, PCA) обучаются только на train.",
        "Память и новые признаки: downcast float32/int16/int8 (1.88 ГБ → 1.13 ГБ); "
        "has_identity; log_amt, amt_decimal, hour, dow, day, D1_minus_D2.",
        f"Выбросы: не удаляли — среди «выбросов» TransactionAmt {pct(N['amt_outl']['fraud_rate_outliers'], 2)} "
        f"fraud против {pct(N['amt_outl']['fraud_rate_non_outliers'], 2)}; среди ненулевых "
        "C4/C7 — 8–12%, выше q99 — 39–49%. log1p суммы (skew 15.98 → 0.49), signed log1p "
        "73 скошенных признаков, RobustScaler + клиппинг [−10; 10] (kNN/линейные).",
        f"Пропуски: удалены {N['meta']['n_dropped_missing']} колонки с >85% пропусков; медиана "
        "(train) + 249 индикаторов (tree) / 115 индикаторов 1–70% + has_identity (kNN); "
        "пропуск в категориальных — отдельная категория.",
        "Категориальные: 26 строковых → label-encoding (tree) / one-hot 22 низкокардинальных "
        "(kNN); frequency encoding 36 категориальных (14 высококардинальных в tree).",
        f"Итоговые наборы: tree — {N['meta']['n_tree_features']} признаков (масштабирование не "
        f"нужно деревьям); kNN/линейные — {N['meta']['n_knn_features']} → signed log1p → "
        f"RobustScaler → PCA-{N['meta']['pca_components']} ({pct(N['meta']['pca_cumulative_variance'])} дисперсии).",
    ]
    add_bullets(fig, 0.03, 0.855, items, 0.55, fontsize=11.4, gap=0.016)
    bottom = add_image(fig, "preproc_amount_transform.png", 0.60, 0.855, 0.38,
                       caption="log1p(TransactionAmt): skew 15.98 → 0.49", max_height_frac=0.30)
    add_image(fig, "preproc_pca_variance.png", 0.60, bottom - 0.025, 0.38,
              caption="PCA: 50 компонент объясняют 98.6% дисперсии", max_height_frac=0.42)
    return fig


def slide_07():
    fig = new_slide("Сравнение классификаторов (test, порог 0.5)",
                    "Лучшие — градиентные бустинги; kNN — базовый метод из задания", 7)
    mt = N["models_test"]
    order = ["lightgbm", "xgboost", "catboost", "extratrees", "logreg"]
    rows = []
    for name in order:
        r = mt.loc[name]
        rows.append([name, "tree, 628", f4(r["f1"]), f4(r["pr_auc"]), f4(r["roc_auc"]),
                     f4(r["recall"]), f4(r["precision"]), f4(r["accuracy"]),
                     f"{(1 - r['accuracy']) * 100:.2f}%", f"{r['train_time_sec']:.1f}"])
    kt = N["knn"]["metrics"]["test"]
    rows.append(["kNN (k=3)", "PCA-50", f4(kt["f1"]), f4(kt["pr_auc"]), f4(kt["roc_auc"]),
                 f4(kt["recall"]), f4(kt["precision"]), f4(kt["accuracy"]),
                 f"{(1 - kt['accuracy']) * 100:.2f}%", "51.6*"])
    header = ["Модель", "Признаки", "F1", "PR-AUC", "ROC-AUC", "Recall", "Precision",
              "Accuracy", "Ошибка", "Время, с"]
    yt = add_table(fig, header, rows, 0.03, 0.855, 0.94,
                   col_widths=[0.13, 0.10, 0.085, 0.095, 0.095, 0.09, 0.10, 0.10, 0.095, 0.11],
                   fontsize=9.6, header_fontsize=9.8, row_h=0.045, highlight_rows={0})
    add_image(fig, "models_metrics_comparison.png", 0.03, yt - 0.035, 0.50,
              caption="Метрики test по моделям", max_height_frac=0.37)
    items = [
        "Бустинги LightGBM и XGBoost — лучшие: PR-AUC 0.857–0.864, ROC-AUC 0.973–0.974, "
        "ошибка 1.31–1.32%.",
        "CatBoost слабее (PR-AUC 0.767): упёрся в лимит 2000 итераций.",
        "kNN (метод из задания): PR-AUC 0.508, F1 0.598, ошибка 2.29%.",
        "LogisticRegression и ExtraTrees: PR-AUC 0.47–0.55 — линейная граница или бэггинг "
        "без фокуса на трудных объектах.",
        "* для kNN — время поиска соседей FAISS на 118 108 запросов test (обучения нет).",
    ]
    add_bullets(fig, 0.555, yt - 0.045, items, 0.42, fontsize=10.4)
    return fig


def slide_08():
    fig = new_slide("Лучший метод — LightGBM (градиентный бустинг)",
                    "PR-AUC 0.864 · ROC-AUC 0.974 · ошибка 1.31% · с весами и порогом F1 0.839", 8)
    mt = N["models_test"].loc["lightgbm"]
    cm = N["cm_test"].loc["lightgbm"]
    rec = N["imb"]["recommended_recall_0.80"]
    y = add_block(fig, 0.03, 0.855, "LightGBM (628 tree-признаков, GPU 0)",
                  f"PR-AUC {f4(mt['pr_auc'])}, ROC-AUC {f4(mt['roc_auc'])}, F1 {f4(mt['f1'])}, "
                  f"recall {f4(mt['recall'])}, precision {f4(mt['precision'])}, accuracy "
                  f"{f4(mt['accuracy'])} → ошибка (1 − accuracy) = {(1 - mt['accuracy']) * 100:.2f}% "
                  "на test (0.07% на train — переобучение; early stopping по 10% валидации).",
                  0.45, fontsize=10.9)
    y = add_block(fig, 0.03, y, "Матрица рассогласования (test, порог 0.5)",
                  f"TN {cm['tn']:,} · FP {cm['fp']} · FN {cm['fn']:,} · TP {cm['tp']:,}.".replace(",", " ")
                  + f" Пропущено {cm['fn'] / (cm['fn'] + cm['tp']):.1%} мошенничеств (FN), "
                  f"ложных тревог {cm['fp'] / (cm['fp'] + cm['tn']):.2%} легитимных (FP).",
                  0.45, fontsize=10.9)
    y = add_block(fig, 0.03, y, "С учётом дисбаланса — рекомендуемый вариант",
                  f"веса классов (scale_pos_weight = 27.6) + порог {rec['threshold']:.3f} по "
                  f"валидации: F1 {f4(rec['f1'])}, recall {f4(rec['recall'])}, precision "
                  f"{f4(rec['precision'])}, PR-AUC {f4(rec['pr_auc'])}, FP {rec['fp']}, "
                  f"FN {rec['fn']}.", 0.45, fontsize=10.9)
    top = ", ".join(f"{name} ({share * 100:.1f}%)" for name, share in N["lgb_top"][:4])
    add_block(fig, 0.03, y, "Важнейшие признаки (gain)",
              f"{top}, далее — {N['lgb_top'][4][0]}, {N['lgb_top'][5][0]}, "
              f"{N['lgb_top'][6][0]}, {N['lgb_top'][7][0]}.", 0.45, fontsize=10.9)
    bottom = add_image(fig, "models_roc_pr_curves.png", 0.51, 0.855, 0.46,
                       caption="ROC- и PR-кривые на test", max_height_frac=0.42)
    add_image(fig, "models_feature_importance.png", 0.51, bottom - 0.02, 0.46,
              caption="Важность признаков LightGBM (gain)", max_height_frac=0.30)
    return fig


def slide_09():
    fig = new_slide("Худший метод — LogisticRegression (и ExtraTrees)",
                    "Линейная модель не видит нелинейностей; kNN — в середине", 9)
    lr = N["models_test"].loc["logreg"]
    cm_lr = N["cm_test"].loc["logreg"]
    et = N["models_test"].loc["extratrees"]
    kt = N["knn"]["metrics"]["test"]
    cm_knn = N["knn"]["confusion_matrices"]["cv_f1"]["test"]
    y = add_block(fig, 0.03, 0.855, "Худший по основной метрике — LogisticRegression",
                  f"PR-AUC {f4(lr['pr_auc'])}, ROC-AUC {f4(lr['roc_auc'])}, F1 {f4(lr['f1'])}, "
                  f"recall {f4(lr['recall'])}, precision {f4(lr['precision'])}, accuracy "
                  f"{f4(lr['accuracy'])} → ошибка {(1 - lr['accuracy']) * 100:.2f}%.",
                  0.45, fontsize=10.9)
    y = add_block(fig, 0.03, y, "Матрица рассогласования (test)",
                  f"TN {cm_lr['tn']:,} · FP {cm_lr['fp']} · FN {cm_lr['fn']:,} · TP {cm_lr['tp']:,} — "
                  f"пропускает {cm_lr['fn'] / (cm_lr['fn'] + cm_lr['tp']):.1%} мошенничеств "
                  "при малом числе ложных тревог.".replace(",", " "), 0.45, fontsize=10.9)
    y = add_block(fig, 0.03, y, "Худший по F1 и recall — ExtraTrees",
                  f"F1 {f4(et['f1'])}, recall {f4(et['recall'])}, PR-AUC {f4(et['pr_auc'])}, "
                  f"ошибка {(1 - et['accuracy']) * 100:.2f}%: бэггинг независимых деревьев не "
                  "концентрируется на трудных (мошеннических) объектах.", 0.45, fontsize=10.9)
    y = add_block(fig, 0.03, y, "kNN — базовый метод из задания (k = 3 по CV)",
                  f"PR-AUC {f4(kt['pr_auc'])}, ROC-AUC {f4(kt['roc_auc'])}, F1 {f4(kt['f1'])}, "
                  f"recall {f4(kt['recall'])}, ошибка {(1 - kt['accuracy']) * 100:.2f}%; матрица: "
                  f"TN {cm_knn['tn']:,}, FP {cm_knn['fp']}, FN {cm_knn['fn']:,}, TP {cm_knn['tp']:,}."
                  .replace(",", " "), 0.45, fontsize=10.9)
    add_block(fig, 0.03, y, "Почему",
              "линейная модель не выражает нелинейности и взаимодействия; kNN страдает от "
              "проклятия размерности, категориальных признаков и дисбаланса (в окрестности "
              "почти всегда легитимные соседи).", 0.45, fontsize=10.9)
    bottom = add_image(fig, "knn_metrics_vs_k.png", 0.51, 0.855, 0.46,
                       caption="kNN: метрики train/test по сетке k", max_height_frac=0.40)
    add_image(fig, "knn_confusion_matrices.png", 0.51, bottom - 0.02, 0.46,
              caption="Матрицы рассогласования kNN (train и test)", max_height_frac=0.34)
    return fig


def slide_10():
    fig = new_slide("Дисбаланс классов: порог и веса классов",
                    "Порог — главный рычаг; ресемплинг прироста не дал", 10)
    ib = N["imb_by"]
    base = ib.loc[("baseline", "lightgbm")]
    tf1 = ib.loc[("threshold_f1", "lightgbm")]
    trec = ib.loc[("threshold_recall80", "lightgbm")]
    cw = ib.loc[("class_weight", "lightgbm")]
    rec = N["imb"]["recommended_recall_0.80"]
    y = add_block(fig, 0.03, 0.855, "Порог — «бесплатный» рычаг",
                  "не меняет ROC-AUC / PR-AUC, а перераспределяет FP и FN. LightGBM: порог "
                  f"{tf1['threshold']:.3f} (max F1 на валидации) → F1 {f4(tf1['f1'])}, recall "
                  f"{f4(tf1['recall'])}, precision {f4(tf1['precision'])} (при 0.5 было "
                  f"{f4(base['f1'])} / {f4(base['recall'])} / {f4(base['precision'])}); порог "
                  f"{trec['threshold']:.3f} → recall {f4(trec['recall'])}, precision "
                  f"{f4(trec['precision'])}.", 0.47, fontsize=10.8)
    y = add_block(fig, 0.03, y, "Веса классов меняют саму модель",
                  f"scale_pos_weight = 27.6: PR-AUC {f4(base['pr_auc'])} → {f4(cw['pr_auc'])}; "
                  f"при пороге 0.5 F1 {f4(cw['f1'])}, recall {f4(cw['recall'])}, precision "
                  f"{f4(cw['precision'])}; с порогом {rec['threshold']:.3f} — F1 {f4(rec['f1'])}, "
                  f"recall {f4(rec['recall'])}, precision {f4(rec['precision'])}.", 0.47,
                  fontsize=10.8)
    u02 = ib.loc[("undersampling_0.2", "lightgbm")]
    u10 = ib.loc[("undersampling_1.0", "lightgbm")]
    sm = ib.loc[("smote_0.5", "lightgbm")]
    sb = ib.loc[("subsample_baseline", "lightgbm")]
    knn_u = ib.loc[("undersampling_1.0_knn_k3", "knn")]
    y = add_block(fig, 0.03, y, "Ресемплинг не помог",
                  f"undersampling 0.2 / 1.0 → PR-AUC {f4(u02['pr_auc'])} / {f4(u10['pr_auc'])}; "
                  f"SMOTE 0.5 → {f4(sm['pr_auc'])} против {f4(sb['pr_auc'])} у контроля на той же "
                  f"подвыборке. Для kNN ресемплинг лишь сдвигает рабочую точку: recall "
                  f"{f4(knn_u['recall'])} при precision {f4(knn_u['precision'])}.", 0.47,
                  fontsize=10.8)
    add_block(fig, 0.03, y, "Стоимость ошибок",
              "при C_FN / C_FP = 10–50 минимум стоимости даёт class_weight + порог "
              f"{rec['threshold']:.3f} (recall {f4(rec['recall'])}, precision {f4(rec['precision'])}) "
              "против baseline с порогом 0.5.", 0.47, fontsize=10.8)
    bottom = add_image(fig, "imbalance_pr_curves.png", 0.53, 0.855, 0.44,
                       caption="PR-кривые на test: baseline, веса классов, undersampling, SMOTE",
                       max_height_frac=0.41)
    add_image(fig, "imbalance_threshold_curve.png", 0.53, bottom - 0.02, 0.44,
              caption="Precision / recall / F1 vs порог (10% валидация train, LightGBM)",
              max_height_frac=0.33)
    return fig


def slide_11():
    fig = new_slide("Помог ли PCA?",
                    "kNN и линейным моделям — да; деревьям PCA не нужен", 11)
    m = N["meta"]
    evr = np.cumsum(np.array(m["pca_explained_variance_ratio"]))
    cc = N["corr_cmp"]
    kbase = cc.loc[("knn_k3_uniform", "baseline")]
    k95 = cc.loc[("knn_k3_uniform", "drop_0.95")]
    lbase = cc.loc[("lightgbm", "baseline")]
    l09 = cc.loc[("lightgbm", "drop_0.9")]
    l95 = cc.loc[("lightgbm", "drop_0.95")]
    y = add_block(fig, 0.03, 0.855, "PCA-50: 295 → 50 компонент (98.6% дисперсии)",
                  f"PCA-2 — {pct(evr[1])}, PCA-10 — {pct(evr[9])}, PCA-20 — {pct(evr[19])}. "
                  "Убирает мультиколлинеарность (2 000 пар |r| > 0.9) и проклятие размерности.",
                  0.43, fontsize=10.8)
    y = add_block(fig, 0.03, y, "Для kNN — да",
                  "точный поиск в PCA-50 через FAISS (51.6 с на 118 108 запросов test); kNN k=3: "
                  f"PR-AUC {f4(kbase['pr_auc'])}, ROC-AUC {f4(kbase['roc_auc'])}. Альтернатива — "
                  f"удаление коррелированных признаков (295 → 148 при |r| > 0.95): PR-AUC "
                  f"{f4(k95['pr_auc'])} (+{k95['pr_auc'] - kbase['pr_auc']:.3f}).", 0.43,
                  fontsize=10.8)
    y = add_block(fig, 0.03, y, "Для деревьев — не нужен",
                  f"LightGBM на 628 исходных признаках: PR-AUC {f4(lbase['pr_auc'])}; удаление "
                  f"коррелированных (628 → {int(l95['n_features'])} при 0.95) качество не меняет "
                  f"({f4(l95['pr_auc'])} vs {f4(lbase['pr_auc'])} — в пределах разброса), но "
                  f"ускоряет обучение ({lbase['train_time_sec']:.1f} → {l09['train_time_sec']:.1f} с "
                  f"при {int(l09['n_features'])} признаках).", 0.43, fontsize=10.8)
    y = add_block(fig, 0.03, y, "Для визуализации — да",
                  "PCA-2 (35.2% дисперсии) показывает, что классы линейно не разделимы: fraud "
                  "распределён по всему облаку.", 0.43, fontsize=10.8)
    add_block(fig, 0.03, y, "Итог",
              "PCA помог kNN/линейным моделям и визуализации; на лучшую модель (LightGBM) не "
              "повлиял — ей он не нужен.", 0.43, fontsize=10.8, heading_color=GREEN)
    bottom = add_image(fig, "preproc_pca_variance.png", 0.535, 0.855, 0.44,
                       caption="Объяснённая дисперсия PCA (2 / 10 / 20 / 50 компонент)",
                       max_height_frac=0.38)
    add_image(fig, "corr_before_after.png", 0.535, bottom - 0.02, 0.44,
              caption="Метрики до и после удаления коррелированных признаков",
              max_height_frac=0.35)
    return fig


def slide_12():
    fig = new_slide("Кластеризация без учителя: KMeans, GMM, DBSCAN",
                    "Те же данные и PCA · isFraud не использовалась при обучении", 12)
    cb = N["cl_best"]
    lab = N["cl_label"]
    sub = lab[lab["eval_set"] == "subsample_50000"]
    det = N["cl_det"]
    def det_val(method, variant, rule_part):
        sel = det[(det["method"] == method) & (det["variant"] == variant)
                  & (det["rule"].str.contains(rule_part))]
        return sel.iloc[0]
    gmk = det_val("GaussianMixture", f"k={cb['gmm']['k_bic']}", "score")
    kmk = det_val("KMeans", f"k={cb['kmeans']['k_silhouette']}", "score")
    dbm = det_val("DBSCAN", f"eps={cb['dbscan']['eps_primary']}", "score")
    fr = N["cl_fraud"]
    km_fr = fr[(fr["method"] == "KMeans") & (fr["variant"].str.contains("train"))]
    gm_fr = fr[(fr["method"] == "GaussianMixture") & (fr["variant"].str.contains("train"))]
    y = add_block(fig, 0.03, 0.855, "Постановка",
                  "3 метода без учителя: KMeans, GaussianMixture (EM), DBSCAN; понижение "
                  "размерности — PCA (PCA-20 для KMeans/GMM, PCA-10 для DBSCAN, PCA-2 для "
                  "визуализации). Целевая метка — только для сравнения.", 0.44, fontsize=10.8)
    y = add_block(fig, 0.03, y, "Параметры выбраны без учителя",
                  f"KMeans: k = {cb['kmeans']['k_silhouette']} (silhouette "
                  f"{cb['kmeans']['silhouette_best']:.3f}); GMM: k = {cb['gmm']['k_bic']} "
                  "(BIC убывает с ростом k — минимум на границе сетки 2…10); DBSCAN: eps = "
                  f"{cb['dbscan']['eps_primary']:.3f} (колено k-расстояний), min_samples = 20, "
                  f"50 000 строк → {cb['dbscan']['n_clusters']} кластеров, шум "
                  f"{pct(cb['dbscan']['noise_share'])}.", 0.44, fontsize=10.8)
    y = add_block(fig, 0.03, y, "Сравнение с истинными метками (50 000 строк)",
                  f"ARI {sub['ari'].min():+.4f}…{sub['ari'].max():+.4f}, AMI/NMI "
                  f"{sub['ami'].min():.4f}…{sub['ami'].max():.4f}, purity 0.965 (одинакова у "
                  "всех и обманчива: 96.5% легитимных). Доли fraud по кластерам: KMeans "
                  f"{', '.join(f'{v:.2%}' for v in km_fr['fraud_rate'])}; GMM "
                  f"{gm_fr['fraud_rate'].min():.2%}–{gm_fr['fraud_rate'].max():.2%}; DBSCAN — "
                  "0–9.0%, шум 6.95%.", 0.44, fontsize=10.8)
    add_block(fig, 0.03, y, "Кластеры как «детектор» мошенничества",
              f"ROC-AUC {dbm['roc_auc']:.3f}–{gmk['roc_auc']:.3f}, PR-AUC "
              f"{dbm['pr_auc']:.3f}–{gmk['pr_auc']:.3f} (KMeans {kmk['roc_auc']:.3f} / "
              f"{kmk['pr_auc']:.3f}) — в разы хуже kNN (0.823 / 0.508) и LightGBM (0.974 / 0.864).",
              0.44, fontsize=10.8)
    add_image(fig, "clustering_pca2d_methods.png", 0.50, 0.86, 0.48,
              caption="PCA-2: KMeans (k=3), GMM (k=10), DBSCAN (шум серым) и истинные метки "
                      "isFraud", max_height_frac=0.79)
    return fig


def slide_13():
    fig = new_slide("Кластеризация: что показала и помогла ли",
                    "Кластеры описывают структуру данных, а не мошенничество", 13)
    prof = N["cl_prof"][N["cl_prof"]["method"] == "KMeans"]
    rob = N["cl_robust"]
    y = add_block(fig, 0.545, 0.855, "Что реально разделяют кластеры",
                  "ProductCD (C в кластерах с identity, W — без), card6 (credit / debit), "
                  f"has_identity ({pct(sorted(prof['share_has_identity'])[1])}–"
                  f"{pct(prof['share_has_identity'].max())} в кластерах 0–1 против "
                  f"{pct(prof['share_has_identity'].min())} в кластере 2), средняя сумма "
                  f"({' / '.join(f'{v:.1f}' for v in prof['mean_amount'])} USD).",
                  0.43, fontsize=10.8)
    y = add_block(fig, 0.545, y, "Вывод",
                  "мошенничество не образует компактного кластера или плотной области в "
                  "пространстве признаков — кластеризация не решает задачу детекции; она "
                  "полезна для сегментации и разведочного анализа (шум DBSCAN — аномалии).",
                  0.43, fontsize=10.8)
    rb = rob.set_index("method")
    y = add_block(fig, 0.545, y, "Проверка устойчивости",
                  "без 30 V-признаков, отобранных по |corr| с y (265 признаков, PCA-20): ARI "
                  f"KMeans {rb.loc['KMeans', 'ari']:.4f}, GMM {rb.loc['GaussianMixture', 'ari']:.4f}, "
                  f"DBSCAN {rb.loc['DBSCAN', 'ari']:.4f} — выводы те же.", 0.43, fontsize=10.8)
    add_block(fig, 0.545, y, "Помогла ли кластеризация?",
              "как инструмент детекции — нет (PR-AUC ≤ 0.09 против 0.864 у LightGBM); как "
              "инструмент разведочного анализа и сегментации — да.", 0.43, fontsize=10.8,
              heading_color=GREEN)
    bottom = add_image(fig, "clustering_cluster_fraud_rates.png", 0.02, 0.855, 0.51,
                       caption="Доля мошенничества по кластерам (сравнение с истинными метками)",
                       max_height_frac=0.38)
    add_image(fig, "clustering_metrics_comparison.png", 0.02, bottom - 0.02, 0.51,
              caption="ARI/AMI/NMI/purity и ROC-AUC/PR-AUC: кластеры vs обучение с учителем",
              max_height_frac=0.35)
    return fig


def slide_14():
    fig = new_slide("Выводы", "Ответы на все пункты плана доклада", 14)
    left = [
        ("Задача и данные",
         f"бинарная классификация isFraud; N = {N['n_total']:,} транзакций, d = {N['d_total']} "
         f"признаков, K = 2 класса; fraud {pct(N['split']['train_fraud_rate'], 2)} (27.6 : 1); "
         f"пропуски в {N['miss_n_cols']} из {N['d_total']} колонок (MNAR); признаки числовые и "
         "категориальные.".replace(",", " ")),
        ("Предобработка",
         "сплит 80/20 (seed 42); downcast; log1p суммы и 73 скошенных признаков; выбросы "
         "сохранены (несут сигнал); медиана + индикаторы пропусков; label / frequency / one-hot "
         "кодирование; RobustScaler и PCA только для kNN/линейных; всё fit на train."),
        ("Лучший метод — LightGBM",
         f"PR-AUC {f4(N['models_test'].loc['lightgbm', 'pr_auc'])}, ROC-AUC "
         f"{f4(N['models_test'].loc['lightgbm', 'roc_auc'])}, F1 "
         f"{f4(N['models_test'].loc['lightgbm', 'f1'])}, ошибка "
         f"{(1 - N['models_test'].loc['lightgbm', 'accuracy']) * 100:.2f}% (FN 1 450 из 4 133); "
         f"с весами классов и порогом {N['imb']['recommended_recall_0.80']['threshold']:.3f} — "
         f"F1 {f4(N['imb']['recommended_recall_0.80']['f1'])}, recall "
         f"{f4(N['imb']['recommended_recall_0.80']['recall'])}."),
    ]
    right = [
        ("Худший метод — LogisticRegression",
         f"PR-AUC {f4(N['models_test'].loc['logreg', 'pr_auc'])}, F1 "
         f"{f4(N['models_test'].loc['logreg', 'f1'])}, ошибка "
         f"{(1 - N['models_test'].loc['logreg', 'accuracy']) * 100:.2f}%, FN 3 028 из 4 133 "
         f"(73.3%); по F1/recall худший — ExtraTrees ({f4(N['models_test'].loc['extratrees', 'f1'])} / "
         f"{f4(N['models_test'].loc['extratrees', 'recall'])}). kNN (k=3): PR-AUC "
         f"{f4(N['knn']['metrics']['test']['pr_auc'])}, F1 {f4(N['knn']['metrics']['test']['f1'])}, "
         f"ошибка {(1 - N['knn']['metrics']['test']['accuracy']) * 100:.2f}%."),
        ("PCA",
         "помог kNN и линейным моделям (295 → 50 компонент, 98.6% дисперсии; поиск FAISS 51.6 с) "
         "и визуализации; деревьям не нужен — LightGBM на 628 исходных признаках даёт PR-AUC 0.864."),
        ("Кластеризация",
         "KMeans (k=3), GMM (k=10), DBSCAN (eps=3.69): ARI ≤ 0.08, доли fraud около 3.5%, "
         "PR-AUC ≤ 0.09 — без меток мошенничество не выделяется; кластеры = структура "
         "(продукт, карта, identity, сумма)."),
        ("Ограничения",
         "случайный сплит (не временной), один seed, гиперпараметры не подбирались, порог 85% "
         "пропусков удалил часть V-признаков, вероятности не калибровались."),
    ]
    y = 0.855
    for i, (h, t) in enumerate(left, start=1):
        y = add_block(fig, 0.03, y, f"{i}. {h}", t, 0.45, fontsize=11.4, heading_size=12.8,
                      gap=0.03)
    y = 0.855
    for i, (h, t) in enumerate(right, start=len(left) + 1):
        y = add_block(fig, 0.52, y, f"{i}. {h}", t, 0.45, fontsize=11.4, heading_size=12.8,
                      gap=0.03)
    return fig


# ================================================================= MAIN ===
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    slides = [slide_01, slide_02, slide_03, slide_04, slide_05, slide_06, slide_07,
              slide_08, slide_09, slide_10, slide_11, slide_12, slide_13, slide_14]
    pdf_path = OUT_DIR / "slides.pdf"
    with PdfPages(pdf_path) as pdf:
        for i, fn in enumerate(slides, start=1):
            fig = fn()
            pdf.savefig(fig)
            fig.savefig(PREVIEW_DIR / f"slide_{i:02d}.png", dpi=90)
            plt.close(fig)
            print(f"слайд {i:2d}/14 — готов")
    print(f"PDF: {pdf_path} ({pdf_path.stat().st_size / 1e6:.1f} МБ)")
    print(f"Превью: {PREVIEW_DIR}/slide_XX.png")


if __name__ == "__main__":
    main()
