"""Лабораторная 4 (кластеризация, обучение без учителя) — IEEE-CIS Fraud Detection.

Задача: с теми же данными и тем же препроцессингом (шаги 4–7 лабораторной 3)
решить задачу кластеризации тремя методами: KMeans, DBSCAN и GaussianMixture (EM).
Понижение размерности — PCA; визуализация — проекция на первые 2 главные компоненты.

КЛЮЧЕВОЕ ТРЕБОВАНИЕ: целевая метка isFraud НЕ используется при обучении
(ни в PCA, ни в выборе k/eps, ни в самих алгоритмах). Она применяется ТОЛЬКО
на этапе оценки — для сравнения меток кластеризации с истинными метками.

Запуск: .venv/bin/python scripts/08_clustering.py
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
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clustering import (  # noqa: E402
    binary_metrics,
    cluster_fraud_table,
    cluster_label_metrics,
    hungarian_mapping,
    knee_point,
    score_by_cluster_fraud_rate,
    silhouette_on_subsample,
    top1_fraud_cluster_rule,
)
from src.data import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

FIG_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42
N_PCS_CLUSTER = 20      # PCA-20 (91.9% дисперсии) — пространство для KMeans и GMM
N_PCS_DBSCAN = 10       # PCA-10 (83.7% дисперсии) — для DBSCAN (плотность в меньшей размерности)
N_PCS_VIZ = 2           # PCA-2 (35.2% дисперсии) — только визуализация
N_SUB = 50_000          # случайная подвыборка train (без использования меток)
N_SIL = 10_000          # подвыборка для silhouette
N_VIS = 30_000          # подвыборка для scatter-графиков
K_GRID = list(range(2, 11))
DBSCAN_MIN_SAMPLES = 20  # эвристика: 2 * размерность (PCA-10)
EPS_FACTORS = [0.6, 0.8, 1.0, 1.2, 1.5]


def log_factory():
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    return log, lines


def main() -> None:
    t_start = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    log, log_lines = log_factory()

    # ------------------------------------------------------------ данные ---
    log("=" * 78)
    log("ЛАБОРАТОРНАЯ 4. КЛАСТЕРИЗАЦИЯ (KMeans, DBSCAN, GaussianMixture) БЕЗ УЧИТЕЛЯ")
    log("=" * 78)

    X_pca_train = np.load(PROCESSED_DIR / "knn_pca_train.npy")   # (472432, 50) float32
    X_pca_test = np.load(PROCESSED_DIR / "knn_pca_test.npy")     # (118108, 50) float32
    meta = json.loads((PROCESSED_DIR / "feature_meta.json").read_text(encoding="utf-8"))
    evr = np.array(meta["pca_explained_variance_ratio"], dtype=np.float64)
    cum_var = np.cumsum(evr)

    n_train = len(X_pca_train)
    log(f"Вход: PCA-пространство, обученное на train без целевой метки (шаг 7 лаб. 3): "
        f"train {X_pca_train.shape}, test {X_pca_test.shape}.")
    log(f"PCA-{N_PCS_VIZ}: {cum_var[N_PCS_VIZ - 1]:.1%} дисперсии (визуализация); "
        f"PCA-{N_PCS_DBSCAN}: {cum_var[N_PCS_DBSCAN - 1]:.1%} (DBSCAN); "
        f"PCA-{N_PCS_CLUSTER}: {cum_var[N_PCS_CLUSTER - 1]:.1%} (KMeans, GMM).")
    log("Целевая метка isFraud на этом этапе НЕ используется (загружается только для оценки).")

    # Случайные подвыборки без использования меток (seed 42)
    rng = np.random.default_rng(SEED)
    sub_idx = np.sort(rng.choice(n_train, size=N_SUB, replace=False))
    sil_idx = np.sort(rng.choice(N_SUB, size=N_SIL, replace=False))
    vis_idx = np.sort(rng.choice(N_SUB, size=N_VIS, replace=False))

    X20 = np.ascontiguousarray(X_pca_train[:, :N_PCS_CLUSTER])
    X10 = np.ascontiguousarray(X_pca_train[:, :N_PCS_DBSCAN])
    X2 = np.ascontiguousarray(X_pca_train[:, :N_PCS_VIZ])
    X20_test = np.ascontiguousarray(X_pca_test[:, :N_PCS_CLUSTER])

    # ----------------------------------------------------------- KMeans ---
    log("\n" + "-" * 78)
    log("1. KMeans (k = 2…10) на полном train, PCA-20")
    log("-" * 78)
    t0 = time.time()
    kmeans_rows = []
    kmeans_models = {}
    for k in K_GRID:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        km.fit(X20)
        kmeans_models[k] = km
        sil = silhouette_on_subsample(X20, km.labels_, sil_idx)
        kmeans_rows.append({
            "k": k, "inertia": float(km.inertia_), "n_iter": int(km.n_iter_),
            "silhouette": sil,
        })
        log(f"  k={k:2d}: inertia={km.inertia_:12.0f}, silhouette(10k)={sil:.4f}, "
            f"итераций={km.n_iter_}")
    kmeans_df = pd.DataFrame(kmeans_rows)
    kmeans_df.to_csv(REPORTS_DIR / "clustering_kmeans_k_selection.csv", index=False)
    k_sil = int(kmeans_df.loc[kmeans_df["silhouette"].idxmax(), "k"])
    log(f"  -> k по максимуму silhouette (без учителя): k = {k_sil} "
        f"(silhouette={kmeans_df['silhouette'].max():.4f}); "
        f"k = 2 сохраняется для прямого сравнения с бинарными метками.")
    log(f"  Время KMeans: {time.time() - t0:.1f} с")

    # -------------------------------------------------------------- GMM ---
    log("\n" + "-" * 78)
    log("2. GaussianMixture (diag-ковариация, k = 2…10) на полном train, PCA-20")
    log("-" * 78)
    t0 = time.time()
    gmm_rows = []
    gmm_models = {}
    for k in K_GRID:
        gmm = GaussianMixture(n_components=k, covariance_type="diag",
                              random_state=SEED, max_iter=150, reg_covar=1e-4)
        gmm.fit(X20)
        gmm_models[k] = gmm
        gmm_rows.append({
            "k": k, "bic": float(gmm.bic(X20)), "aic": float(gmm.aic(X20)),
            "converged": bool(gmm.converged_), "n_iter": int(gmm.n_iter_),
            "lower_bound": float(gmm.lower_bound_),
        })
        log(f"  k={k:2d}: BIC={gmm.bic(X20):.0f}, AIC={gmm.aic(X20):.0f}, "
            f"сошёлся={gmm.converged_}, итераций={gmm.n_iter_}")
    gmm_df = pd.DataFrame(gmm_rows)
    gmm_df.to_csv(REPORTS_DIR / "clustering_gmm_k_selection.csv", index=False)
    k_bic = int(gmm_df.loc[gmm_df["bic"].idxmin(), "k"])
    log(f"  -> k по минимуму BIC в сетке 2…10: k = {k_bic}. ВАЖНО: BIC продолжает "
        "убывать с ростом k (минимум на границе сетки) — естественного малого числа "
        "гауссовых кластеров у данных нет; k ограничено сверху для интерпретируемости. "
        "k = 2 сохраняется для сравнения с бинарными метками.")
    log(f"  Время GMM: {time.time() - t0:.1f} с")

    # ----------------------------------------------------------- DBSCAN ---
    log("\n" + "-" * 78)
    log(f"3. DBSCAN на случайной подвыборке {N_SUB} строк (без меток), PCA-{N_PCS_DBSCAN}")
    log("-" * 78)
    X_sub10 = np.ascontiguousarray(X10[sub_idx])
    t0 = time.time()
    nn = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES + 1, n_jobs=8).fit(X_sub10)
    dist, _ = nn.kneighbors(X_sub10)
    kdist = np.sort(dist[:, -1])
    knee_pos, eps_knee = knee_point(kdist)
    log(f"  k-расстояния (k = {DBSCAN_MIN_SAMPLES}): медиана={np.median(kdist):.3f}, "
        f"q90={np.quantile(kdist, 0.9):.3f}, колено eps={eps_knee:.3f} "
        f"(квантиль {knee_pos / len(kdist):.1%}).")

    dbscan_rows = []
    dbscan_models: dict[float, np.ndarray] = {}
    for factor in EPS_FACTORS:
        eps = float(eps_knee * factor)
        db = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1).fit(X_sub10)
        labels = db.labels_
        dbscan_models[round(eps, 4)] = labels
        nc = len(set(labels.tolist())) - (1 if -1 in labels else 0)
        noise = float((labels == -1).mean())
        sil = silhouette_on_subsample(X_sub10, labels, sil_idx)
        dbscan_rows.append({
            "eps": round(eps, 4), "eps_factor": factor, "min_samples": DBSCAN_MIN_SAMPLES,
            "n_clusters": int(nc), "noise_share": noise, "silhouette_non_noise": sil,
        })
        log(f"  eps={eps:.3f} ({factor:.1f}×колено): кластеров={nc}, шум={noise:.1%}, "
            f"silhouette(без шума)={sil:.4f}")
    dbscan_df = pd.DataFrame(dbscan_rows)
    dbscan_df.to_csv(REPORTS_DIR / "clustering_dbscan_eps.csv", index=False)
    eps_primary = round(eps_knee, 4)
    labels_db = dbscan_models[eps_primary]
    nc_db = len(set(labels_db.tolist())) - (1 if -1 in labels_db else 0)
    log(f"  -> основной eps = колено k-distance = {eps_primary:.4f} "
        f"(кластеров {nc_db}, шум {(labels_db == -1).mean():.1%}); "
        "сетка по eps — анализ чувствительности (выбор без учителя).")
    log(f"  Время DBSCAN: {time.time() - t0:.1f} с")

    # ================================================================ ОЦЕНКА
    # Ниже целевая метка isFraud используется ТОЛЬКО для сравнения с метками кластеризации.
    log("\n" + "=" * 78)
    log("4. Сравнение меток кластеризации с истинными метками isFraud (только оценка)")
    log("=" * 78)
    y_train = np.load(PROCESSED_DIR / "y_train.npy").astype(np.int64)
    y_test = np.load(PROCESSED_DIR / "y_test.npy").astype(np.int64)
    base_rate = float(y_train.mean())
    log(f"Базовая доля fraud: train {base_rate:.4%}, test {y_test.mean():.4%}")

    # Метки кластеризации (получены без учителя)
    km2_labels_train = kmeans_models[2].labels_.astype(np.int64)
    km2_labels_test = kmeans_models[2].predict(X20_test).astype(np.int64)
    kms_labels_train = kmeans_models[k_sil].labels_.astype(np.int64)
    kms_labels_test = kmeans_models[k_sil].predict(X20_test).astype(np.int64)
    gmm2_labels_train = gmm_models[2].predict(X20).astype(np.int64)
    gmm2_labels_test = gmm_models[2].predict(X20_test).astype(np.int64)
    gmmb_labels_train = gmm_models[k_bic].predict(X20).astype(np.int64)
    gmmb_labels_test = gmm_models[k_bic].predict(X20_test).astype(np.int64)

    np.savez_compressed(
        ARTIFACTS_DIR / "clustering_labels.npz",
        kmeans2_train=km2_labels_train, kmeans2_test=km2_labels_test,
        kmeans_k_train=kms_labels_train, kmeans_k_test=kms_labels_test,
        gmm2_train=gmm2_labels_train, gmm2_test=gmm2_labels_test,
        gmm_k_train=gmmb_labels_train, gmm_k_test=gmmb_labels_test,
        dbscan_eps_primary=labels_db, dbscan_sub_idx=sub_idx,
    )

    label_rows = []   # метрики «кластеры vs истинные метки»
    def add_label_row(method: str, variant: str, params: str, eval_set: str,
                      y_true: np.ndarray, labels: np.ndarray, note: str = "") -> dict:
        m = cluster_label_metrics(y_true, labels)
        row = {"method": method, "variant": variant, "params": params,
               "eval_set": eval_set, **m, "note": note}
        label_rows.append(row)
        return row

    # (а) полный train — KMeans и GMM
    for variant, params, labels in [
        ("k=2", "k=2, n_init=10", km2_labels_train),
        (f"k={k_sil}", f"k={k_sil}, n_init=10", kms_labels_train),
    ]:
        r = add_label_row("KMeans", variant, params, "train_full", y_train, labels)
        log(f"  KMeans {variant:5s} (train, n={r['n']}): ARI={r['ari']:+.4f}, "
            f"AMI={r['ami']:.4f}, NMI={r['nmi']:.4f}, purity={r['purity']:.4f}, "
            f"homogeneity={r['homogeneity']:.4f}, completeness={r['completeness']:.4f}")
    for variant, params, labels in [
        ("k=2", "k=2, diag", gmm2_labels_train),
        (f"k={k_bic}", f"k={k_bic}, diag", gmmb_labels_train),
    ]:
        r = add_label_row("GaussianMixture", variant, params, "train_full", y_train, labels)
        log(f"  GMM    {variant:5s} (train, n={r['n']}): ARI={r['ari']:+.4f}, "
            f"AMI={r['ami']:.4f}, NMI={r['nmi']:.4f}, purity={r['purity']:.4f}, "
            f"homogeneity={r['homogeneity']:.4f}, completeness={r['completeness']:.4f}")

    # (б) одна и та же подвыборка 50k — все три метода
    y_sub = y_train[sub_idx]
    sub_variants = [
        ("KMeans", "k=2", "k=2, n_init=10", km2_labels_train[sub_idx], ""),
        ("KMeans", f"k={k_sil}", f"k={k_sil}, n_init=10", kms_labels_train[sub_idx], ""),
        ("GaussianMixture", "k=2", "k=2, diag", gmm2_labels_train[sub_idx], ""),
        ("GaussianMixture", f"k={k_bic}", f"k={k_bic}, diag", gmmb_labels_train[sub_idx], ""),
        ("DBSCAN", f"eps={eps_primary}", f"eps={eps_primary}, min_samples={DBSCAN_MIN_SAMPLES}",
         labels_db, f"PCA-{N_PCS_DBSCAN}"),
    ]
    for method, variant, params, labels, note in sub_variants:
        r = add_label_row(method, variant, params, f"subsample_{N_SUB}", y_sub, labels, note)
        log(f"  {method:15s} {variant:11s} (subsample 50k): ARI={r['ari']:+.4f}, "
            f"AMI={r['ami']:.4f}, NMI={r['nmi']:.4f}, purity={r['purity']:.4f}, "
            f"кластеров={r['n_clusters']}, шум={r['noise_share']:.1%}")
    # DBSCAN без шума (для полноты)
    mask_nn = labels_db != -1
    r_nn = cluster_label_metrics(y_sub[mask_nn], labels_db[mask_nn])
    label_rows.append({"method": "DBSCAN", "variant": f"eps={eps_primary} (без шума)",
                       "params": f"eps={eps_primary}, min_samples={DBSCAN_MIN_SAMPLES}",
                       "eval_set": f"subsample_{N_SUB}_non_noise", **r_nn,
                       "note": "объекты шума исключены"})
    log(f"  DBSCAN без шума (n={r_nn['n']}): ARI={r_nn['ari']:+.4f}, AMI={r_nn['ami']:.4f}, "
        f"NMI={r_nn['nmi']:.4f}, purity={r_nn['purity']:.4f}")

    label_df = pd.DataFrame(label_rows)
    label_df.to_csv(REPORTS_DIR / "clustering_label_metrics.csv", index=False)

    # ---------------- Детекция fraud по кластерам: протокол train -> test ----
    log("\n" + "-" * 78)
    log("5. Использование кластеров как «детектора мошенничества» (оценка на test)")
    log("-" * 78)
    det_rows = []

    def add_detection_row(method: str, variant: str, params: str, protocol: str,
                          rule: str, y_true: np.ndarray, pred: np.ndarray,
                          score: np.ndarray, note: str = "") -> dict:
        m = binary_metrics(y_true, pred, score)
        row = {"method": method, "variant": variant, "params": params,
               "protocol": protocol, "rule": rule, "n_eval": int(len(y_true)),
               **m, "note": note}
        det_rows.append(row)
        return row

    # (а) k = 2: венгерское сопоставление кластеров с классами (по train) -> test
    for method, labels_tr, labels_te in [
        ("KMeans", km2_labels_train, km2_labels_test),
        ("GaussianMixture", gmm2_labels_train, gmm2_labels_test),
    ]:
        pred_te = hungarian_mapping(labels_tr, y_train, labels_te)
        score_te = score_by_cluster_fraud_rate(labels_tr, y_train, labels_te)
        r = add_detection_row(
            method, "k=2", "k=2", "train->test",
            "венгерское сопоставление кластеров с классами (k=2)",
            y_test, pred_te, score_te,
            "кластеры обучены без учителя; сопоставление и доли fraud — по train")
        log(f"  {method:15s} k=2 (test, венгерское сопоставление): precision={r['precision']:.3f}, "
            f"recall={r['recall']:.3f}, F1={r['f1']:.3f}, ROC-AUC={r['roc_auc']:.4f}, "
            f"PR-AUC={r['pr_auc']:.4f}, TN={r['tn']}, FP={r['fp']}, FN={r['fn']}, TP={r['tp']}")

    # (б) k > 2: score = доля fraud кластера (train), правило «топ-1 кластер»
    for method, variant, params, labels_tr, labels_te in [
        ("KMeans", f"k={k_sil}", f"k={k_sil}", kms_labels_train, kms_labels_test),
        ("GaussianMixture", f"k={k_bic}", f"k={k_bic}", gmmb_labels_train, gmmb_labels_test),
    ]:
        score_te = score_by_cluster_fraud_rate(labels_tr, y_train, labels_te)
        pred_top1, best_c = top1_fraud_cluster_rule(labels_tr, y_train, labels_te)
        r = add_detection_row(
            method, variant, params, "train->test", "score = доля fraud кластера (train)",
            y_test, (score_te > base_rate).astype(np.int8), score_te,
            "бинарный прогноз — кластеры с долей fraud выше базовой (по train)")
        log(f"  {method:15s} {variant} (test, score=доля fraud кластера): "
            f"ROC-AUC={r['roc_auc']:.4f}, PR-AUC={r['pr_auc']:.4f}")
        r1 = add_detection_row(
            method, variant, params, "train->test",
            f"топ-1 кластер по доле fraud (кластер {best_c})",
            y_test, pred_top1, score_te, "один кластер с максимальной долей fraud на train")
        log(f"  {method:15s} {variant} (test, правило «топ-1 кластер» = {best_c}): "
            f"precision={r1['precision']:.3f}, recall={r1['recall']:.3f}, F1={r1['f1']:.3f}")

    # (в) DBSCAN: транзактивная оценка на той же подвыборке 50k (нет predict для новых точек)
    score_sub = score_by_cluster_fraud_rate(labels_db, y_sub, labels_db)
    pred_top1_sub, best_c_db = top1_fraud_cluster_rule(labels_db, y_sub, labels_db)
    r_db = add_detection_row(
        "DBSCAN", f"eps={eps_primary}", f"eps={eps_primary}, min_samples={DBSCAN_MIN_SAMPLES}",
        f"subsample_{N_SUB} (in-sample)", "score = доля fraud кластера (in-sample)",
        y_sub, (score_sub > base_rate).astype(np.int8), score_sub,
        "DBSCAN не имеет predict: оценка на той же подвыборке, что и кластеризация")
    log(f"  DBSCAN eps={eps_primary} (subsample 50k, in-sample): ROC-AUC={r_db['roc_auc']:.4f}, "
        f"PR-AUC={r_db['pr_auc']:.4f}")
    r_db1 = add_detection_row(
        "DBSCAN", f"eps={eps_primary}", f"eps={eps_primary}, min_samples={DBSCAN_MIN_SAMPLES}",
        f"subsample_{N_SUB} (in-sample)", f"топ-1 кластер по доле fraud (кластер {best_c_db})",
        y_sub, pred_top1_sub, score_sub, "шум (-1) в правило не включается")
    log(f"  DBSCAN (subsample 50k, правило «топ-1 кластер» = {best_c_db}): "
        f"precision={r_db1['precision']:.3f}, recall={r_db1['recall']:.3f}, F1={r_db1['f1']:.3f}")

    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(REPORTS_DIR / "clustering_detection_metrics.csv", index=False)

    # ---------------- Доли fraud по кластерам и профили кластеров -------------
    fraud_tables = [
        cluster_fraud_table(y_train, kms_labels_train, "KMeans", f"k={k_sil} (train)"),
        cluster_fraud_table(y_train, km2_labels_train, "KMeans", "k=2 (train)"),
        cluster_fraud_table(y_train, gmmb_labels_train, "GaussianMixture", f"k={k_bic} (train)"),
        cluster_fraud_table(y_train, gmm2_labels_train, "GaussianMixture", "k=2 (train)"),
        cluster_fraud_table(y_sub, labels_db, "DBSCAN", f"eps={eps_primary} (subsample 50k)"),
    ]
    fraud_df = pd.concat(fraud_tables, ignore_index=True)
    fraud_df.to_csv(REPORTS_DIR / "clustering_cluster_fraud_rates.csv", index=False)
    log("\nДоли мошенничества по кластерам (train):")
    for tbl, name in [(fraud_tables[0], f"KMeans k={k_sil}"),
                      (fraud_tables[2], f"GMM k={k_bic}"),
                      (fraud_tables[4], "DBSCAN (subsample)")]:
        rates = ", ".join(f"{r.cluster}: {r.fraud_rate:.2%} (n={r.n}, lift={r.lift:.2f})"
                          for r in tbl.itertuples())
        log(f"  {name}: {rates}")
    db_noise = fraud_df[(fraud_df["method"] == "DBSCAN") & (fraud_df["cluster"] == -1)]
    if len(db_noise):
        log(f"  DBSCAN шум (-1): n={int(db_noise['n'].iloc[0])}, "
            f"fraud_rate={db_noise['fraud_rate'].iloc[0]:.2%}")

    # Профили кластеров по «структурным» признакам (только интерпретация, без обучения)
    raw_cols = pd.read_parquet(PROCESSED_DIR / "train.parquet",
                               columns=["ProductCD", "card6", "has_identity", "TransactionAmt"])
    prof_rows = []
    for method, variant, labels in [("KMeans", f"k={k_sil}", kms_labels_train),
                                    ("GaussianMixture", f"k={k_bic}", gmmb_labels_train)]:
        tmp = raw_cols.copy()
        tmp["cluster"] = labels
        for c, grp in tmp.groupby("cluster"):
            top_prod = grp["ProductCD"].value_counts(normalize=True)
            top_card6 = grp["card6"].value_counts(normalize=True)
            prof_rows.append({
                "method": method, "variant": variant, "cluster": int(c), "n": int(len(grp)),
                "share_has_identity": float(grp["has_identity"].mean()),
                "mean_amount": float(grp["TransactionAmt"].mean()),
                "median_amount": float(grp["TransactionAmt"].median()),
                "top_ProductCD": str(top_prod.index[0]),
                "top_ProductCD_share": float(top_prod.iloc[0]),
                "top_card6": str(top_card6.index[0]),
                "top_card6_share": float(top_card6.iloc[0]),
            })
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(REPORTS_DIR / "clustering_cluster_profiles.csv", index=False)
    log("\nПрофили кластеров (KMeans k=%d):" % k_sil)
    log(prof_df[prof_df["method"] == "KMeans"][
        ["cluster", "n", "share_has_identity", "mean_amount", "top_ProductCD",
         "top_ProductCD_share", "top_card6", "top_card6_share"]].to_string(index=False))

    # ---- Проверка устойчивости: без 30 V-признаков, отобранных по |corr| с y ----
    log("\n" + "-" * 78)
    log("6. Проверка устойчивости: кластеризация без 30 V-признаков, отобранных по |corr| с y")
    log("-" * 78)
    knn_names = meta["knn_features"]
    v_top_set = set(meta["v_top"])
    keep_mask = np.array([name not in v_top_set for name in knn_names])
    X_scaled_train = np.load(PROCESSED_DIR / "knn_scaled_train.npy")
    X_red = np.ascontiguousarray(X_scaled_train[:, keep_mask])
    del X_scaled_train
    pca_red = PCA(n_components=N_PCS_CLUSTER, svd_solver="randomized", random_state=SEED)
    X_red20 = pca_red.fit_transform(X_red).astype(np.float32)
    del X_red
    var_red20 = float(pca_red.explained_variance_ratio_.sum())
    km_red = KMeans(n_clusters=k_sil, n_init=10, random_state=SEED).fit(X_red20)
    gmm_red = GaussianMixture(n_components=k_bic, covariance_type="diag",
                              random_state=SEED, max_iter=150, reg_covar=1e-4).fit(X_red20)
    X_red10_sub = np.ascontiguousarray(X_red20[sub_idx, :N_PCS_DBSCAN])
    nn_red = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES + 1, n_jobs=8).fit(X_red10_sub)
    d_red, _ = nn_red.kneighbors(X_red10_sub)
    _, eps_red = knee_point(np.sort(d_red[:, -1]))
    eps_red = round(float(eps_red), 4)
    db_red = DBSCAN(eps=eps_red, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1).fit(X_red10_sub)
    log(f"  Признаков без 30 V-top: {int(keep_mask.sum())} из {len(knn_names)}; "
        f"PCA-{N_PCS_CLUSTER} объясняет {var_red20:.1%}; eps DBSCAN = {eps_red:.4f}.")
    robust_rows = []
    for method, variant, labels in [
        ("KMeans", f"k={k_sil}", km_red.labels_[sub_idx]),
        ("GaussianMixture", f"k={k_bic}", gmm_red.predict(X_red20[sub_idx])),
        ("DBSCAN", f"eps={eps_red}", db_red.labels_),
    ]:
        m = cluster_label_metrics(y_sub, labels)
        robust_rows.append({
            "method": method, "variant": variant, "n_features": int(keep_mask.sum()),
            "pca_variance_20": round(var_red20, 4), **m,
        })
        log(f"  {method:15s} {variant:11s}: ARI={m['ari']:+.4f}, AMI={m['ami']:.4f}, "
            f"NMI={m['nmi']:.4f}, purity={m['purity']:.4f}, кластеров={m['n_clusters']}, "
            f"шум={m['noise_share']:.1%}")
    robust_df = pd.DataFrame(robust_rows)
    robust_df.to_csv(REPORTS_DIR / "clustering_no_y_selection_check.csv", index=False)

    # ---------------- Супервизированные ориентиры из лабораторной 3 ----------
    sup_rows = []
    mc = pd.read_csv(REPORTS_DIR / "models_comparison.csv")
    for _, r in mc[mc["split"] == "test"].iterrows():
        sup_rows.append({"method": f"{r['model']} (с учителем, лаб. 3)",
                         "roc_auc": float(r["roc_auc"]), "pr_auc": float(r["pr_auc"]),
                         "f1": float(r["f1"]), "recall": float(r["recall"]),
                         "precision": float(r["precision"])})
    knn_best = json.loads((REPORTS_DIR / "knn_best.json").read_text(encoding="utf-8"))
    kt = knn_best["metrics"]["test"]
    sup_rows.append({"method": "kNN k=3 (с учителем, лаб. 3)",
                     "roc_auc": kt["roc_auc"], "pr_auc": kt["pr_auc"], "f1": kt["f1"],
                     "recall": kt["recall"], "precision": kt["precision"]})
    sup_df = pd.DataFrame(sup_rows)
    sup_df.to_csv(REPORTS_DIR / "clustering_supervised_reference.csv", index=False)

    # ================================================================ ГРАФИКИ
    # 1. Дисперсия PCA
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    xs = np.arange(1, len(evr) + 1)
    ax.bar(xs, evr, color="#4c72b0", label="Доля дисперсии компоненты")
    ax.plot(xs, cum_var, color="#c44e52", marker="o", markersize=3,
            label="Накопленная доля")
    for k, col in [(N_PCS_VIZ, "#55a868"), (N_PCS_DBSCAN, "#8172b3"),
                   (N_PCS_CLUSTER, "#937860")]:
        ax.axvline(k, color=col, linestyle="--", linewidth=1.2)
        ax.annotate(f"PCA-{k}: {cum_var[k - 1]:.1%}", xy=(k, cum_var[k - 1]),
                    xytext=(k + 0.6, cum_var[k - 1] - 0.11), fontsize=8.5, color=col)
    ax.set_xlabel("Номер главной компоненты")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax.set_title("PCA: понижение размерности (fit на train без целевой метки)")
    ax.legend(fontsize=8.5, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_pca_variance.png", dpi=130)
    plt.close(fig)

    # 2. Выбор k: KMeans (inertia + silhouette) и GMM (BIC)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.plot(kmeans_df["k"], kmeans_df["inertia"], marker="o", color="#4c72b0",
            label="Инерция (WCSS)")
    ax.set_xlabel("Число кластеров k")
    ax.set_ylabel("Инерция", color="#4c72b0")
    ax.tick_params(axis="y", labelcolor="#4c72b0")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(kmeans_df["k"], kmeans_df["silhouette"], marker="s", color="#c44e52",
             label="Silhouette")
    ax2.set_ylabel("Silhouette (10k подвыборка)", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")
    ax.axvline(k_sil, color="gray", linestyle=":", linewidth=1.2)
    ax.set_title(f"KMeans: инерция и silhouette\n(выбор без учителя: k = {k_sil})")
    ax = axes[1]
    ax.plot(gmm_df["k"], gmm_df["bic"] / 1e6, marker="o", color="#55a868", label="BIC")
    ax.plot(gmm_df["k"], gmm_df["aic"] / 1e6, marker="^", color="#8172b3", label="AIC")
    ax.axvline(k_bic, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Число компонент k")
    ax.set_ylabel("Информационный критерий, ×10⁶")
    ax.set_title(f"GaussianMixture (diag): BIC и AIC\n(минимум BIC в сетке: k = {k_bic})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_k_selection.png", dpi=130)
    plt.close(fig)

    # 3. k-distance для DBSCAN
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(np.arange(len(kdist)) / len(kdist), kdist, color="#4c72b0", linewidth=1.6)
    ax.axhline(eps_knee, color="#c44e52", linestyle="--",
               label=f"eps = колено = {eps_knee:.3f}")
    ax.set_xlabel("Квантиль упорядоченных k-расстояний")
    ax.set_ylabel(f"Расстояние до {DBSCAN_MIN_SAMPLES}-го соседа (PCA-{N_PCS_DBSCAN})")
    ax.set_title(f"DBSCAN: выбор eps по колену k-расстояний\n"
                 f"(подвыборка {N_SUB} строк, min_samples = {DBSCAN_MIN_SAMPLES})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_dbscan_kdist.png", dpi=130)
    plt.close(fig)

    # 4. Визуализация в PCA-2: три метода + истинные метки
    pts2 = X2[sub_idx][vis_idx]
    km_vis = kms_labels_train[sub_idx][vis_idx]
    gmm_vis = gmmb_labels_train[sub_idx][vis_idx]
    db_vis = labels_db[vis_idx]
    y_vis = y_sub[vis_idx]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    cmap10 = plt.get_cmap("tab10")
    cmap20 = plt.get_cmap("tab20")

    # (a) KMeans
    ax = axes[0, 0]
    for i, c in enumerate(sorted(set(km_vis.tolist()))):
        mask = km_vis == c
        ax.scatter(pts2[mask, 0], pts2[mask, 1], s=1.2, alpha=0.35,
                   color=cmap10(i % 10), label=f"Кластер {c} (n={mask.sum():,})".replace(",", " "))
    cent = kmeans_models[k_sil].cluster_centers_[:, :2]
    ax.scatter(cent[:, 0], cent[:, 1], marker="X", s=90, color="black", zorder=5,
               edgecolor="white", linewidth=0.8, label="Центроиды KMeans")
    ax.set_title(f"KMeans, k = {k_sil} (выбор по silhouette)")
    handles, labels = ax.get_legend_handles_labels()
    handles[-1].set_sizes([10])  # компактный маркер центроида в легенде
    ax.legend(handles=handles, labels=labels, fontsize=7.5, markerscale=4, loc="upper right")

    # (b) GMM
    ax = axes[0, 1]
    for i, c in enumerate(sorted(set(gmm_vis.tolist()))):
        mask = gmm_vis == c
        ax.scatter(pts2[mask, 0], pts2[mask, 1], s=1.2, alpha=0.35,
                   color=cmap10(i % 10), label=f"Кластер {c} (n={mask.sum():,})".replace(",", " "))
    ax.set_title(f"GaussianMixture (diag), k = {k_bic} (выбор по BIC в сетке 2…10)")
    ax.legend(fontsize=6.5, markerscale=4, ncol=2, loc="upper right")

    # (c) DBSCAN
    ax = axes[1, 0]
    clusters_db = [c for c in sorted(set(db_vis.tolist())) if c != -1]
    for i, c in enumerate(clusters_db):
        mask = db_vis == c
        ax.scatter(pts2[mask, 0], pts2[mask, 1], s=1.2, alpha=0.35,
                   color=cmap20(i % 20))
    mask_noise = db_vis == -1
    if mask_noise.any():
        ax.scatter(pts2[mask_noise, 0], pts2[mask_noise, 1], s=1.2, alpha=0.25,
                   color="gray", label=f"Шум (n={mask_noise.sum():,})".replace(",", " "))
        ax.legend(fontsize=8, markerscale=4, loc="upper right")
    ax.set_title(f"DBSCAN, eps = {eps_primary:.3f}, min_samples = {DBSCAN_MIN_SAMPLES}\n"
                 f"(кластеров {nc_db}, шум {mask_noise.mean():.1%}; PCA-{N_PCS_DBSCAN})")

    # (d) Истинные метки
    ax = axes[1, 1]
    legit = y_vis == 0
    fraud = y_vis == 1
    ax.scatter(pts2[legit, 0], pts2[legit, 1], s=1.0, alpha=0.15, color="gray",
               label="Легитимные (isFraud = 0)")
    ax.scatter(pts2[fraud, 0], pts2[fraud, 1], s=4.0, alpha=0.65, color="#c44e52",
               label="Мошеннические (isFraud = 1)")
    ax.set_title(f"Истинные метки isFraud (доля fraud {y_vis.mean():.2%})\n"
                 "— используются только для сравнения, не для обучения")
    ax.legend(fontsize=8, markerscale=3, loc="upper right")

    for ax in axes.ravel():
        ax.set_xlabel("Главная компонента 1 (PCA-2)")
        ax.set_ylabel("Главная компонента 2 (PCA-2)")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Кластеризация без учителя в проекции PCA-2 ({cum_var[1]:.1%} дисперсии), "
                 f"{N_VIS} случайных строк train", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_pca2d_methods.png", dpi=130)
    plt.close(fig)

    # 5. Доли fraud по кластерам
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    panels = [
        (fraud_tables[0], f"KMeans, k = {k_sil}"),
        (fraud_tables[2], f"GaussianMixture, k = {k_bic}"),
        (fraud_tables[4], f"DBSCAN, eps = {eps_primary}"),
    ]
    for ax, (tbl, title) in zip(axes, panels):
        x = np.arange(len(tbl))
        colors = ["#c44e52" if c == -1 else "#4c72b0" for c in tbl["cluster"]]
        ax.bar(x, tbl["fraud_rate"] * 100, color=colors)
        ax.axhline(base_rate * 100, color="black", linestyle="--", linewidth=1.2,
                   label=f"Базовая доля fraud = {base_rate:.2%}")
        for xi, (rate, n) in enumerate(zip(tbl["fraud_rate"], tbl["n"])):
            ax.text(xi, rate * 100 + 0.25, f"{rate:.1%}\nn={n:,}".replace(",", " "),
                    ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["кл. %d" % c if c != -1 else "шум (−1)" for c in tbl["cluster"]],
                           fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("Доля мошенничества в кластере, %")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Доля мошенничества по кластерам (сравнение с истинными метками)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_cluster_fraud_rates.png", dpi=130)
    plt.close(fig)

    # 6. Сравнение метрик: кластеры vs истинные метки и детекция fraud
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    ax = axes[0]
    sub_lab = label_df[label_df["eval_set"] == f"subsample_{N_SUB}"].copy()
    sub_lab["name"] = sub_lab["method"].replace({"GaussianMixture": "GMM"}) + ", " + sub_lab["variant"]
    metrics_show = ["ari", "ami", "nmi", "purity"]
    metric_labels = ["ARI", "AMI", "NMI", "Purity"]
    colors = ["#4c72b0", "#c44e52", "#55a868", "#8172b3"]
    x = np.arange(len(sub_lab))
    width = 0.2
    for i, (m, ml, col) in enumerate(zip(metrics_show, metric_labels, colors)):
        ax.bar(x + (i - 1.5) * width, sub_lab[m], width=width, color=col, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels(sub_lab["name"], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Значение метрики")
    ax.set_title(f"Сравнение кластеров с истинными метками isFraud\n(одна подвыборка {N_SUB} строк)")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    ax = axes[1]
    det_plot = []
    for method, variant, rule_part in [
        ("KMeans", "k=2", "венгерское"),
        ("KMeans", f"k={k_sil}", "score"),
        ("GaussianMixture", "k=2", "венгерское"),
        ("GaussianMixture", f"k={k_bic}", "score"),
        ("DBSCAN", f"eps={eps_primary}", "score"),
    ]:
        sel = det_df[(det_df["method"] == method) & (det_df["variant"] == variant)
                     & (det_df["rule"].str.contains(rule_part))]
        if len(sel):
            r = sel.iloc[0]
            name = ("GMM" if method == "GaussianMixture" else method) + ", " + variant
            det_plot.append((name, float(r["roc_auc"]), float(r["pr_auc"])))
    for _, r in sup_df.iterrows():
        name = r["method"].replace(" (с учителем, лаб. 3)", " (с учителем)")
        det_plot.append((name, float(r["roc_auc"]), float(r["pr_auc"])))
    names = [p[0] for p in det_plot]
    rocs = [p[1] for p in det_plot]
    prs = [p[2] for p in det_plot]
    x = np.arange(len(names))
    ax.bar(x - 0.2, rocs, width=0.4, color="#4c72b0", label="ROC-AUC")
    ax.bar(x + 0.2, prs, width=0.4, color="#dd8452", label="PR-AUC")
    ax.axhline(base_rate, color="black", linestyle="--", linewidth=1.1,
               label=f"PR-AUC случайного ранжирования = {base_rate:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Значение метрики на test / подвыборке")
    ax.set_title("Кластеры как детектор мошенничества vs обучение с учителем\n"
                 "(KMeans/GMM — train→test; DBSCAN — in-sample 50k)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_metrics_comparison.png", dpi=130)
    plt.close(fig)

    # 7. Что реально разделяют кластеры (структурные признаки, без использования y)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ct = pd.crosstab(kms_labels_train, raw_cols["ProductCD"], normalize="index")
    order_prod = raw_cols["ProductCD"].value_counts().index.tolist()
    ct = ct[order_prod]
    ax = axes[0]
    bottom = np.zeros(len(ct))
    cmap = plt.get_cmap("tab10")
    for i, prod in enumerate(ct.columns):
        vals = ct[prod].to_numpy()
        ax.bar(ct.index.astype(str), vals, bottom=bottom, color=cmap(i),
               label=f"ProductCD = {prod}")
        bottom += vals
    ax.set_xlabel("Кластер KMeans")
    ax.set_ylabel("Доля транзакций в кластере")
    ax.set_title(f"Состав кластеров KMeans (k={k_sil}) по ProductCD")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, 1.0)

    ax = axes[1]
    prof_km = prof_df[prof_df["method"] == "KMeans"].sort_values("cluster")
    x = np.arange(len(prof_km))
    ax.bar(x, prof_km["share_has_identity"] * 100, color="#55a868",
           label="Доля с записью в identity, %")
    ax.set_ylabel("Доля с has_identity = 1, %", color="#55a868")
    ax.tick_params(axis="y", labelcolor="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"кл. {c} (n={n:,})".replace(",", " ")
                        for c, n in zip(prof_km["cluster"], prof_km["n"])], fontsize=8.5)
    ax.set_xlabel("Кластер KMeans")
    ax2 = ax.twinx()
    ax2.plot(x, prof_km["mean_amount"], color="#c44e52", marker="o",
             label="Средняя сумма, USD")
    ax2.set_ylabel("Средняя TransactionAmt, USD", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")
    ax.set_title(f"Профили кластеров KMeans (k={k_sil}):\nidentity и сумма")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clustering_crosstab_structure.png", dpi=130)
    plt.close(fig)

    # ============================================================ JSON + ОТЧЁТ
    sub_lab = label_df[label_df["eval_set"] == f"subsample_{N_SUB}"].copy()
    best_json = {
        "step": "лабораторная 4: кластеризация без учителя (KMeans, DBSCAN, GaussianMixture)",
        "seed": SEED,
        "no_target_used_in_fitting": True,
        "data": {
            "source": "data/processed/knn_pca_{train,test}.npy (PCA-50, fit без целевой метки)",
            "n_train": int(n_train), "n_test": int(len(X_pca_test)),
            "pca_variance": {"pca2": float(cum_var[1]), "pca10": float(cum_var[9]),
                             "pca20": float(cum_var[19]), "pca50": float(cum_var[49])},
            "subsample_n": N_SUB, "base_fraud_rate_train": base_rate,
        },
        "kmeans": {"k_grid": K_GRID, "k_silhouette": k_sil,
                   "silhouette_best": float(kmeans_df["silhouette"].max()),
                   "inertia_k2": float(kmeans_df.loc[kmeans_df["k"] == 2, "inertia"].iloc[0]),
                   "inertia_k_best": float(kmeans_df.loc[kmeans_df["k"] == k_sil, "inertia"].iloc[0])},
        "gmm": {"k_grid": K_GRID, "k_bic": k_bic, "covariance_type": "diag",
                "bic_min_in_grid": float(gmm_df["bic"].min()),
                "bic_k2": float(gmm_df.loc[gmm_df["k"] == 2, "bic"].iloc[0]),
                "note": "BIC убывает с ростом k — минимум на границе сетки; малого числа гауссовых кластеров нет"},
        "dbscan": {"n_pcs": N_PCS_DBSCAN, "subsample_n": N_SUB,
                   "min_samples": DBSCAN_MIN_SAMPLES, "eps_knee": eps_knee,
                   "eps_primary": eps_primary, "n_clusters": int(nc_db),
                   "noise_share": float((labels_db == -1).mean()),
                   "eps_grid": dbscan_df.to_dict(orient="records")},
        "label_metrics_subsample_50k": sub_lab.to_dict(orient="records"),
        "label_metrics_full_train": label_df[label_df["eval_set"] == "train_full"].to_dict(orient="records"),
        "detection_metrics": det_df.to_dict(orient="records"),
        "supervised_reference": sup_df.to_dict(orient="records"),
        "cluster_fraud_rates": fraud_df.to_dict(orient="records"),
        "robustness_no_y_selected_v_features": robust_df.to_dict(orient="records"),
    }
    (REPORTS_DIR / "clustering_best.json").write_text(
        json.dumps(best_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- Markdown
    def md_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    md: list[str] = []
    add = md.append
    add("# Лабораторная 4. Кластеризация без учителя: KMeans, DBSCAN, GaussianMixture")
    add("")
    add("> Скрипт: `scripts/08_clustering.py`; утилиты: `src/clustering.py`; "
        "seed = 42. Целевая метка `isFraud` **не использовалась при обучении** "
        "(ни в PCA, ни в выборе k/eps, ни в самих алгоритмах) — только для сравнения "
        "полученных кластеров с истинными метками.")
    add("")
    add("## 1. Данные и протокол")
    add("")
    add(f"- Данные и препроцессинг — те же, что в лабораторной 3: `knn_scaled` "
        f"(295 признаков: медианная импутация, индикаторы пропусков, signed log1p, "
        f"RobustScaler, клиппинг; всё `fit` на train без метки), затем PCA.")
    add(f"- `PCA-50` (98.6% дисперсии) уже был обучен на train без целевой метки. "
        f"Для кластеризации взяты первые компоненты: **PCA-{N_PCS_VIZ}** "
        f"({cum_var[1]:.1%} дисперсии) — только визуализация; **PCA-{N_PCS_DBSCAN}** "
        f"({cum_var[9]:.1%}) — DBSCAN; **PCA-{N_PCS_CLUSTER}** ({cum_var[19]:.1%}) — "
        f"KMeans и GMM.")
    add("- **Оговорка о признаках.** Набор `knn_scaled` унаследован из лабораторной 3; "
        "в нём 30 V-признаков были отобраны по |corr| с `isFraud` на train (шаг 4–7 "
        "лаб. 3). Это не утечка test и не влияет на сами алгоритмы кластеризации, но "
        "означает, что пространство признаков частично строилось с участием метки. "
        "Ниже (раздел 6) приведена проверка устойчивости без этих 30 признаков.")
    add(f"- Объекты: train {n_train} строк (для KMeans/GMM — полный train; для DBSCAN, "
        f"silhouette и честного сравнения методов — одна и та же случайная подвыборка "
        f"{N_SUB} строк, seed 42, **без использования меток**).")
    add(f"- Базовая доля мошенничества: train {base_rate:.3%}, test {y_test.mean():.3%} "
        f"(дисбаланс ~27.6 : 1).")
    add("")
    add("## 2. Выбор параметров без учителя")
    add("")
    add(f"**KMeans (PCA-{N_PCS_CLUSTER}).** Инерция (WCSS) и silhouette на подвыборке "
        f"10 000 строк:")
    add("")
    km_show = kmeans_df.copy()
    km_show["inertia"] = km_show["inertia"].map(lambda v: f"{v:,.0f}".replace(",", " "))
    km_show["silhouette"] = km_show["silhouette"].round(4)
    add(md_table(km_show))
    add("")
    add(f"Silhouette максимален при **k = {k_sil}** ({kmeans_df['silhouette'].max():.4f}); "
        "на графике инерции излом также виден в районе k = 3–4. "
        f"Выбрано k = {k_sil} (без учителя). Дополнительно сохранено k = 2 — для прямого "
        "сопоставления с бинарными истинными метками (мошенник / не мошенник).")
    add("")
    add(f"**GaussianMixture (diag, PCA-{N_PCS_CLUSTER}).** BIC и AIC:")
    add("")
    gm_show = gmm_df.copy()
    gm_show["bic"] = gm_show["bic"].map(lambda v: f"{v:,.0f}".replace(",", " "))
    gm_show["aic"] = gm_show["aic"].map(lambda v: f"{v:,.0f}".replace(",", " "))
    gm_show["lower_bound"] = gm_show["lower_bound"].round(1)
    add(md_table(gm_show[["k", "bic", "aic", "converged", "n_iter", "lower_bound"]]))
    add("")
    add(f"BIC **продолжает убывать** с ростом k, минимум в сетке 2…10 достигается на "
        f"границе (k = {k_bic}). Это означает, что естественного малого числа "
        "гауссовых кластеров у данных нет: смесь с большим числом компонент всё лучше "
        "описывает плотность (как и ожидалось для 472 тыс. разнородных транзакций). "
        "k ограничено сверху (10) для интерпретируемости; k = 2 сохранено для "
        "сравнения с бинарными метками.")
    add("")
    add(f"**DBSCAN (PCA-{N_PCS_DBSCAN}, подвыборка {N_SUB} строк).** "
        f"min_samples = {DBSCAN_MIN_SAMPLES} (эвристика 2·d). eps выбран по колену "
        f"графика k-расстояний (без учителя): **eps = {eps_knee:.3f}**. "
        f"Чувствительность к eps:")
    add("")
    db_show = dbscan_df.copy()
    db_show["noise_share"] = (db_show["noise_share"] * 100).round(2).astype(str) + "%"
    db_show["silhouette_non_noise"] = db_show["silhouette_non_noise"].round(4)
    add(md_table(db_show))
    add("")
    add(f"При eps = {eps_primary:.3f}: **{nc_db} кластеров**, шум "
        f"{(labels_db == -1).mean():.1%}. При меньшем eps (0.6–0.8× колена) кластеров "
        "десятки, а шум 8–18%; при большем — кластеры укрупняются, шум падает до "
        "0.4–1.3%. DBSCAN чувствителен к eps — типичная проблема плотностной "
        "кластеризации в многомерном пространстве.")
    add("")
    add("## 3. Сравнение кластеров с истинными метками isFraud")
    add("")
    add("Метрики согласованности меток кластеризации с истинными метками (чем ближе "
        "ARI/AMI/NMI к 1, тем лучше кластеры совпадают с классами; 0 — случайное "
        "согласование). Purity — доля объектов в «своём» кластере большинства "
        "(растёт с числом кластеров, поэтому сравнивать её между методами с разным k "
        "нужно осторожно).")
    add("")
    sub_show = sub_lab[["method", "variant", "n_clusters", "noise_share", "ari", "ami",
                        "nmi", "homogeneity", "completeness", "v_measure", "purity"]].copy()
    for c in ["noise_share"]:
        sub_show[c] = (sub_show[c] * 100).round(2).astype(str) + "%"
    for c in ["ari", "ami", "nmi", "homogeneity", "completeness", "v_measure", "purity"]:
        sub_show[c] = sub_show[c].round(4)
    add(f"**Одна и та же подвыборка {N_SUB} строк (все три метода):**")
    add("")
    add(md_table(sub_show))
    add("")
    full_show = label_df[label_df["eval_set"] == "train_full"][
        ["method", "variant", "n_clusters", "ari", "ami", "nmi", "homogeneity",
         "completeness", "v_measure", "purity"]].copy()
    for c in ["ari", "ami", "nmi", "homogeneity", "completeness", "v_measure", "purity"]:
        full_show[c] = full_show[c].round(4)
    add("**Полный train (472 432 строки, KMeans и GMM):**")
    add("")
    add(md_table(full_show))
    add("")
    db_non_noise = label_df[label_df["eval_set"].str.contains("non_noise")]
    if len(db_non_noise):
        r = db_non_noise.iloc[0]
        add(f"DBSCAN без шума (n = {int(r['n'])}): ARI = {r['ari']:+.4f}, AMI = {r['ami']:.4f}, "
            f"NMI = {r['nmi']:.4f}, purity = {r['purity']:.4f}.")
        add("")
    ari_min, ari_max = sub_lab["ari"].min(), sub_lab["ari"].max()
    ami_min, ami_max = sub_lab["ami"].min(), sub_lab["ami"].max()
    nmi_min, nmi_max = sub_lab["nmi"].min(), sub_lab["nmi"].max()
    pur_min, pur_max = sub_lab["purity"].min(), sub_lab["purity"].max()
    add(f"**Интерпретация.** ARI на подвыборке {N_SUB} строк: от {ari_min:+.4f} до "
        f"{ari_max:+.4f}; AMI — от {ami_min:.4f} до {ami_max:.4f}; NMI — от {nmi_min:.4f} "
        f"до {nmi_max:.4f}. Разбиение на кластеры **почти не согласуется** с делением "
        "на мошеннические и легитимные транзакции. Purity "
        + (f"({pur_min:.3f})" if pur_max - pur_min < 0.002 else f"({pur_min:.3f}–{pur_max:.3f})")
        + " обманчиво высока: доля fraud всего "
        f"{base_rate:.2%}, поэтому «назначить все объекты классом 0» уже даёт purity "
        f"{1 - base_rate:.2%}. Здесь purity одинакова у всех методов "
        f"({pur_min:.3f}), потому что в каждом кластере большинство — легитимные "
        "транзакции; в общем случае purity растёт с числом кластеров, поэтому как "
        "критерий сравнения она не показательна.")
    add("")
    add("## 4. Доли мошенничества по кластерам")
    add("")
    for tbl, name in [(fraud_tables[0], f"KMeans, k = {k_sil} (train)"),
                      (fraud_tables[1], "KMeans, k = 2 (train)"),
                      (fraud_tables[2], f"GaussianMixture, k = {k_bic} (train)"),
                      (fraud_tables[3], "GaussianMixture, k = 2 (train)"),
                      (fraud_tables[4], f"DBSCAN, eps = {eps_primary} (подвыборка 50k)")]:
        t = tbl[["cluster", "n", "n_fraud", "fraud_rate", "lift"]].copy()
        t["fraud_rate"] = (t["fraud_rate"] * 100).round(2).astype(str) + "%"
        t["lift"] = t["lift"].round(2)
        add(f"**{name}:**")
        add("")
        add(md_table(t))
        add("")
    km_t, gm_t, db_t = fraud_tables[0], fraud_tables[2], fraud_tables[4]
    db_nn = db_t[db_t["cluster"] != -1]
    db_noise_row = db_t[db_t["cluster"] == -1]
    noise_txt = ""
    if len(db_noise_row):
        nr = db_noise_row.iloc[0]
        noise_txt = (f" Шум DBSCAN (−1): n = {int(nr['n'])}, доля fraud {nr['fraud_rate']:.2%} "
                     f"(lift {nr['lift']:.2f}) — выше базовой, но это {nr['n'] / N_SUB:.1%} "
                     f"подвыборки и {nr['n_fraud'] / y_sub.sum():.1%} всех мошенничеств "
                     f"подвыборки: шум — это плотностно изолированные точки, а не "
                     f"преимущественно мошенничество.")
    add(f"Во всех методах доля мошенничества в кластерах колеблется около базовой "
        f"({base_rate:.2%}), но кластеров, состоящих преимущественно из мошенничества, "
        f"нет: у KMeans (k = {k_sil}) — от {km_t['fraud_rate'].min():.2%} до "
        f"{km_t['fraud_rate'].max():.2%} (lift {km_t['lift'].min():.2f}–"
        f"{km_t['lift'].max():.2f}), у GMM (k = {k_bic}) — от "
        f"{gm_t['fraud_rate'].min():.2%} до {gm_t['fraud_rate'].max():.2%} (lift "
        f"{gm_t['lift'].min():.2f}–{gm_t['lift'].max():.2f}), у DBSCAN — от "
        f"{db_nn['fraud_rate'].min():.2%} до {db_nn['fraud_rate'].max():.2%} (lift до "
        f"{db_nn['lift'].max():.2f}). Максимальная доля fraud в отдельном кластере — "
        f"{gm_t['fraud_rate'].max():.1%} (GMM, k = {k_bic})." + noise_txt)
    add("")
    add("## 5. Кластеры как «детектор мошенничества» vs обучение с учителем")
    add("")
    add("Протокол: кластеры обучены без учителя; на train для каждого кластера "
        "считается доля мошенничества (профиль риска), и эта доля используется как "
        "score для test (для KMeans/GMM). Для k = 2 дополнительно выполнено "
        "оптимальное венгерское сопоставление кластеров с классами. DBSCAN не имеет "
        "`predict` — оценка на той же подвыборке 50k (in-sample).")
    add("")
    det_show = det_df[["method", "variant", "protocol", "rule", "precision", "recall",
                       "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]].copy()
    for c in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        det_show[c] = det_show[c].round(4)
    det_show = det_show.rename(columns={"method": "метод", "variant": "вариант",
                                        "protocol": "протокол", "rule": "правило"})
    add(md_table(det_show))
    add("")
    sup_show = sup_df.copy().round(4)
    add("**Супервизированные ориентиры из лабораторной 3 (test):**")
    add("")
    add(md_table(sup_show))
    add("")
    def _det(method, variant, rule_part):
        sel = det_df[(det_df["method"] == method) & (det_df["variant"] == variant)
                     & (det_df["rule"].str.contains(rule_part))]
        return sel.iloc[0]

    km2 = _det("KMeans", "k=2", "венгерское")
    gm2 = _det("GaussianMixture", "k=2", "венгерское")
    kmk = _det("KMeans", f"k={k_sil}", "score")
    gmk = _det("GaussianMixture", f"k={k_bic}", "score")
    dbm = _det("DBSCAN", f"eps={eps_primary}", "score")
    top1_rows = det_df[det_df["rule"].str.contains("топ-1")]
    add(f"**Интерпретация.** Лучший «кластерный детектор» — GMM k = {k_bic} "
        f"(score = доля fraud кластера, train→test): ROC-AUC {gmk['roc_auc']:.3f}, "
        f"PR-AUC {gmk['pr_auc']:.3f}. KMeans k = {k_sil}: ROC-AUC {kmk['roc_auc']:.3f}, "
        f"PR-AUC {kmk['pr_auc']:.3f}. Для k = 2 (венгерское сопоставление кластеров с "
        f"классами): KMeans ROC-AUC {km2['roc_auc']:.3f}, PR-AUC {km2['pr_auc']:.3f}, "
        f"recall {km2['recall']:.3f} при precision {km2['precision']:.3f}; GMM ROC-AUC "
        f"{gm2['roc_auc']:.3f}, PR-AUC {gm2['pr_auc']:.3f}, recall {gm2['recall']:.3f} "
        f"при precision {gm2['precision']:.3f}. DBSCAN (in-sample 50k): ROC-AUC "
        f"{dbm['roc_auc']:.3f}, PR-AUC {dbm['pr_auc']:.3f}. Всё это лишь немного выше "
        f"случайного уровня PR-AUC ({base_rate:.3f}) и в разы хуже даже kNN (ROC-AUC "
        "0.823, PR-AUC 0.508) и на порядок хуже LightGBM (0.974 / 0.864). Правило "
        f"«топ-1 кластер — мошеннический» даёт precision "
        f"{top1_rows['precision'].min():.3f}–{top1_rows['precision'].max():.3f}, recall "
        f"{top1_rows['recall'].min():.3f}–{top1_rows['recall'].max():.3f}, F1 "
        f"{top1_rows['f1'].min():.3f}–{top1_rows['f1'].max():.3f} — очень много ложных "
        "тревог. У GMM рост k с 2 до 10 немного улучшает ранжирование (кластеры "
        "мельче и точнее описывают локальную долю fraud), но ARI при этом падает "
        "почти до нуля (0.080 → 0.002). Для k = 2 ROC-AUC совпадает с "
        "balanced accuracy, т.к. score принимает всего два значения (доля fraud "
        "кластера) — ROC-AUC в этом случае вырожден.")
    add("")
    add("## 6. Проверка устойчивости: без 30 V-признаков, отобранных по корреляции с y")
    add("")
    add(f"Набор `knn_scaled` из лаб. 3 содержит 30 V-признаков, отобранных по |corr| с "
        f"`isFraud` на train. Чтобы убедиться, что выводы не зависят от этого отбора, "
        f"кластеризация повторена на {int(keep_mask.sum())} признаках без них "
        f"(PCA-{N_PCS_CLUSTER} заново обучен на train без метки, объясняет "
        f"{var_red20:.1%} дисперсии; те же k = {k_sil} / {k_bic}, eps DBSCAN = {eps_red:.4f} "
        f"по колену k-расстояний; оценка на той же подвыборке 50k):")
    add("")
    rb_show = robust_df[["method", "variant", "n_clusters", "noise_share", "ari", "ami",
                         "nmi", "purity"]].copy()
    rb_show["noise_share"] = (rb_show["noise_share"] * 100).round(2).astype(str) + "%"
    for c in ["ari", "ami", "nmi", "purity"]:
        rb_show[c] = rb_show[c].round(4)
    add(md_table(rb_show))
    add("")
    rb_km = robust_df[robust_df["method"] == "KMeans"].iloc[0]
    add(f"Результаты практически совпадают с основными: ARI KMeans = {rb_km['ari']:+.4f} "
        f"(было {sub_lab.loc[(sub_lab['method'] == 'KMeans') & (sub_lab['variant'] == f'k={k_sil}'), 'ari'].iloc[0]:+.4f}), "
        "AMI/NMI остаются ~0.01–0.02, purity 0.965. Вывод «кластеры не выделяют "
        "мошенничество» не зависит от y-зависимого отбора V-признаков.")
    add("")
    add("## 7. Что кластеры реально разделяют")
    add("")
    add(f"Профили кластеров KMeans (k = {k_sil}) по структурным признакам "
        "(использованы только для интерпретации, в обучении не участвовали):")
    add("")
    pk = prof_df[prof_df["method"] == "KMeans"][
        ["cluster", "n", "share_has_identity", "mean_amount", "median_amount",
         "top_ProductCD", "top_ProductCD_share", "top_card6", "top_card6_share"]].copy()
    pk["share_has_identity"] = (pk["share_has_identity"] * 100).round(1).astype(str) + "%"
    pk["mean_amount"] = pk["mean_amount"].round(1)
    pk["median_amount"] = pk["median_amount"].round(1)
    pk["top_ProductCD_share"] = (pk["top_ProductCD_share"] * 100).round(1).astype(str) + "%"
    pk["top_card6_share"] = (pk["top_card6_share"] * 100).round(1).astype(str) + "%"
    add(md_table(pk))
    add("")
    add("Кластеры отражают **структуру данных, а не мошенничество**: они различаются "
        "типом продукта (`ProductCD`), типом карты (`card6`), наличием записи в "
        "`identity` и средней суммой транзакции. Мошеннические транзакции "
        "«размазаны» по всем кластерам, потому что в пространстве признаков они не "
        "образуют отдельной плотной группы: их признаки — это сочетания обычных "
        "значений (тип продукта, сумма, счётчики, устройство), а не отдельная область.")
    add("")
    add("## 8. Визуализация (PCA-2)")
    add("")
    add("- `figures/clustering_pca2d_methods.png` — 2×2: KMeans (k=%d), GMM (k=%d), "
        "DBSCAN (eps=%.3f, шум серым) и истинные метки isFraud в проекции PCA-2 "
        "(%.1f%% дисперсии, 30 000 случайных строк train)." % (k_sil, k_bic, eps_primary, cum_var[1] * 100))
    add("- `figures/clustering_pca_variance.png` — объяснённая дисперсия PCA и отметки "
        "PCA-2 / PCA-10 / PCA-20.")
    add("- `figures/clustering_k_selection.png` — инерция и silhouette KMeans, BIC/AIC GMM.")
    add("- `figures/clustering_dbscan_kdist.png` — k-расстояния и выбранное eps.")
    add("- `figures/clustering_cluster_fraud_rates.png` — доля fraud по кластерам.")
    add("- `figures/clustering_metrics_comparison.png` — ARI/AMI/NMI/purity и "
        "ROC-AUC/PR-AUC (кластеры vs обучение с учителем).")
    add("- `figures/clustering_crosstab_structure.png` — состав кластеров KMeans по "
        "ProductCD и профили identity/сумма.")
    add("")
    add("## 9. Выводы")
    add("")
    db_noise_rate = float(db_noise_row["fraud_rate"].iloc[0]) if len(db_noise_row) else float("nan")
    add(f"1. **Кластеризация без учителя не выделяет мошенничество.** ARI на подвыборке "
        f"50k: {ari_min:+.4f}…{ari_max:+.4f}, AMI/NMI: {ami_min:.4f}…{ami_max:.4f}; доли "
        f"fraud по кластерам близки к базовой {base_rate:.2%} (максимум "
        f"{gm_t['fraud_rate'].max():.1%} в одном кластере GMM, lift до "
        f"{gm_t['lift'].max():.2f}). Кластеры описывают структуру транзакций (тип "
        "продукта, карта, identity, сумма), а не класс мошенничества.")
    add(f"2. **KMeans** (k = {k_sil} по silhouette {kmeans_df['silhouette'].max():.4f}) и "
        f"**GaussianMixture** (k = {k_bic} по BIC в сетке 2…10; BIC убывает с ростом k — "
        "малого числа гауссовых кластеров нет) дают слабое согласование с истинными "
        f"метками (ARI {ari_min:+.4f}…{ari_max:+.4f}) и как «детектор» дают ROC-AUC "
        f"{kmk['roc_auc']:.3f}–{gmk['roc_auc']:.3f} и PR-AUC {kmk['pr_auc']:.3f}–"
        f"{gmk['pr_auc']:.3f} (k = 2: ROC-AUC {min(km2['roc_auc'], gm2['roc_auc']):.3f}–"
        f"{max(km2['roc_auc'], gm2['roc_auc']):.3f}, PR-AUC "
        f"{min(km2['pr_auc'], gm2['pr_auc']):.3f}–{max(km2['pr_auc'], gm2['pr_auc']):.3f}).")
    add(f"3. **DBSCAN** (eps = колено k-расстояний = {eps_primary:.3f}, PCA-{N_PCS_DBSCAN}, "
        f"50 тыс. строк) находит {nc_db} плотностных кластеров и "
        f"{(labels_db == -1).mean():.1%} шума; шум — плотностно изолированные точки "
        f"(доля fraud в них {db_noise_rate:.2%} против "
        f"{base_rate:.2%} в среднем), а не готовый «кластер мошенничества». DBSCAN "
        "чувствителен к eps и плохо масштабируется на 472 тыс. строк.")
    add("4. **Почему так.** Мошенничество — редкий класс (3.5%), который не образует "
        "компактного кластера или плотной области в пространстве признаков: "
        "мошеннические транзакции похожи на легитимные по отдельным признакам и "
        "отличаются лишь нелинейными сочетаниями. Алгоритмы кластеризации без "
        "учителя оптимизируют компактность/плотность/правдоподобие, а не разделение "
        "классов, поэтому для детекции мошенничества нужен обученный с учителем "
        "классификатор (LightGBM: PR-AUC 0.864, ROC-AUC 0.974).")
    add("5. **Где кластеризация полезна.** Для сегментации транзакций/клиентов "
        "(группы по продукту, карте, устройству, сумме), для разведочного анализа и "
        "поиска аномалий (шум DBSCAN), но не как замена supervised-детектору.")
    add("")
    add("## 10. Ограничения")
    add("")
    add("- KMeans/GMM кластеризовались в PCA-20 (91.9% дисперсии), DBSCAN — в PCA-10 "
        "(83.7%), визуализация — в PCA-2 (35.2%): разные подпространства; для "
        "DBSCAN это вынужденный компромисс (плотность в 20+ измерениях деградирует).")
    add("- DBSCAN и silhouette считались на подвыборке 50 тыс. строк (и 10 тыс. для "
        "silhouette): полный train для DBSCAN вычислительно недоступен (O(n²)); "
        "KMeans/GMM обучены на полном train.")
    add("- DBSCAN не имеет `predict` для новых объектов — оценка in-sample; "
        "венгерское сопоставление для k = 2 — оптимистичная оценка (сопоставление "
        "подбирается по истинным меткам train).")
    add("- Метрики ARI/AMI/NMI зависят от числа кластеров; purity растёт с k; "
        "сравнение методов с разным k по purity некорректно (поэтому приведены ARI/AMI/NMI).")
    add("- GMM с диагональной ковариацией в PCA-пространстве (компоненты "
        "некоррелированы — диагональная модель естественна); полная ковариация и "
        "большие k могли бы дать иное разбиение, но BIC и так не имеет минимума.")
    add("")
    add("## 11. Артефакты")
    add("")
    add("- `reports/clustering_label_metrics.csv` — метрики «кластеры vs истинные метки»;")
    add("- `reports/clustering_detection_metrics.csv` — метрики детекции fraud по кластерам;")
    add("- `reports/clustering_cluster_fraud_rates.csv` — доли fraud по кластерам;")
    add("- `reports/clustering_cluster_profiles.csv` — профили кластеров;")
    add("- `reports/clustering_kmeans_k_selection.csv`, `clustering_gmm_k_selection.csv`, "
        "`clustering_dbscan_eps.csv` — выбор параметров без учителя;")
    add("- `reports/clustering_supervised_reference.csv` — ориентиры с учителем;")
    add("- `reports/clustering_no_y_selection_check.csv` — проверка устойчивости без "
        "30 V-признаков, отобранных по корреляции с y;")
    add("- `reports/clustering_best.json` — сводка; `artifacts/clustering_labels.npz` — "
        "метки кластеров;")
    add("- `reports/figures/clustering_*.png` — 7 графиков.")
    (REPORTS_DIR / "clustering_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log("\n" + "=" * 78)
    log(f"ИТОГ: KMeans k={k_sil} (silhouette), GMM k={k_bic} (BIC, минимум на границе), "
        f"DBSCAN eps={eps_primary} ({nc_db} кластеров, шум {(labels_db == -1).mean():.1%}).")
    ari_kms = float(sub_lab[(sub_lab["method"] == "KMeans")
                            & (sub_lab["variant"] == f"k={k_sil}")]["ari"].iloc[0])
    log(f"ARI (50k): KMeans k={k_sil} ARI={ari_kms:+.4f}; согласование кластеров "
        "с isFraud близко к нулю.")
    log(f"Готово за {time.time() - t_start:.1f} с. Отчёт: reports/clustering_summary.md")
    log("=" * 78)


if __name__ == "__main__":
    main()
