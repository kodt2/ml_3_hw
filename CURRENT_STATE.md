# CURRENT_STATE.md — актуальное состояние работ

> Этот файл **обязателен к обновлению после каждого выполненного шага**:
> статус, что сделано, принятые решения, артефакты, следующий шаг, блокеры.
> Последнее обновление: 2026-12-29 (ветки `main`, `clustering`, `presentation`
> опубликованы в `origin` = `https://github.com/kodt2/ml_3_hw`).

## Кратко

- **Текущая ветка:** `presentation` (ответвлена от `clustering`; включает лаб. 3,
  лаб. 4 и доклад). В `main` — лаб. 3, в `clustering` — лаб. 3 + лаб. 4.
- **Текущий шаг:** доклад (презентация) по плану из 11 пунктов — выполнен.
- **Следующий шаг:** нет.
- **Блокеры:** нет.

## Доклад (ветка `presentation`)

| Шаг | Описание | Статус |
|-----|----------|--------|
| P1 | `scripts/09_presentation.py`: генерация 14 слайдов 16:9 (`reports/presentation/slides.pdf`) по артефактам | ✅ выполнено |
| P2 | Текст доклада `reports/presentation/doklad.md` (ответы на 11 пунктов плана + вопросы), обновление README/CURRENT_STATE | ✅ выполнено |

- **План доклада → слайды:** задача и данные (2), пропуски и дисбаланс (3),
  диаграммы рассеивания и корреляции (4–5), предобработка (6), сравнение моделей
  (7), лучший метод LightGBM и его ошибка (8, 10), худший метод LogisticRegression
  (9), PCA (11), кластеризация (12–13), выводы (14).
- **Ключевые числа доклада:** N = 590 540, d = 433 (→ 628 / 295 → PCA-50), K = 2;
  fraud 3.50% (27.6 : 1); пропуски в 414 из 433 колонок (MNAR); лучший — LightGBM
  (PR-AUC 0.864, ROC-AUC 0.974, F1 0.776, ошибка 1.31%, FN 1 450 из 4 133; с весами
  и порогом 0.354 — F1 0.839, recall 0.809); худший — LogisticRegression (PR-AUC
  0.472, F1 0.406, ошибка 2.74%, FN 3 028 из 4 133); kNN k=3: PR-AUC 0.508, F1 0.598,
  ошибка 2.29%; PCA помог kNN/линейным и визуализации, деревьям не нужен;
  кластеризация: ARI ≤ 0.08, PR-AUC ≤ 0.09 — мошенничество без меток не выделяется.
- **Артефакты:** `reports/presentation/slides.pdf` (14 слайдов, ~2 МБ),
  `reports/presentation/doklad.md`, `reports/figures/pres_missing_summary.png`
  (слайд-график пропусков), превью слайдов — `/tmp/slides_preview/` (не коммитятся).

## Лабораторная 4: кластеризация без учителя (ветка `clustering`)

| Шаг | Описание | Статус |
|-----|----------|--------|
| C1 | `src/clustering.py` + `scripts/08_clustering.py`: KMeans, DBSCAN, GaussianMixture (PCA, без использования `isFraud`) | ✅ выполнено |
| C2 | Сравнение кластеров с истинными метками, графики PCA-2, отчёт `reports/clustering_summary.md` | ✅ выполнено |
| C3 | Обновление `README.md`, `reports/REPORT.md` (часть II), `CURRENT_STATE.md` | ✅ выполнено |

- **Данные:** те же `knn_scaled` → PCA-50 (fit без метки); KMeans/GMM — PCA-20
  (91.9% дисперсии) на полном train (472 432); DBSCAN — PCA-10 (83.7%) на случайной
  подвыборке 50 000 строк; визуализация — PCA-2 (35.2%). `isFraud` использовалась
  ТОЛЬКО для оценки.
- **Параметры (выбор без учителя):** KMeans k = 3 (silhouette 0.3638; также k = 2 для
  сопоставления с бинарными метками); GMM diag k = 10 (BIC убывает с ростом k —
  минимум на границе сетки 2…10); DBSCAN eps = 3.694 (колено k-расстояний,
  min_samples = 20) → 12 кластеров, шум 3.1%.
- **Сравнение с истинными метками (подвыборка 50k):** ARI 0.002–0.080, AMI/NMI
  0.010–0.023, purity 0.965 (одинакова у всех — обманчива); доли fraud по кластерам:
  KMeans k=3 — 2.13/6.62/9.19%, GMM k=10 — 0.85–12.03%, DBSCAN — 0–9.0%, шум 6.95%.
- **Кластеры как детектор (score = доля fraud кластера):** ROC-AUC 0.597–0.721,
  PR-AUC 0.052–0.087 — в разы хуже kNN (0.823/0.508) и LightGBM (0.974/0.864).
- **Профили кластеров:** отражают ProductCD (C/W), card6 (credit/debit), наличие
  identity (99.9–100% vs 0.2%) и сумму — структуру данных, а не мошенничество.
- **Проверка устойчивости:** без 30 V-признаков, отобранных по |corr| с y в лаб. 3
  (265 признаков, PCA-20 = 92.1%): ARI KMeans 0.0646, GMM 0.0043, DBSCAN 0.0420 —
  выводы не меняются (`reports/clustering_no_y_selection_check.csv`).
- **Независимое ревью (субагент-ревьюер):** вердикт «готово», blocker/major не
  найдено; мелкие замечания (литералы в тексте, подпись таблицы в REPORT.md,
  оговорка про отбор V-признаков, сноска про ROC-AUC при k=2, центроиды на графике)
  исправлены.
- **Артефакты:** `reports/clustering_summary.md`, `reports/clustering_*.csv`,
  `reports/clustering_best.json`, `reports/figures/clustering_*.png` (7 шт.),
  `artifacts/clustering_labels.npz` (gitignored).

## Статус шагов

| Шаг | Описание | Статус |
|-----|----------|--------|
| 0.1 | `.venv` Python 3.12 + зависимости | ✅ выполнено |
| 0.2 | Скачивание данных Kaggle в `data/raw/` | ✅ выполнено |
| 0.3 | Проверка GPU | ✅ выполнено |
| 0 | Описание задачи словами | ✅ выполнено |
| 1 | Чтение и объединение данных | ✅ выполнено |
| 2 | Train/test split (стратифицированный, seed 42) | ✅ выполнено |
| 3 | EDA: визуализация, статистики, корреляции | ✅ выполнено |
| 4 | Выбросы | ✅ выполнено |
| 5 | Пропущенные значения | ✅ выполнено |
| 6 | Категориальные признаки | ✅ выполнено |
| 7 | Нормализация | ✅ выполнено |
| 8 | kNN (+ выбор метода) | ✅ выполнено |
| 9 | Метрики, матрицы рассогласования, подбор k | ✅ выполнено |
| 10 | (опц.) Другие классификаторы | ✅ выполнено |
| 11 | (опц.) Дисбаланс классов | ✅ выполнено |
| 12 | (опц.) Удаление коррелированных признаков | ✅ выполнено |
| 13 | Выводы, отчёт, README | ✅ выполнено |

Легенда: ⬜ не начат · 🟨 в работе · ✅ выполнено · ⛔ заблокировано.

## Сделано

- **Шаги 0.1–0.3.** `.venv` Python 3.12 через `uv sync` (numpy 2.5.5, pandas 3.1.2,
  scikit-learn 1.10.0, lightgbm 4.7.0, xgboost 3.5.0, catboost 1.2.10, faiss-cpu
  1.16.1, imbalanced-learn, matplotlib, seaborn, missingno, jupyter). Данные IEEE-CIS
  в `data/raw/`. GPU 2×RTX 3060 12 ГБ; проверено, что LightGBM (`device_type="gpu"`),
  XGBoost (`device="cuda"`) и CatBoost (`task_type="GPU"`) работают.
- **Шаги 0–2** (`src/data.py`, `scripts/01_load_split.py`, `reports/01_data_summary.txt`,
  `reports/column_summary.csv`). Задача описана в `reports/REPORT.md` и `README.md`.
  train_transaction (590 540 × 394) + train_identity (144 233 × 41) → left join
  590 540 × 435, downcast до float32 (1.13 ГБ), `has_identity` (24.42% строк).
  `isFraud`: 3.499% fraud (дисбаланс 27.6 : 1). Стратифицированный сплит 80/20,
  seed 42: train 472 432 (fraud 3.4989%), test 118 108 (fraud 3.4993%);
  `data/processed/{train,test}.parquet`, `split_meta.json`.
- **Шаг 3** (`scripts/02_eda.py`, `reports/eda_summary.md`, `reports/eda_*.csv`,
  `reports/figures/eda_*.png`). EDA только на train: дисбаланс, распределения
  (`TransactionAmt` skew 15.98 → 0.49 после log1p), время (доля fraud по дням
  1.09–7.59%, пик в 07:00 — 10.79%), категории (`ProductCD` C — 11.67% против 2.05%
  у W), связь с таргетом (топ — V257 r = 0.382), корреляции (1 002 пары |r| > 0.9,
  868 внутри V*), пропуски (MNAR: `has_identity=1` → 7.92% fraud против 2.11%),
  выбросы (IQR; fraud среди выбросов `TransactionAmt` 5.07% против 3.30%).
- **Шаги 4–7** (`src/preprocessing.py`, `scripts/03_preprocess.py`,
  `reports/03_preprocess_summary.txt`, `reports/preproc_outliers.csv`,
  `reports/preproc_missing_after.csv`). Выбросы не удалялись (реальные события,
  несут сигнал); `log1p` суммы, signed log1p 73 скошенных признаков, RobustScaler,
  клиппинг [−10, 10]. Удалены 74 колонки с > 85% пропусков; медиана (fit на train) +
  249 индикаторов (tree) / 115 индикаторов 1–70% + `has_identity` (kNN); label-кодирование
  26 строковых категорий, frequency encoding 36 категориальных (14 в tree), one-hot
  22 низкокардинальных (kNN). Tree-набор 628 признаков (без масштабирования);
  kNN-набор 295 признаков → PCA 50 (98.6% дисперсии). Проверено: NaN/inf нет.
- **Шаги 8–9** (`scripts/04_knn.py`, `reports/knn_summary.md`, `reports/knn_*.csv`,
  `reports/knn_best.json`, `reports/figures/knn_*.png`). Точный kNN (FAISS
  `IndexFlatL2`, полный train 472 432 × 50, 8 потоков CPU); сетка k = 1…31 одним
  поиском; train-метрики — leave-one-out (self исключён); 3-кратная CV на train.
  Выбрано **k = 3** (CV-F1 0.5547 ± 0.0051): test F1 0.5978, recall 0.486,
  precision 0.776, PR-AUC 0.508, ROC-AUC 0.823; матрица рассогласования test:
  TN 113 396, FP 579, FN 2 124, TP 2 009. Distance-weighted k = 3: F1 0.6240,
  PR-AUC 0.5792. k = 1 переобучается (PR-AUC 0.373), k = 31 недообучается
  (recall 0.261). Время: поиск test 51.6 с, train 291.8 с, CV 134.4 с.
- **Шаг 10** (`scripts/05_models.py`, `reports/models_summary.md`,
  `reports/models_comparison.csv`, `reports/models_confusion_matrices.csv`,
  `reports/models_best.json`, `reports/figures/models_*.png`). GPU 0 для бустингов;
  early stopping на 10% train (47 244), test не использовался. Test (порог 0.5):
  LightGBM F1 0.7761 / PR-AUC 0.8640 / ROC-AUC 0.9742; XGBoost 0.7764 / 0.8574 /
  0.9732; CatBoost 0.6800 / 0.7665 / 0.9498; ExtraTrees 0.3931 / 0.5524 / 0.8942;
  LogisticRegression 0.4055 / 0.4721 / 0.8706. Важнейшие признаки LightGBM: V258,
  C1, card1__freq, C14, card1, C13, TransactionDT, card2.
- **Шаг 11** (`scripts/06_imbalance.py`, `reports/imbalance_summary.md`,
  `reports/imbalance_comparison.csv`, `reports/imbalance_threshold_metrics.csv`,
  `reports/imbalance_best.json`, `reports/figures/imbalance_*.png`). GPU 0; пороги и
  веса — только по 10% валидации train. Порог — главный рычаг: LightGBM порог 0.2035
  → F1 0.8211, recall 0.768, precision 0.881 (против 0.7761 / 0.649 / 0.965 при 0.5);
  порог 0.1278 → recall 0.803, precision 0.807. Веса классов (scale_pos_weight=27.58)
  → PR-AUC 0.8812, F1 0.8410 при пороге 0.3782 (recall 0.803, precision 0.883).
  Undersampling (PR-AUC 0.8204 / 0.7249) и SMOTE (0.8023 против контроля 0.8083)
  прироста не дали; для kNN ресемплинг индекса лишь сдвигает рабочую точку.
  Рекомендация: `class_weight` + порог ≈ 0.35–0.38 (при C_FN/C_FP = 10–50).
- **Шаг 12** (`scripts/07_correlated.py`, `reports/corr_summary.md`,
  `reports/corr_comparison.csv`, `reports/corr_best.json`, `reports/corr_*.csv`,
  `reports/figures/corr_*.png`). GPU 1 для LightGBM. kNN-набор: 2 000 пар |r| > 0.9 →
  жадное удаление 295 → 123 (0.9) / 148 (0.95) признаков; tree-набор: 12 751 пара →
  628 → 243 (0.9) / 303 (0.95). LightGBM: PR-AUC 0.8640 → 0.8593 (0.9, время
  84.6 → 57.8 с) / 0.8744 (0.95, F1 0.7988); kNN k=3: 0.5081 → 0.4967 (0.9) / 0.5220
  (0.95); LogReg: 0.4721 → 0.4527 (0.9, время 20.6 → 9.1 с). Вывод: удаление —
  инструмент компактности и скорости, а не повышения качества.
- **Шаг 13** (`reports/REPORT.md`, `README.md`, `notebooks/01_overview.ipynb`).
  Итоговый отчёт со всеми шагами 0–13, README с инструкцией запуска и основными
  результатами, исполненный ноутбук-обзор (0 ошибок, встроенные графики).

## Принятые решения

- Python 3.12 через `uv`; seed = 42; единый стратифицированный сплит 80/20.
- Метрики при дисбалансе: PR-AUC, ROC-AUC, precision/recall/F1 + матрица
  рассогласования; accuracy — только справочно.
- Два набора признаков: `tree` (628 признаков, без масштабирования) и `knn`
  (295 → PCA 50). Все параметры препроцессинга fit только на train.
- Выбросы не удаляются (несут сигнал fraud); логарифмирование, RobustScaler,
  клиппинг [−10, 10] для kNN.
- kNN — через FAISS `IndexFlatL2` на полной выборке (без подвыборки); train-метрики —
  leave-one-out (self исключён); выбор k по 3-кратной CV на train, не по test.
- Пороги классификации и веса классов подбираются только по 10% валидации train.
- GPU: GPU 0 — шаги 10 и 11 (LightGBM/XGBoost/CatBoost, LightGBM-эксперименты);
  GPU 1 — шаг 12 (LightGBM на прореженных наборах). kNN, EDA, препроцессинг, kNN
  и LogisticRegression/ExtraTrees — CPU (8 потоков).
- Удалённый репозиторий `origin` — `https://github.com/kodt2/ml_3_hw` (публичный,
  default branch `main`). 2026-12-29 выполнен первый push трёх веток
  (`main`, `clustering`, `presentation`) с сохранением линейной структуры
  (`main` → `clustering` → `presentation`); дальше — только по явной команде
  владельца. Авторизация: `gh auth login` (device flow, токен `gho_…`, scopes
  `repo`, `read:org`, `gist`), git ходит через `gh auth git-credential`.

## Артефакты

- **Код:** `src/data.py`, `src/preprocessing.py`, `scripts/01_load_split.py` …
  `scripts/07_correlated.py`, `notebooks/01_overview.ipynb`.
- **Документы:** `README.md`, `PLAN.md`, `CURRENT_STATE.md`, `AGENTS.md`,
  `reports/REPORT.md`.
- **Отчёты по шагам:** `reports/01_data_summary.txt`, `reports/03_preprocess_summary.txt`,
  `reports/eda_summary.md`, `reports/knn_summary.md`, `reports/models_summary.md`,
  `reports/imbalance_summary.md`, `reports/corr_summary.md`.
- **Таблицы метрик:** `reports/column_summary.csv`, `reports/eda_*.csv`,
  `reports/preproc_*.csv`, `reports/knn_*.csv`, `reports/knn_best.json`,
  `reports/models_*.csv`, `reports/models_best.json`, `reports/imbalance_*.csv`,
  `reports/imbalance_best.json`, `reports/corr_*.csv`, `reports/corr_best.json`.
- **Графики (22 PNG):** `reports/figures/eda_*.png` (10), `preproc_*.png` (2),
  `knn_*.png` (2), `models_*.png` (3), `imbalance_*.png` (3), `corr_*.png` (2).
- **Данные/модели (gitignored):** `data/raw/*`, `data/processed/*` (сплиты, tree/kNN
  матрицы, `feature_meta.json`), `artifacts/*` (модели, вероятности).

## Журнал шагов

| Дата | Шаг | Что сделано | Коммит |
|------|-----|-------------|--------|
| 2026-12-28 | init | Инициализация репозитория и документов | e19da75 |
| 2026-12-28 | 0.1, 0.3 | `.venv` Python 3.12 + зависимости, проверка GPU | 19a651b |
| 2026-12-28 | 0.2 | Данные IEEE-CIS распакованы в `data/raw/` | 31f35a4 |
| 2026-12-28 | 1–2 | `src/data.py`, `scripts/01_load_split.py`, сплит 80/20 | 15950e2 |
| 2026-12-28 | 4–7 | `src/preprocessing.py`, `scripts/03_preprocess.py` | 4593428 |
| 2026-12-28 | 3 | `scripts/02_eda.py`, EDA-отчёт и графики | 4daf5fa |
| 2026-12-28 | 8–10 | kNN (FAISS, CV, k=3) и сравнение классификаторов | 5322a87 |
| 2026-12-28 | 11 | Дисбаланс классов (порог, веса, undersampling, SMOTE) | 4e95afd |
| 2026-12-28 | 12 | Исключение коррелированных признаков | 40080fd |
| 2026-12-28 | 13 | Итоговый отчёт, README, ноутбук-обзор, CURRENT_STATE | eb48f70 |
| 2026-12-28 | docs | Отметить выполненные шаги в PLAN.md | 79d5f16 |
| 2026-12-28 | лаб. 4 / C1–C3 | Ветка `clustering`: кластеризация (KMeans, DBSCAN, GMM), PCA-визуализация, сравнение с isFraud, отчёт | adcb31d, d0531a7 |
| 2026-12-28 | доклад / P1–P2 | Ветка `presentation`: 14 слайдов (`slides.pdf`), текст доклада (`doklad.md`), обновление README | 33c58c1 |
| 2026-12-29 | push | Настроена авторизация `gh auth` (старый PAT был отозван), первый push веток `main`, `clustering`, `presentation` в `origin` | — |

## Проблемы и заметки

- Субагенты для шагов 3, 8–10, 11, 12 упирались в лимит 30 минут после того, как
  основной прогон скриптов уже завершился (перезапуски для перепроверки). Все
  артефакты получены и проверены основным агентом; осиротевшие процессы остановлены.
- При интеграции исправлены: столбец «Строк в train-оценке» в `reports/models_summary.md`
  (был ошибочно указан размер test), три обращения `R(...)` в генерации
  `reports/imbalance_summary.md` (падали с KeyError), формулировки про kNN +
  undersampling/SMOTE (сдвиг prior, а не улучшение), времена обучения LightGBM в
  `reports/imbalance_comparison.csv` (реальные значения из полного прогона).
- Ограничения: порог 85% пропусков удалил 51 V-признак с 86% пропусков (в т.ч.
  V156/V158) — резерв для улучшения; гиперпараметры не подбирались; один seed и
  случайный сплит (не временной); вероятности не калибровались.
- Датасет большой: все матрицы в float32; `knn_scaled_train.npy` — 557 МБ;
  `data/processed/` и `artifacts/` в git не коммитятся.
