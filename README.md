# МО-3: IEEE-CIS Fraud Detection — классификация мошеннических транзакций

Учебная работа по курсу «Машинное обучение» (МО-3) на датасете
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection):
- **Лабораторная 3 (обучение с учителем):** полный цикл анализа данных и бинарной
  классификации мошеннических транзакций (шаги 0–13 плана [`PLAN.md`](PLAN.md)):
  описание задачи → чтение и сплит → EDA → выбросы → пропуски → категориальные →
  нормализация → kNN с подбором k → матрицы рассогласования → сравнение
  классификаторов → дисбаланс классов → коррелированные признаки → выводы.
- **Лабораторная 4 (кластеризация, ветка `clustering`):** те же данные и
  препроцессинг, кластеризация без учителя тремя методами (KMeans, DBSCAN,
  GaussianMixture), понижение размерности PCA, визуализация в PCA-2, сравнение
  меток кластеризации с истинными метками `isFraud` (целевая метка при обучении
  **не использовалась**).

## Документы

- [`AGENTS.md`](AGENTS.md) — правила работы (окружение, GPU, git, субагенты).
- [`PLAN.md`](PLAN.md) — план работ по пунктам задания (шаги 0–13).
- [`CURRENT_STATE.md`](CURRENT_STATE.md) — статус, решения, артефакты, журнал шагов.
- [`reports/REPORT.md`](reports/REPORT.md) — **итоговый отчёт** со всеми шагами 0–13.
- Подробные отчёты по шагам: [`reports/eda_summary.md`](reports/eda_summary.md),
  [`reports/knn_summary.md`](reports/knn_summary.md),
  [`reports/models_summary.md`](reports/models_summary.md),
  [`reports/imbalance_summary.md`](reports/imbalance_summary.md),
  [`reports/corr_summary.md`](reports/corr_summary.md),
  [`reports/clustering_summary.md`](reports/clustering_summary.md) (лабораторная 4).
- Графики — `reports/figures/`; таблицы метрик — `reports/*.csv`, `reports/*.json`.
- Ноутбук-обзор (исполнен): [`notebooks/01_overview.ipynb`](notebooks/01_overview.ipynb).
- **Доклад (презентация):** [`reports/presentation/slides.pdf`](reports/presentation/slides.pdf)
  (14 слайдов, 16:9) и текст доклада
  [`reports/presentation/doklad.md`](reports/presentation/doklad.md) (ответы на все
  11 пунктов плана + возможные вопросы). Генерируется скриптом
  `scripts/09_presentation.py` (числа берутся из артефактов `reports/*.csv`, `*.json`).

## Данные

Сырые CSV лежат в `data/raw/` (не коммитятся): `train_transaction.csv`
(590 540 × 394), `train_identity.csv` (144 233 × 41); тестовые файлы Kaggle в
учебной работе не используются. Скачать:

```bash
mkdir -p data/raw
kaggle competitions download -c ieee-fraud-detection -p data/raw
cd data/raw && unzip -o ieee-fraud-detection.zip && cd ../..
```

## Окружение и запуск

```bash
uv sync                               # Python 3.12, .venv, uv.lock
source .venv/bin/activate             # или .venv/bin/python ...
nvidia-smi                            # проверить свободную GPU перед обучением бустингов
```

Полный пайплайн (порядок шагов, время на 16 CPU / 60 ГБ / RTX 3060):

| Скрипт | Шаг | Что делает | Время |
|---|---|---|---|
| `scripts/01_load_split.py` | 1–2 | чтение и объединение `transaction`+`identity`, downcast, стратифицированный сплит 80/20 → `data/processed/` | ~25 с |
| `scripts/02_eda.py` | 3–4 | статистики, графики, корреляции, пропуски, выбросы → `reports/eda_*`, `reports/figures/eda_*` | ~175 с |
| `scripts/03_preprocess.py` | 4–7 | выбросы, пропуски, кодирование категорий, масштабирование, PCA → `tree_*.parquet`, `knn_*.npy`, `feature_meta.json` | ~60 с |
| `scripts/04_knn.py` | 8–9 | точный kNN (FAISS, PCA-50), сетка k, 3-кратная CV, матрицы рассогласования | ~8 мин (CPU) |
| `scripts/05_models.py` | 10 | LogisticRegression, ExtraTrees, LightGBM/XGBoost/CatBoost (GPU 0), ROC/PR-кривые | ~5 мин |
| `scripts/06_imbalance.py` | 11 | подбор порога, веса классов, undersampling, SMOTE, стоимость ошибок | ~6 мин (GPU 0) |
| `scripts/07_correlated.py` | 12 | поиск и удаление коррелированных признаков, сравнение до/после | ~6 мин (GPU 1) |
| `scripts/08_clustering.py` | лаб. 4 | кластеризация без учителя: KMeans, DBSCAN, GaussianMixture + PCA-визуализация и сравнение с истинными метками | ~80 с (CPU) |
| `scripts/09_presentation.py` | доклад | генерация `reports/presentation/slides.pdf` (14 слайдов) по артефактам | ~10 с (CPU) |

```bash
.venv/bin/python scripts/01_load_split.py
.venv/bin/python scripts/02_eda.py
.venv/bin/python scripts/03_preprocess.py
OMP_NUM_THREADS=8 .venv/bin/python scripts/04_knn.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 .venv/bin/python scripts/05_models.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 .venv/bin/python scripts/06_imbalance.py
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 .venv/bin/python scripts/07_correlated.py
OMP_NUM_THREADS=8 .venv/bin/python scripts/08_clustering.py
.venv/bin/python scripts/09_presentation.py   # слайды доклада -> reports/presentation/slides.pdf
```

Seed = 42; все параметры препроцессинга (медианы, словари кодирования, scaler, PCA,
отбор признаков) обучаются только на train. Для обучения бустингов GPU
используется явно (`CUDA_VISIBLE_DEVICES`), kNN/EDA/препроцессинг — CPU.

## Основные результаты

Дисбаланс классов: fraud 3.50% (27.6 : 1), train 472 432 / test 118 108 строк.
Метрики на test (порог 0.5):

| Модель | F1 | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|---|
| LightGBM (tree, 628 признаков, GPU) | 0.7761 | 0.8640 | 0.9742 | 0.649 | 0.965 |
| XGBoost (tree, GPU) | 0.7764 | 0.8574 | 0.9732 | 0.653 | 0.958 |
| CatBoost (tree, GPU) | 0.6800 | 0.7665 | 0.9498 | 0.529 | 0.950 |
| ExtraTrees (tree, CPU) | 0.3931 | 0.5524 | 0.8942 | 0.251 | 0.910 |
| LogisticRegression (knn_scaled, CPU) | 0.4055 | 0.4721 | 0.8706 | 0.267 | 0.839 |
| kNN, k = 3 (PCA-50, FAISS, CPU) | 0.5978 | 0.5082 | 0.8233 | 0.486 | 0.776 |
| LightGBM + веса классов + порог 0.354 | **0.8391** | 0.8812 | 0.9743 | **0.809** | 0.872 |

- **kNN** (метод из задания): оптимальное по 3-кратной CV `k = 3`; матрица
  рассогласования на test — TN 113 396, FP 579, FN 2 124, TP 2 009. Взвешивание по
  расстоянию улучшает PR-AUC до 0.579; kNN уступает бустингам (проклятие
  размерности, категориальные признаки, дисбаланс).
- **Дисбаланс**: главный рычаг — подбор порога на валидации (ROC-AUC/PR-AUC не
  меняются); веса классов дополнительно поднимают PR-AUC до 0.881. Undersampling и
  SMOTE прироста не дали.
- **Коррелированные признаки**: удаление |r| > 0.9/0.95 сокращает наборы в 2.4–2.6
  раза; LightGBM обучается на ~32% быстрее при качестве в пределах разброса.
- Accuracy при дисбалансе неинформативна: «всегда легитимно» даёт 96.50%.

Подробности, интерпретации и графики — в [`reports/REPORT.md`](reports/REPORT.md).

## Лабораторная 4: кластеризация без учителя

Данные и признаки — те же (`knn_scaled`, 295 признаков → PCA-50, `fit` без целевой
метки). Кластеризация выполнялась **без использования `isFraud`**; метка применялась
только для сравнения с истинными метками.

| Метод | Пространство | Параметры (выбор без учителя) | Кластеров | ARI (50k) | Доли fraud по кластерам | ROC-AUC / PR-AUC как детектор |
|---|---|---|---|---|---|---|
| KMeans | PCA-20 (91.9%) | k = 3 (silhouette 0.364) | 3 | 0.065 | 2.1%–9.2% (lift 0.61–2.63) | 0.665 / 0.064 |
| GaussianMixture (diag) | PCA-20 (91.9%) | k = 10 (BIC в сетке 2…10, минимум на границе) | 10 | 0.002 | 0.85%–12.0% (lift 0.24–3.44) | 0.721 / 0.087 |
| DBSCAN | PCA-10 (83.7%) | eps = 3.694 (колено k-расстояний), min_samples = 20, подвыборка 50k | 12 + шум 3.1% | 0.042 | 0%–9.0%; шум 6.95% | 0.622 / 0.058 |
| *с учителем (лаб. 3)* | — | *kNN k=3 / LightGBM* | — | — | — | *0.823 / 0.508 и 0.974 / 0.864* |

- Кластеры **не совпадают** с делением на мошеннические/легитимные транзакции
  (ARI 0.00–0.08, AMI/NMI 0.01–0.02): мошенничество не образует компактного кластера
  или плотной области, а «размазано» по всем кластерам.
- Кластеры описывают структуру данных: `ProductCD` (C/W), `card6` (credit/debit),
  наличие записи в `identity` и сумму транзакции.
- Проверка устойчивости без 30 V-признаков, отобранных по |corr| с y в лаб. 3
  (265 признаков, PCA-20): ARI KMeans 0.0646, GMM 0.0043, DBSCAN 0.0420 — выводы
  не меняются (`reports/clustering_no_y_selection_check.csv`).
- Визуализация (PCA-2, 35.2% дисперсии): `reports/figures/clustering_pca2d_methods.png`
  (KMeans, GMM, DBSCAN, истинные метки), выбор параметров — `clustering_k_selection.png`,
  `clustering_dbscan_kdist.png`, доли fraud — `clustering_cluster_fraud_rates.png`.
- Подробный отчёт: [`reports/clustering_summary.md`](reports/clustering_summary.md).

## Доклад по плану

План доклада (11 пунктов) → слайды `reports/presentation/slides.pdf`:

| Пункт плана | Слайд |
|---|---|
| Задача: что предсказываем | 2 |
| Объём данных (N, d, K) и типы признаков | 2 |
| Пропущенные значения и дисбаланс классов | 3 |
| Диаграммы рассеивания и матрица корреляций, выводы | 4–5 |
| Предобработка | 6 |
| Сравнение моделей; лучший метод и его ошибка | 7–8, 10 |
| Худший метод и его ошибка | 9 |
| Помог ли PCA | 11 |
| Кластеризация (что показала, помогла ли) | 12–13 |
| Общие выводы | 14 |

Текст доклада с числами и ответами на возможные вопросы —
[`reports/presentation/doklad.md`](reports/presentation/doklad.md).

## Структура

```
data/raw/         сырые CSV (не коммитятся)
data/processed/   сплиты и подготовленные матрицы (не коммитятся)
notebooks/        исполненный ноутбук-обзор 01_overview.ipynb
src/              переиспользуемый код: data.py (загрузка/сплит), preprocessing.py, clustering.py
scripts/          запускаемые скрипты: 01_load_split.py … 07_correlated.py (лаб. 3), 08_clustering.py (лаб. 4), 09_presentation.py (доклад)
reports/          итоговый и промежуточные отчёты, таблицы метрик, figures/, presentation/
artifacts/        модели и вероятности (не коммитятся)
```
