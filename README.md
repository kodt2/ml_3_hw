# МО-3: IEEE-CIS Fraud Detection

Учебная работа по машинному обучению: полный цикл анализа данных и бинарной
классификации мошеннических транзакций на датасете
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection).

## Документы

- [`AGENTS.md`](AGENTS.md) — правила работы (в т.ч. для субагентов), окружение, GPU, git.
- [`PLAN.md`](PLAN.md) — план работ по пунктам задания (шаги 0–13).
- [`CURRENT_STATE.md`](CURRENT_STATE.md) — актуальный статус, обновляется после каждого шага.
- [`reports/REPORT.md`](reports/REPORT.md) — итоговый отчёт (появится на шаге 13).

## Быстрый старт

```bash
# 1. Окружение (Python 3.12 через uv)
uv sync
source .venv/bin/activate

# 2. Данные Kaggle (нужен ~/.kaggle/kaggle.json и принятие правил соревнования)
mkdir -p data/raw
kaggle competitions download -c ieee-fraud-detection -p data/raw
cd data/raw && unzip -o ieee-fraud-detection.zip && cd ../..

# 3. Проверка
python -c "import sklearn, lightgbm, xgboost, catboost; print('ok')"
jupyter lab
```

## Структура

```
data/raw/         сырые CSV (не коммитятся)
data/processed/   подготовленные выборки и сплиты (не коммитятся)
notebooks/        ноутбуки по шагам (01_problem_eda, ...)
src/              переиспользуемый код (загрузка, препроцессинг, метрики)
scripts/          запускаемые скрипты обучения/подбора гиперпараметров
reports/          отчёт и таблицы метрик
reports/figures/  графики
artifacts/        модели и предсказания (не коммитятся)
```

## Статус

См. [`CURRENT_STATE.md`](CURRENT_STATE.md).
