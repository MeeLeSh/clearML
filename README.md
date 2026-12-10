# Курсовая работа: трекинг ML-экспериментов в ClearML

Кейс «Моделирование предрасположенности клиентов» (дисциплина «Машинное
обучение») с полным сопровождением экспериментов в ClearML: отдельный Task
подготовки данных, версионирование датасета, два+ независимых ML-эксперимента,
гиперпараметры и метрики в UI, модели в `*.pkl` как артефакты.

## Что моделируется

По истории покупок строится RFM-профиль клиента на дату отсечения, а целевая
переменная — факт визита в следующем календарном месяце. Профиль считается
**строго до** даты отсечения, окно результата начинается ровно в эту дату,
поэтому утечки «будущего» в признаки нет.

| Выборка | Профиль на | Событие в окне | Строк |
|---|---|---|---|
| train | 2019-09-01 | [2019-09-01, 2019-10-01) | 39 906 |
| test | 2019-10-01 | [2019-10-01, 2019-11-01) | 41 196 |

Признаки: `recency`, `frequency`, `monetary`, `total_quantity`, `avg_check`,
`total_unique_items`, `total_unique_groups`, `avg_items_per_visit`,
`weekend_visits`, `amount_last_visit`, `tenure_days`.

## Структура

```
clearML/
├── src/propensity/          # переиспользуемая логика (данные, WoE, модели, ClearML)
├── notebooks/               # ноутбуки — сценарий экспериментов
│   ├── 00_register_raw_dataset.ipynb
│   ├── 01_data_preparation.ipynb
│   ├── 02_experiment_baseline.ipynb
│   ├── 03_experiment_logreg_woe.ipynb
│   ├── 04_experiment_xgboost.ipynb
│   └── 05_experiment_comparison.ipynb
├── scripts/run_all.py       # последовательный запуск ноутбуков
├── docs/
│   ├── RESULTS.md           # метрики и ID Task'ов
│   ├── SCREENSHOTS.md       # чек-лист скриншотов
│   ├── STATE.md             # состояние работы
│   └── screenshots/         # скриншоты UI ClearML
├── .env.example             # шаблон подключения к ClearML
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Установка

Нужен Python 3.10–3.12 (проверено на 3.12).

```powershell
cd clearML
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Подключение к ClearML

1. Зарегистрируйтесь на <https://app.clear.ml> (или используйте свой сервер).
2. В UI: **Settings → Workspace → Create new credentials** — скопируйте
   `API host`, `Web host`, `Files host`, `Access Key`, `Secret Key`.
3. Скопируйте `.env.example` в `.env` и заполните значения.
4. Проверка: запустите ноутбук `02_experiment_baseline.ipynb`. Если в ClearML
   появился новый Task — ключи и доступ работают.

Ключи хранятся только в `.env` (он в `.gitignore`) или в `~/clearml.conf`;
в коде и ноутбуках секретов нет. Это требование задания: в реальном проекте
ключи должны приходить из конфигурации/переменных окружения, а не из кода.

## Запуск экспериментов

Ноутбуки запускаются по порядку (каждый создаёт отдельный Task в проекте
`Customer Propensity Coursework`):

| № | Task | Что делает |
|---|---|---|
| 00 | `00_register_raw_dataset` | регистрирует сырой `transactions.csv` как Dataset v1.0.0 |
| 01 | `01_data_preparation` | читает Dataset v1.0.0, строит train/test, создаёт Dataset v2.0.0, логирует статистику и артефакты |
| 02 | `02_baseline_logreg` | тривиальная логистическая регрессия только по `recency` |
| 03 | `03_logreg_woe` | WoE-биннинг (OptBinning) + отбор признаков + L2-логистическая регрессия |
| 04 | `04_xgboost` | XGBoost на исходных RFM-признаках, early stopping, динамика метрик по итерациям |
| 05 | `05_experiment_comparison` | читает `metrics.json` трёх экспериментов из ClearML, строит таблицу и график сравнения |

Результаты прогона (метрики, ID Task'ов, гиперпараметры) — в
[`docs/RESULTS.md`](docs/RESULTS.md). Чек-лист скриншотов UI — в
[`docs/SCREENSHOTS.md`](docs/SCREENSHOTS.md).

Автоматический прогон всех ноутбуков:

```powershell
python scripts/run_all.py
```

## Что логируется в каждом ML-эксперименте

- **Configuration → Hyperparameters**: алгоритм, гиперпараметры, версия
  датасета, набор признаков, seed.
- **Artifacts**: модель `model.pkl`, `metrics.json`, графики ROC/матрицы
  ошибок/важности признаков.
- **Results → Scalars**: итоговые метрики (`roc_auc`, `gini`, `ks`, `f1`,
  `log_loss`, …); у XGBoost дополнительно AUC/logloss по каждой итерации.
- **Execution**: снимок кода ноутбука, версия Python и пакетов.

## Воспроизводимость

- Версия данных фиксируется объектом Dataset (`1.0.0` — сырые данные,
  `2.0.0` — train/test) и SHA-256 сырого файла в манифесте.
- Каждый эксперимент явно загружает нужную версию через
  `Dataset.get(...).get_local_copy()`.
- Гиперпараметры и seed хранятся в Task; модель — в артефакте.
- Повторный запуск ноутбука создаёт новый Task (`reuse_last_task_id=False`),
  поэтому результаты разных запусков не перезаписывают друг друга.

