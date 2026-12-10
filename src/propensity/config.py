"""Единая конфигурация проекта «Моделирование предрасположенности клиентов».

Все пути и даты собраны здесь, чтобы ноутбуки и скрипты использовали одни и
те же значения. Параметры подключения к ClearML в коде не хранятся: они
читаются из переменных окружения (файл ``.env``, см. ``.env.example``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# clearML/src/propensity/config.py -> clearML/
BASE_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BASE_DIR.parent

# локальные каталоги для артефактов запуска (не коммитятся)
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
SCREENSHOTS_DIR = BASE_DIR / "docs" / "screenshots"

# .env лежит рядом с README; значения не перекрывают уже заданные переменные
load_dotenv(BASE_DIR / ".env", override=False)


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class Dates:
    """Границы наблюдения и окна результата для train/test.

    Профиль клиента считается строго до ``*_profile_end``; событие — в
    полуинтервале ``[result_start, result_end)``. Окна не пересекаются,
    поэтому утечки «будущего» в признаки нет.
    """

    train_profile_end: str = "2019-09-01"
    train_result_start: str = "2019-09-01"
    train_result_end: str = "2019-10-01"
    test_profile_end: str = "2019-10-01"
    test_result_start: str = "2019-10-01"
    test_result_end: str = "2019-11-01"


@dataclass(frozen=True)
class Settings:
    """Настройки проекта; значения можно переопределить переменными окружения."""

    project_name: str = field(
        default_factory=lambda: os.getenv(
            "CLEARML_PROJECT", "Customer Propensity Coursework"
        )
    )
    dataset_name: str = field(
        default_factory=lambda: os.getenv("CLEARML_DATASET_NAME", "customer-propensity")
    )
    raw_dataset_version: str = field(
        default_factory=lambda: os.getenv("CLEARML_RAW_DATASET_VERSION", "1.0.0")
    )
    samples_dataset_version: str = field(
        default_factory=lambda: os.getenv("CLEARML_SAMPLES_DATASET_VERSION", "2.0.0")
    )
    raw_data_path: Path = field(
        default_factory=lambda: _env_path(
            "RAW_DATA_PATH", PROJECT_ROOT / "transactions.csv"
        )
    )
    dates: Dates = field(default_factory=Dates)
    random_state: int = 42
    # доля train, которая откладывается для early stopping в XGBoost
    validation_fraction: float = 0.2
    target: str = "event"
    id_column: str = "client"


SETTINGS = Settings()

FEATURE_COLUMNS: tuple[str, ...] = (
    "recency",
    "frequency",
    "monetary",
    "total_quantity",
    "avg_check",
    "total_unique_items",
    "total_unique_groups",
    "avg_items_per_visit",
    "weekend_visits",
    "amount_last_visit",
    "tenure_days",
)

# обязательные колонки сырого файла
REQUIRED_COLUMNS: tuple[str, ...] = (
    "tr_date",
    "tcode",
    "client",
    "item",
    "item_group",
    "quantity",
    "amount",
)
