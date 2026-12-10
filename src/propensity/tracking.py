"""Обёртки ClearML: Task, Dataset, метрики, артефакты.

Ключи доступа нигде не хранятся в коде. SDK читает их из переменных окружения
``CLEARML_API_HOST``, ``CLEARML_WEB_HOST``, ``CLEARML_FILES_HOST``,
``CLEARML_API_ACCESS_KEY``, ``CLEARML_API_SECRET_KEY`` (файл ``.env``) либо из
``~/clearml.conf``.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import compat as _compat  # noqa: F401  (до импорта clearml)

from clearml import Dataset, Task

from .config import REPORTS_DIR, SETTINGS

REQUIRED_ENV = (
    "CLEARML_API_HOST",
    "CLEARML_WEB_HOST",
    "CLEARML_FILES_HOST",
    "CLEARML_API_ACCESS_KEY",
    "CLEARML_API_SECRET_KEY",
)


class ClearMLConfigurationError(RuntimeError):
    """Не заданы параметры подключения к ClearML."""


def credentials_source() -> str:
    """Возвращает описание источника учётных данных для лога/README."""
    env_missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    if not env_missing:
        return "переменные окружения (.env)"
    conf = Path.home() / "clearml.conf"
    if conf.exists():
        return f"{conf} (clearml.conf)"
    raise ClearMLConfigurationError(
        "Не заданы параметры ClearML. Скопируйте .env.example в .env и заполните "
        "CLEARML_API_ACCESS_KEY / CLEARML_API_SECRET_KEY (ключи — во вкладке "
        "Settings → Workspace → Create new credentials в веб-интерфейсе ClearML). "
        f"Отсутствуют: {', '.join(env_missing)}"
    )


def init_task(
    name: str,
    *,
    task_type: str = Task.TaskTypes.training,
    tags: tuple[str, ...] = (),
    description: str | None = None,
) -> Task:
    """Создаёт новый Task (не переиспользует предыдущий запуск)."""
    credentials_source()
    task = Task.init(
        project_name=SETTINGS.project_name,
        task_name=name,
        task_type=task_type,
        tags=list(tags),
        reuse_last_task_id=False,
    )
    if description:
        task.set_comment(description)
    task.set_user_properties(
        coursework="ClearML experiment tracking",
        dataset_name=SETTINGS.dataset_name,
    )
    return task


def connect_params(task: Task, params: dict) -> dict:
    """Логирует гиперпараметры в Configuration → Hyperparameters."""
    connected = task.connect(params, name="hyperparameters")
    return connected


def find_dataset(version: str) -> Dataset | None:
    """Возвращает версию Dataset, если она уже создана (без скачивания)."""
    credentials_source()
    try:
        return Dataset.get(
            dataset_name=SETTINGS.dataset_name,
            dataset_project=SETTINGS.project_name,
            dataset_version=version,
        )
    except ValueError:
        return None


def get_dataset(version: str, *, alias: str | None = None) -> tuple[Dataset, Path]:
    """Загружает конкретную версию Dataset и возвращает локальный путь."""
    credentials_source()
    dataset = Dataset.get(
        dataset_name=SETTINGS.dataset_name,
        dataset_project=SETTINGS.project_name,
        dataset_version=version,
        alias=alias or f"{SETTINGS.dataset_name}-v{version}",
    )
    local_copy = Path(dataset.get_local_copy())
    if not local_copy.exists():
        raise FileNotFoundError(f"Не удалось скачать Dataset v{version}: {local_copy}")
    return dataset, local_copy


def create_dataset(
    version: str,
    *,
    parent_version: str | None = None,
) -> Dataset:
    """Создаёт версию Dataset от текущего Task (для дерева версий в UI)."""
    credentials_source()
    parent = None
    if parent_version:
        parent = Dataset.get(
            dataset_name=SETTINGS.dataset_name,
            dataset_project=SETTINGS.project_name,
            dataset_version=parent_version,
        )
    return Dataset.create(
        dataset_name=SETTINGS.dataset_name,
        dataset_project=SETTINGS.project_name,
        dataset_version=version,
        parent_datasets=[parent] if parent is not None else None,
        # отдельный Task для Dataset: версия попадает в
        # <project>/.datasets/<dataset_name> и находится через Dataset.get
        use_current_task=False,
    )


def add_dataset_file(dataset: Dataset, path: Path, target_folder: str = "") -> None:
    """Добавляет один файл в Dataset (путь сохраняется относительно target)."""
    dataset.add_files(path=str(path), dataset_path=target_folder or None)


def finalize_dataset(dataset: Dataset) -> None:
    """Загружает файлы на сервер и финализирует версию."""
    dataset.upload(show_progress=False, verbose=False)
    dataset.finalize()


def load_samples(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает train/test из локальной копии Dataset v2."""
    train_path = dataset_dir / "samples" / "train_sample.csv"
    test_path = dataset_dir / "samples" / "test_sample.csv"
    if not train_path.exists() or not test_path.exists():
        # на случай, если файлы добавлены без target_folder
        train_path = dataset_dir / "train_sample.csv"
        test_path = dataset_dir / "test_sample.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"В Dataset нет train/test: {dataset_dir}")
    return pd.read_csv(train_path), pd.read_csv(test_path)


def log_metrics(task: Task, metrics: dict, *, split: str) -> None:
    """Пишет итоговые метрики в RESULTS → SCALARS (title = "<split> metrics")."""
    logger = task.get_logger()
    for name, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        logger.report_scalar(
            title=f"{split} metrics",
            series=name,
            value=float(value),
            iteration=0,
        )


def log_epoch_metrics(task: Task, evals_result: dict) -> None:
    """Пишет метрики XGBoost по итерациям — динамика в Scalars."""
    logger = task.get_logger()
    for dataset_name, metric_values in evals_result.items():
        for metric_name, values in metric_values.items():
            for iteration, value in enumerate(values):
                logger.report_scalar(
                    title="boosting dynamics",
                    series=f"{dataset_name}/{metric_name}",
                    value=float(value),
                    iteration=iteration,
                )


def log_table(task: Task, title: str, dataframe: pd.DataFrame) -> None:
    task.get_logger().report_table(
        title=title,
        series=title,
        iteration=0,
        table_plot=dataframe,
    )


def log_figure(task: Task, title: str, figure: plt.Figure, *, series: str = "") -> None:
    task.get_logger().report_matplotlib_figure(
        title=title,
        series=series or title,
        figure=figure,
        iteration=0,
    )
    plt.close(figure)


def upload_artifact(task: Task, name: str, path: Path) -> None:
    task.upload_artifact(name=name, artifact_object=str(path), wait_on_upload=True)


def run_directory(task_name: str) -> Path:
    """Локальная папка запуска для графиков/моделей перед загрузкой в ClearML."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = REPORTS_DIR / f"{stamp}_{task_name}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def close_task(task: Task) -> None:
    task.close()
