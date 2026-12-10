"""Подготовка данных кейса «Моделирование предрасположенности клиентов».

Пайплайн повторяет шаги 17–22 практической работы:

1. сырые транзакции -> минимальная чистка;
2. агрегация до уровня ``client × visit_date × item``;
3. RFM-профиль клиента на дату отсечения (строго до неё — без утечки);
4. разметка события «клиент вернулся в следующем месяце»;
5. train/test-выборки с одинаковым набором признаков.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import FEATURE_COLUMNS, REQUIRED_COLUMNS, Dates


class DataValidationError(ValueError):
    """Нарушена схема или инвариант данных."""


@dataclass(frozen=True)
class CleaningStats:
    """Что произошло при минимальной очистке сырых транзакций."""

    rows_raw: int
    rows_clean: int
    dropped_zero_quantity: int
    unparsed_dates: int
    clients: int
    items: int
    item_groups: int
    date_min: str
    date_max: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SampleStats:
    """Размер и баланс классов одной выборки."""

    rows: int
    features: int
    positives: int
    positive_rate: float
    profile_end: str
    result_start: str
    result_end: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Samples:
    """Результат подготовки: train/test и служебная статистика."""

    train: pd.DataFrame
    test: pd.DataFrame
    client_daily_items: pd.DataFrame
    cleaning: CleaningStats
    train_stats: SampleStats
    test_stats: SampleStats

    def manifest(self, *, dataset_version: str, raw_sha256: str) -> dict:
        return {
            "dataset_version": dataset_version,
            "raw_sha256": raw_sha256,
            "cleaning": self.cleaning.as_dict(),
            "features": list(FEATURE_COLUMNS),
            "target": "event",
            "train": self.train_stats.as_dict(),
            "test": self.test_stats.as_dict(),
        }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 содержимого файла (для ``*.gz`` — распакованного).

    Так хеш сжатой копии в Dataset совпадает с хешем исходного CSV.
    """
    digest = hashlib.sha256()
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_gzip_copy(source: Path, target_dir: Path) -> Path:
    """Готовит сжатую копию сырого CSV для загрузки в ClearML.

    Файл остаётся тем же сырым датасетом, но занимает в 6–7 раз меньше места
    на fileserver. pandas читает ``*.csv.gz`` прозрачно.
    """
    source = Path(source)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{source.name}.gz"
    with open(source, "rb") as src, gzip.open(target, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    return target


def load_raw_transactions(path: Path) -> pd.DataFrame:
    """Читает сырой CSV и проверяет обязательные колонки."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден сырой датасет: {path}. "
            "Укажите путь в RAW_DATA_PATH или положите transactions.csv рядом с clearML/."
        )

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(f"В файле нет обязательных колонок: {missing}")
    if df.empty:
        raise DataValidationError("Сырой датасет пуст")
    return df


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
    """Минимальная очистка: даты, типы, строки с нулевым количеством.

    Строки с ``quantity == 0`` не несут информации о покупке и ломают
    вычисление цены, поэтому удаляются (в исходном кейсе такая строка одна).
    Отрицательные количества и суммы не ожидаются — на них стоит проверка.
    """
    required = list(REQUIRED_COLUMNS)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"В DataFrame нет колонок: {missing}")

    rows_raw = len(df)
    result = df.copy()
    result["tr_date"] = pd.to_datetime(result["tr_date"], errors="coerce")
    unparsed = int(result["tr_date"].isna().sum())
    if unparsed:
        raise DataValidationError(f"Не удалось разобрать даты: {unparsed} строк")

    zero_quantity = int((result["quantity"] == 0).sum())
    result = result.loc[result["quantity"] != 0].copy()

    if (result["quantity"] < 0).any():
        raise DataValidationError("В данных есть отрицательные quantity")
    if (result["amount"] < 0).any():
        raise DataValidationError("В данных есть отрицательные amount")

    for column in ("tcode", "client", "item", "item_group"):
        result[column] = result[column].astype("category")

    result = result.sort_values(["tr_date", "client", "item"]).reset_index(drop=True)

    stats = CleaningStats(
        rows_raw=rows_raw,
        rows_clean=len(result),
        dropped_zero_quantity=zero_quantity,
        unparsed_dates=unparsed,
        clients=int(result["client"].nunique()),
        items=int(result["item"].nunique()),
        item_groups=int(result["item_group"].nunique()),
        date_min=result["tr_date"].min().date().isoformat(),
        date_max=result["tr_date"].max().date().isoformat(),
    )
    return result, stats


def aggregate_client_daily_items(df: pd.DataFrame) -> pd.DataFrame:
    """Сворачивает транзакции до уровня ``client × visit_date × item``.

    Номер чека (``tcode``) намеренно игнорируется: несколько чеков одного дня
    складываются в одну строку по товару.
    """
    group_columns = ["client", "tr_date", "item", "item_group"]
    daily_items = (
        df.groupby(group_columns, observed=True, as_index=False)
        .agg(quantity=("quantity", "sum"), amount=("amount", "sum"))
        .rename(columns={"tr_date": "visit_date"})
        .sort_values(["client", "visit_date", "item"])
        .reset_index(drop=True)
    )

    # контроль сохранения сумм — дешёвая проверка корректности агрегации
    if not daily_items["quantity"].sum() == df["quantity"].sum():
        raise DataValidationError("quantity после агрегации не сходится с исходным df")
    if not daily_items["amount"].sum() == df["amount"].sum():
        raise DataValidationError("amount после агрегации не сходится с исходным df")
    return daily_items


def calculate_client_profile(
    visits_df: pd.DataFrame,
    observation_end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """RFM-профиль клиента на дату отсечения.

    Используются только визиты строго до ``observation_end_date``. Это главный
    инвариант кейса: признаки не должны видеть день, за который размечается
    событие.
    """
    required = {"client", "item", "quantity", "amount"}
    missing = required - set(visits_df.columns)
    if missing:
        raise DataValidationError(f"В visits_df нет колонок: {sorted(missing)}")
    if not {"visit_date", "tr_date"} & set(visits_df.columns):
        raise DataValidationError("В visits_df нет колонки visit_date/tr_date")

    end = pd.Timestamp(observation_end_date)
    visits = visits_df.rename(columns={"tr_date": "visit_date"})
    history = visits.loc[visits["visit_date"] < end]

    if history.empty:
        raise DataValidationError(f"Нет истории до {end.date()}")

    per_client = history.groupby("client", observed=True).agg(
        first_visit_date=("visit_date", "min"),
        last_visit_date=("visit_date", "max"),
        frequency=("visit_date", "nunique"),  # именно уникальные даты
        monetary=("amount", "sum"),
        total_quantity=("quantity", "sum"),
        total_unique_items=("item", "nunique"),
    )

    weekend_visits = (
        history.loc[history["visit_date"].dt.day_of_week >= 5]
        .groupby("client", observed=True)["visit_date"]
        .nunique()
        .rename("weekend_visits")
    )

    daily_amount = (
        history.groupby(["client", "visit_date"], observed=True)["amount"]
        .sum()
        .rename("day_amount")
        .reset_index()
    )
    last_day = daily_amount.loc[
        daily_amount.groupby("client", observed=True)["visit_date"].idxmax()
    ]
    amount_last_visit = (
        last_day.set_index("client")["day_amount"].rename("amount_last_visit")
    )

    unique_groups = (
        history.groupby("client", observed=True)["item_group"]
        .nunique()
        .rename("total_unique_groups")
    )

    profile = (
        per_client.join(weekend_visits, how="left")
        .join(amount_last_visit, how="left")
        .join(unique_groups, how="left")
    )
    profile["weekend_visits"] = profile["weekend_visits"].fillna(0).astype(int)
    profile["total_unique_groups"] = profile["total_unique_groups"].fillna(0).astype(int)

    profile["recency"] = (end - profile["last_visit_date"]).dt.days
    profile["tenure_days"] = (end - profile["first_visit_date"]).dt.days
    profile["avg_check"] = profile["monetary"] / profile["frequency"]
    profile["avg_items_per_visit"] = profile["total_quantity"] / profile["frequency"]

    profile = (
        profile.reset_index()[
            [
                "client",
                *FEATURE_COLUMNS,
                "first_visit_date",
                "last_visit_date",
            ]
        ]
        .sort_values("client")
        .reset_index(drop=True)
    )

    if history["visit_date"].max() >= end:
        raise DataValidationError("В историю попала дата отсечения — утечка данных")
    if (profile["recency"] < 0).any():
        raise DataValidationError("recency не может быть отрицательным")
    if not profile["monetary"].sum() == history["amount"].sum():
        raise DataValidationError("monetary не сходится с историей")
    return profile


def mark_events(
    visits_df: pd.DataFrame,
    result_start_date: str | pd.Timestamp,
    result_end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Размечает событие «клиент совершил визит в окне [start, end)»."""
    if not {"visit_date", "tr_date"} & set(visits_df.columns):
        raise DataValidationError("В visits_df нет колонки visit_date/tr_date")

    start, end = pd.Timestamp(result_start_date), pd.Timestamp(result_end_date)
    if start >= end:
        raise DataValidationError(f"Начало окна {start} должно быть раньше {end}")

    visits = visits_df.rename(columns={"tr_date": "visit_date"})
    clients = (
        pd.DataFrame({"client": visits["client"].unique()})
        .sort_values("client")
        .reset_index(drop=True)
    )
    window = visits.loc[(visits["visit_date"] >= start) & (visits["visit_date"] < end)]
    clients["event"] = clients["client"].isin(set(window["client"].unique()))
    return clients


def create_training_sample(
    profile_df: pd.DataFrame,
    events_df: pd.DataFrame,
    target: str = "event",
) -> pd.DataFrame:
    """Соединяет профиль и разметку события в готовую выборку.

    Служебные колонки с датами удаляются; остаются ``client``, признаки в
    фиксированном порядке :data:`FEATURE_COLUMNS` и целевая переменная.
    """
    if "client" not in profile_df.columns or "client" not in events_df.columns:
        raise DataValidationError("В profile_df и events_df должна быть колонка client")
    if target not in events_df.columns:
        raise DataValidationError(f"В events_df нет целевой колонки '{target}'")

    sample = profile_df.merge(events_df[["client", target]], on="client", how="inner")
    if sample[target].isna().any():
        raise DataValidationError("В целевой переменной есть пропуски")
    sample[target] = sample[target].astype(bool)

    missing_features = [col for col in FEATURE_COLUMNS if col not in sample.columns]
    if missing_features:
        raise DataValidationError(f"В выборке нет признаков: {missing_features}")

    sample = sample[["client", *FEATURE_COLUMNS, target]]
    if sample["client"].duplicated().any():
        raise DataValidationError("В выборке дубли клиентов")
    if sample[target].nunique() < 2:
        raise DataValidationError("В выборке только один класс события")
    feature_columns = list(FEATURE_COLUMNS)
    if not sample[feature_columns].apply(pd.api.types.is_numeric_dtype).all():
        raise DataValidationError("Все признаки должны быть числовыми")
    if sample[feature_columns].isna().any().any():
        raise DataValidationError("В признаках есть пропуски")
    return sample.sort_values("client").reset_index(drop=True)


def _sample_stats(
    sample: pd.DataFrame,
    *,
    profile_end: str,
    result_start: str,
    result_end: str,
) -> SampleStats:
    positives = int(sample["event"].sum())
    return SampleStats(
        rows=len(sample),
        features=len(FEATURE_COLUMNS),
        positives=positives,
        positive_rate=round(positives / len(sample), 6),
        profile_end=profile_end,
        result_start=result_start,
        result_end=result_end,
    )


def build_samples(
    transactions: pd.DataFrame,
    dates: Dates,
    cleaning: CleaningStats,
) -> Samples:
    """Полный пайплайн подготовки train/test из очищенных транзакций."""
    daily_items = aggregate_client_daily_items(transactions)

    train_profile = calculate_client_profile(daily_items, dates.train_profile_end)
    train_events = mark_events(
        daily_items, dates.train_result_start, dates.train_result_end
    )
    train = create_training_sample(train_profile, train_events)

    test_profile = calculate_client_profile(daily_items, dates.test_profile_end)
    test_events = mark_events(
        daily_items, dates.test_result_start, dates.test_result_end
    )
    test = create_training_sample(test_profile, test_events)

    if list(train.columns) != list(test.columns):
        raise DataValidationError("Набор признаков train и test разошёлся")

    return Samples(
        train=train,
        test=test,
        client_daily_items=daily_items,
        cleaning=cleaning,
        train_stats=_sample_stats(
            train,
            profile_end=dates.train_profile_end,
            result_start=dates.train_result_start,
            result_end=dates.train_result_end,
        ),
        test_stats=_sample_stats(
            test,
            profile_end=dates.test_profile_end,
            result_start=dates.test_result_start,
            result_end=dates.test_result_end,
        ),
    )
