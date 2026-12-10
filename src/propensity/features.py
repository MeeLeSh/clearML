"""WoE-кодирование и отбор признаков (шаги 23–25 практикума)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from optbinning import BinningProcess


class FeatureError(ValueError):
    """Некорректная конфигурация признаков."""


@dataclass
class BinningResult:
    """Обученный биннинг и его сводка по IV."""

    process: BinningProcess
    feature_names: list[str]
    summary: pd.DataFrame

    @property
    def iv_map(self) -> dict[str, float]:
        return dict(zip(self.summary["name"], self.summary["iv"]))


@dataclass
class FeatureSelection:
    """Результат отбора признаков по корреляции."""

    selected: list[str]
    dropped: list[str]
    pairs: pd.DataFrame
    correlation: pd.DataFrame


def fit_binning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    max_n_bins: int = 5,
    min_bin_size: float = 0.05,
    max_n_prebins: int = 20,
) -> BinningResult:
    """Обучает монотонный WoE-биннинг строго на обучающей выборке.

    Test в обучении не участвует — иначе границы бинов «подсмотрят» на
    отложенную выборку.
    """
    if X_train.empty:
        raise FeatureError("Пустая обучающая выборка")
    if len(X_train) != len(y_train):
        raise FeatureError("X_train и y_train разной длины")

    feature_names = list(X_train.columns)
    process = BinningProcess(
        variable_names=feature_names,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        max_n_prebins=max_n_prebins,
        binning_fit_params={
            name: {"monotonic_trend": "auto"} for name in feature_names
        },
    )
    process.fit(X_train, y_train.astype(int))

    summary = (
        process.summary()
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )
    summary["iv"] = pd.to_numeric(summary["iv"], errors="coerce").fillna(0.0)
    summary["gini"] = pd.to_numeric(summary["gini"], errors="coerce").fillna(0.0)
    return BinningResult(process=process, feature_names=feature_names, summary=summary)


def transform_woe(binning: BinningResult, X: pd.DataFrame) -> pd.DataFrame:
    """Переводит признаки в значения WoE (не в номера бинов)."""
    values = binning.process.transform(X[binning.feature_names], metric="woe")
    result = pd.DataFrame(values, columns=binning.feature_names, index=X.index)
    if result.isna().any().any():
        bad = result.columns[result.isna().any()].tolist()
        raise FeatureError(f"WoE не определён для признаков: {bad}")
    return result


def select_by_correlation(
    woe_train: pd.DataFrame,
    iv_map: dict[str, float],
    *,
    threshold: float = 0.7,
) -> FeatureSelection:
    """Убирает мультиколлинеарность: из пары |r| > threshold остаётся больший IV.

    Пары перебираются от самой сильной корреляции к слабой; уже отброшенные
    признаки повторно не рассматриваются.
    """
    if not 0 < threshold <= 1:
        raise FeatureError("threshold должен быть в интервале (0, 1]")

    feature_names = list(woe_train.columns)
    correlation = woe_train.corr()

    pairs = pd.DataFrame(
        [
            {
                "feature_1": first,
                "feature_2": second,
                "r": float(correlation.loc[first, second]),
                "iv_1": float(iv_map.get(first, 0.0)),
                "iv_2": float(iv_map.get(second, 0.0)),
            }
            for i, first in enumerate(feature_names)
            for second in feature_names[i + 1 :]
            if abs(correlation.loc[first, second]) > threshold
        ]
    )
    if not pairs.empty:
        pairs = (
            pairs.assign(abs_r=pairs["r"].abs())
            .sort_values("abs_r", ascending=False)
            .drop(columns="abs_r")
            .reset_index(drop=True)
        )

    dropped: list[str] = []
    for row in pairs.itertuples(index=False):
        if row.feature_1 in dropped or row.feature_2 in dropped:
            continue
        weaker = (
            row.feature_1 if row.iv_1 < row.iv_2 else row.feature_2
        )
        dropped.append(weaker)

    selected = [name for name in feature_names if name not in dropped]
    if len(selected) < 2:
        raise FeatureError("После отбора осталось меньше двух признаков")

    # контроль инварианта: в итоговом наборе не должно остаться сильных пар
    for i, first in enumerate(selected):
        for second in selected[i + 1 :]:
            if abs(correlation.loc[first, second]) > threshold:
                raise FeatureError(
                    f"В отобранном наборе осталась пара {first}/{second} "
                    f"с |r| > {threshold}"
                )

    return FeatureSelection(
        selected=selected,
        dropped=dropped,
        pairs=pairs,
        correlation=correlation,
    )


def binning_table(
    binning: BinningResult,
    feature_name: str,
) -> pd.DataFrame:
    """Таблица бинов одного признака без служебных строк Special/Missing/Totals."""
    binned = binning.process.get_binned_variable(feature_name)
    table = binned.binning_table.build()
    table = table.loc[pd.to_numeric(table["WoE"], errors="coerce").notna()].copy()
    table = table.loc[
        ~table["Bin"].astype(str).isin(["Special", "Missing", "Totals"])
    ].copy()
    table["WoE"] = table["WoE"].astype(float)
    table["IV"] = pd.to_numeric(table["IV"], errors="coerce").fillna(0.0)
    return table[["Bin", "Count", "Count (%)", "Event", "Non-event", "WoE", "IV"]]
