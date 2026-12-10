"""Пакет с логикой кейса «Моделирование предрасположенности клиентов».

Модули:
    config   — даты, пути, список признаков;
    data     — очистка, RFM-профиль, разметка события, train/test;
    features — WoE-биннинг (OptBinning) и отбор коррелирующих признаков;
    modeling — модели, метрики, графики;
    tracking — Task/Dataset/логирование ClearML.
"""

from .config import FEATURE_COLUMNS, SETTINGS, Dates

__all__ = ["FEATURE_COLUMNS", "SETTINGS", "Dates"]
__version__ = "1.0.0"
