"""Обучение моделей, метрики и диагностические графики."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Считает набор метрик бинарной классификации для вероятностей."""
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true.shape != y_proba.shape:
        raise ValueError("y_true и y_proba разной длины")
    if not np.isfinite(y_proba).all():
        raise ValueError("В вероятностях есть NaN/inf")

    y_pred = (y_proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = float(roc_auc_score(y_true, y_proba))

    return {
        "roc_auc": round(auc, 6),
        "gini": round(2 * auc - 1, 6),
        "ks": round(float(np.max(tpr - fpr)), 6),
        "average_precision": round(float(average_precision_score(y_true, y_proba)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(
            float(precision_score(y_true, y_pred, zero_division=0)), 6
        ),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "log_loss": round(float(log_loss(y_true, y_proba, labels=[0, 1])), 6),
        "brier": round(float(brier_score_loss(y_true, y_proba)), 6),
        "predicted_positive_rate": round(float(y_pred.mean()), 6),
        "threshold": threshold,
    }


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    C: float = 1.0,
    penalty: str = "l2",
    solver: str = "lbfgs",
    max_iter: int = 1000,
    class_weight: str | None = None,
) -> LogisticRegression:
    """Логистическая регрессия; L2-регуляризация задаётся через ``C``."""
    kwargs: dict = {
        "C": C,
        "solver": solver,
        "max_iter": max_iter,
        "class_weight": class_weight,
        "random_state": 0,
    }
    # В scikit-learn 1.8+ penalty='l2' объявлен устаревшим (L2 — режим по
    # умолчанию); передаём penalty только для нестандартных вариантов.
    if penalty not in ("l2", "deprecated", None):
        kwargs["penalty"] = penalty
    model = LogisticRegression(**kwargs)
    model.fit(X_train, y_train.astype(int))
    return model


@dataclass
class XGBResult:
    """Обученный XGBoost и история метрик по итерациям."""

    model: XGBClassifier
    evals_result: dict
    best_iteration: int


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    *,
    n_estimators: int = 800,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: float = 1.0,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    early_stopping_rounds: int = 50,
    eval_metric: tuple[str, ...] = ("auc", "logloss"),
    random_state: int = 42,
) -> XGBResult:
    """XGBoost с early stopping; история метрик пишется в ClearML по эпохам."""
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        objective="binary:logistic",
        eval_metric=list(eval_metric),
        early_stopping_rounds=early_stopping_rounds,
        tree_method="hist",
        random_state=random_state,
        n_jobs=4,
    )
    model.fit(
        X_train,
        y_train.astype(int),
        eval_set=[(X_valid, y_valid.astype(int)), (X_train, y_train.astype(int))],
        verbose=False,
    )
    return XGBResult(
        model=model,
        evals_result=model.evals_result(),
        best_iteration=int(getattr(model, "best_iteration", -1)),
    )


def save_pickle(obj: object, path: Path) -> Path:
    """Сериализует объект в ``*.pkl`` (pickle, highest protocol)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_pickle(path: Path) -> object:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def plot_roc_curves(
    curves: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    title: str = "ROC-кривые моделей на тестовой выборке",
) -> plt.Figure:
    """``curves`` — список (подпись, y_true, y_proba)."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, y_true, y_proba in curves:
        fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), y_proba)
        auc = roc_auc_score(np.asarray(y_true).astype(int), y_proba)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label}: AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="случайное угадывание (0.5)")
    ax.set_xlabel("FPR (доля ложных срабатываний)")
    ax.set_ylabel("TPR (доля пойманных событий)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float = 0.5,
) -> plt.Figure:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:,}".replace(",", " "),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["true 0", "true 1"])
    ax.set_title(f"Матрица ошибок (threshold = {threshold})")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importance: pd.Series,
    *,
    title: str = "XGBoost: значимость признаков",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    importance.sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("важность (gain)")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_coefficients(
    coefficients: pd.Series,
    *,
    title: str = "Коэффициенты логистической регрессии",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    coefficients.sort_values().plot.barh(ax=ax, color="indianred")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("коэффициент")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_learning_curves(evals_result: dict) -> plt.Figure:
    """Динамика AUC и logloss по итерациям — доказательство «метрика по эпохам»."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric in zip(axes, ("auc", "logloss")):
        for dataset_name, metrics in evals_result.items():
            values = metrics.get(metric)
            if values is None:
                continue
            ax.plot(
                range(1, len(values) + 1),
                values,
                linewidth=1.5,
                label=f"{dataset_name} ({metric})",
            )
        ax.set_xlabel("итерация бустинга")
        ax.set_ylabel(metric)
        ax.set_title(f"Динамика {metric}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
